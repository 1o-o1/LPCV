"""Second, independently written test set for the shared loops (recloop and blockloop): models, training,
evaluation and MAC counts. It does not use the helpers of test_shared_loops.py. References come from
timm forward hooks, hand formulas and a hand-written attention. CPU only, random weights, no downloads.

Run: python -B tests/test_shared_loops_independent.py
Outputs go to tests/_shared_loops_independent/ and are overwritten per run.
"""
import json
import math
import os
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import evaluate as ER  # noqa: E402
import model_shared_loops as shared_loops  # noqa: E402
import train as TR  # noqa: E402
from model_two_pass import create_vit  # noqa: E402

TI = "vit_tiny_patch16_224"
OUT = ROOT / "tests" / "_shared_loops_independent"
D, C, NT, NP = 192, 45, 197, 196
REF = 17563094784


# ------------------------------------------------------------------------------------------ helpers
def vit(seed=0, noise=0.05):
    torch.manual_seed(seed)
    v = create_vit(TI, C).eval()
    g = torch.Generator().manual_seed(seed + 7)
    with torch.no_grad():
        for p in v.parameters():
            p.add_(noise * torch.randn(p.shape, generator=g))
    return v


def img(b=2, seed=0):
    return torch.randn(b, 3, 224, 224, generator=torch.Generator().manual_seed(seed))


def hooked(v, x):
    """Block outputs of a timm ViT via forward hooks, and its logits."""
    outs = []
    hs = [b.register_forward_hook(lambda m, i, o: outs.append(o.detach().clone())) for b in v.blocks]
    with torch.no_grad():
        z = v(x)
    for h in hs:
        h.remove()
    return outs, z


def mx(a, b):
    return float((a - b).abs().max())


def my_ln0(x):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-6)


def my_feat(hs, ts):
    return sum(float(((my_ln0(h) - my_ln0(t)) ** 2).sum(-1).mean()) for h, t in zip(hs, ts)) / len(hs)


@torch.no_grad()
def randomise_exits(m, seed=3):
    g = torch.Generator().manual_seed(seed)
    for h in m.exit_heads.values():
        h[1].weight.copy_(0.05 * torch.randn(h[1].weight.shape, generator=g))


def block_macs(n, d):
    qkv, proj = 3 * n * d * d, n * d * d
    scores, mix = n * n * d, n * n * d
    fc1, fc2 = n * d * 4 * d, n * 4 * d * d
    return qkv + proj + scores + mix + fc1 + fc2


PATCH = NP * (16 * 16 * 3) * D


# ------------------------------------------------------------------------------------------ recloop
def test_recloop_identity_and_feature_index():
    v = vit(0)
    x = img(2)
    outs, z = hooked(v, x)
    for method in ("select", "mean"):
        for sn in (False, True):
            for r in (0, 3):
                m = shared_loops.RecLoop(TI, C, 10, 10, sn, r)
                m.init_from_vit(v, method)
                m.eval()
                with torch.no_grad():
                    d0 = mx(m(x), z)
                    _, hs = m.run(x, feats=True)
                assert d0 < 1e-5, (method, sn, r, d0)
                # recursion k (1-based) must equal block k+1 (1-based) = outs[k] (0-based)
                for k in range(1, 11):
                    assert mx(hs[k - 1], outs[k]) < 1e-5, (k, mx(hs[k - 1], outs[k]))
                pairs = m.feature_pairs(hs, shared_loops.block_outputs(v, x))
                assert float(shared_loops.feature_term(pairs)) < 1e-8
    print("  E=A=10 equals timm ViT-Ti (<1e-5) for select/mean, step-norm off/on, LoRA 0/3; "
          "recursion k output equals timm block k+1 (hooks), feature term 0")


def test_recloop_tables_and_routing():
    want = {1: [1] * 10, 2: [1] * 5 + [2] * 5, 4: [1, 1, 2, 2, 3, 3, 4, 4, 4, 4], 5: [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            10: list(range(1, 11))}
    for E, tab in want.items():
        assert [i + 1 for i in shared_loops.rec_table(E)] == tab, E
    v, x = vit(1), img(2, 1)
    m = shared_loops.RecLoop(TI, C, 4, 2, False, 0)
    m.init_from_vit(v, "select")
    randomise_exits(m)
    m.eval()
    assert len(m.ffn) == 4 and len(m.attn) == 2
    assert not any(("router" in n or "gate" in n) for n, _ in m.named_parameters())
    names = list(m.exit_names)

    def outs():
        with torch.no_grad():
            return dict(zip(names, m.exits(x)))

    base = outs()
    # (module to perturb, exits that must stay unchanged, first exit that must change)
    cases = [(m.ffn[1].fc2, ["rec2"], "rec4"), (m.ffn[2].fc2, ["rec2", "rec4"], "rec6"),
             (m.ffn[3].fc2, ["rec2", "rec4", "rec6"], "final"), (m.attn[1].proj, ["rec2", "rec4"], "rec6")]
    for mod, same, diff in cases:
        old = mod.weight.detach().clone()
        with torch.no_grad():
            mod.weight.add_(0.5 * torch.randn(mod.weight.shape, generator=torch.Generator().manual_seed(5)))
        o = outs()
        for s in same:
            assert torch.equal(o[s], base[s]), (s, mx(o[s], base[s]))
        assert mx(o[diff], base[diff]) > 1e-4, diff
        with torch.no_grad():
            mod.weight.copy_(old)
    assert torch.equal(outs()["final"], base["final"])
    # exit heads: separate LayerNorm(384) + Linear(384, 45)
    hs = list(m.exit_heads.values())
    assert len(hs) == 3 and len({id(h) for h in hs}) == 3
    for h in hs:
        assert isinstance(h[0], torch.nn.LayerNorm) and h[0].normalized_shape == (2 * D,)
        assert isinstance(h[1], torch.nn.Linear) and (h[1].in_features, h[1].out_features) == (2 * D, C)
    print("  tables E=1,2,4,5,10 match the model_shared_loops.py docstring; perturbing expert 2/3/4 or attention group 2 changes only the "
          "outputs after its first recursion; exit heads separate LN(384)+Linear(384,45); no router")


def test_recloop_select_mean_copy():
    v = vit(2)
    m = shared_loops.RecLoop(TI, C, 4, 1, False, 0)
    m.init_from_vit(v, "select")  # no loader: first member of each group
    B = v.blocks
    assert torch.equal(m.attn[0].qkv.weight, B[1].attn.qkv.weight) and torch.equal(m.norm1[0].weight, B[1].norm1.weight)
    for g, first in enumerate([1, 3, 5, 7]):
        assert torch.equal(m.ffn[g].fc1.weight, B[first].mlp.fc1.weight)
        assert torch.equal(m.ffn[g].fc2.bias, B[first].mlp.fc2.bias)
        assert torch.equal(m.norm2[g].weight, B[first].norm2.weight)
    assert torch.equal(m.head_block.attn.qkv.weight, B[0].attn.qkv.weight)
    assert torch.equal(m.tail_block.mlp.fc1.weight, B[11].mlp.fc1.weight)
    m.init_from_vit(v, "mean")
    ref = torch.stack([B[i].attn.qkv.weight for i in range(1, 11)]).mean(0)
    assert mx(m.attn[0].qkv.weight, ref) < 1e-7
    ref = torch.stack([B[i].mlp.fc2.weight for i in range(7, 11)]).mean(0)
    assert mx(m.ffn[3].fc2.weight, ref) < 1e-7
    print("  select copies one real block per group (with its LayerNorm); mean is the element-wise group mean")


def test_recloop_greedy_search_mocked():
    """Mocked scorer prefers the highest block index of every group: greedy must keep the last member, call
    the scorer only with the given loader, and leave those tensors in the model."""
    v = vit(3)
    B = v.blocks
    sentinel = object()
    calls = []

    def which(t, getter):
        for i in range(12):
            if torch.equal(getter(B[i]), t):
                return i
        raise AssertionError("tensor is not a real block")

    def fake_acc(model, loader, device=None, amp=False):
        assert loader is sentinel
        calls.append(1)
        s = sum(which(a.qkv.weight, lambda b: b.attn.qkv.weight) for a in model.attn)
        s += sum(which(f.fc1.weight, lambda b: b.mlp.fc1.weight) for f in model.ffn)
        return float(s)

    orig = shared_loops.subset_accuracy
    shared_loops.subset_accuracy = fake_acc
    try:
        m = shared_loops.RecLoop(TI, C, 4, 1, False, 0)
        info = m.init_from_vit(v, "select", loader=sentinel)
    finally:
        shared_loops.subset_accuracy = orig
    assert len(calls) == 10 + 2 + 2 + 2 + 4, len(calls)
    assert torch.equal(m.attn[0].qkv.weight, B[10].attn.qkv.weight)
    assert torch.equal(m.norm1[0].weight, B[10].norm1.weight)
    for g, last in enumerate([2, 4, 6, 10]):
        assert torch.equal(m.ffn[g].fc1.weight, B[last].mlp.fc1.weight), g
        assert torch.equal(m.norm2[g].bias, B[last].norm2.bias), g
    src = {(r["kind"], r["group"]): r["source_block"] for r in info["table"]}
    assert src == {("attn", 1): 11, ("ffn", 1): 3, ("ffn", 2): 5, ("ffn", 3): 7, ("ffn", 4): 11}, src
    print(f"  greedy search: {len(calls)} scorer calls, all on the given loader; keeps the best member of every "
          "group; table (1-based) attn 11, experts 3/5/7/11")


def test_recloop_select_subset_is_training_split():
    seen = []

    class FakeDS(torch.utils.data.Dataset):
        def __init__(self, root, split, res):
            seen.append(split)

        def __len__(self):
            return 50

        def __getitem__(self, i):
            return [torch.zeros(3, 8, 8)], 0, i

    orig = TR.MultiRes
    TR.MultiRes = FakeDS
    try:
        a = TR.parser().parse_args(["--mode", "recloop", "--out", "unused", "--data-root", "nowhere",
                                    "--select-n", "7"])
        dl, idx = TR.select_subset_loader(a, 0)
    finally:
        TR.MultiRes = orig
    assert seen == ["train"], seen
    assert len(idx) == 7 and len(dl.dataset) == 7
    print("  select subset is drawn from the 'train' list only (7 of 50 indices)")


def test_recloop_feature_term_hand_and_gradients():
    v, x = vit(4), img(2, 4)
    outs, _ = hooked(v, x)
    m = shared_loops.RecLoop(TI, C, 4, 1, True, 2)
    m.init_from_vit(v, "select")
    with torch.no_grad():
        m.lora_qkv_B.normal_(0, 0.02)
        for f in m.ffn:
            f.fc1.weight.add_(0.02 * torch.randn_like(f.fc1.weight))
    m.train()
    _, hs = m.run(x, exits=False, feats=True, final=False)
    ft = shared_loops.feature_term(m.feature_pairs(hs, shared_loops.block_outputs(v, x)))
    hand = my_feat([h.detach() for h in hs], outs[1:11])
    assert abs(float(ft) - hand) <= 1e-4 * max(1.0, hand), (float(ft), hand)
    shifted = my_feat([h.detach() for h in hs], outs[0:10])
    assert abs(shifted - hand) > 1e-3
    m.zero_grad(set_to_none=True)
    ft.backward()
    nz = lambda p: p.grad is not None and float(p.grad.abs().sum()) > 0  # noqa: E731
    assert nz(m.attn[0].qkv.weight) and nz(m.attn[0].proj.weight)
    assert all(nz(f.fc1.weight) and nz(f.fc2.weight) for f in m.ffn)
    assert nz(m.lora_qkv_A) and nz(m.lora_qkv_B) and nz(m.lora_proj_B)  # A_proj grad is 0 while B_proj = 0
    assert all(p.grad is None for p in m.tail_block.parameters())
    assert all(p.grad is None for p in m.exit_heads.parameters())
    print(f"  feature term {float(ft):.6f} equals hand value {hand:.6f} (hooks, own LN0); with a one-block shift "
          f"{shifted:.6f}; gradients reach the shared attention, all 4 experts and LoRA, none reach tail/exit heads")


class _A:
    kd_temp, label_smoothing, exit_w_last, feat_beta = 2.0, 0.1, 1.0, None


def test_recloop_auto_beta_and_logit_term_by_hand():
    v, x = vit(5), img(4, 5)
    teacher = vit(6).eval()
    y = torch.tensor([0, 5, 9, 44])
    m = shared_loops.RecLoop(TI, C, 4, 1, False, 0)
    m.init_from_vit(v, "select")
    randomise_exits(m)
    m.train()
    ctx = {"fteacher": v, "beta": None, "warm": False}
    loss, outs = shared_loops.compute_loss(m, teacher, x, y, _A(), ctx)
    with torch.no_grad():
        tl = teacher(x)
        pt = F.softmax(tl / 2, 1)
        logit = 0.0
        for z in outs:
            lp = F.log_softmax(z / 2, 1)
            kl = float((pt * (pt.log() - lp)).sum(1).mean()) * 4
            q = torch.full_like(z, 0.1 / C)
            q[torch.arange(4), y] += 0.9
            ce = float(-(q * F.log_softmax(z, 1)).sum(1).mean())
            logit += 0.25 * (0.5 * ce + 0.5 * kl)
        _, hs = m.run(x, exits=False, feats=True, final=False)
        outs_t, _ = hooked(v, x)
        feat = my_feat(hs, outs_t[1:11])
    beta = ctx["beta"]
    assert abs(beta * feat - logit) < 1e-3 * logit, (beta * feat, logit)
    assert abs(float(loss) - (logit + beta * feat)) < 1e-3 * float(loss), (float(loss), logit + beta * feat)
    print(f"  logit term by hand {logit:.4f} (4 outputs, w=1/4, 0.5 CE(ls 0.1) + 0.5 T^2 KL); beta {beta:.4f} "
          f"makes beta*feature = {beta * feat:.4f}; total loss matches")


def test_recloop_lora_fold():
    v, x = vit(7), img(2, 7)
    m = shared_loops.RecLoop(TI, C, 4, 1, True, 4)
    m.init_from_vit(v, "select")
    randomise_exits(m)
    with torch.no_grad():
        m.lora_qkv_B.normal_(0, 0.05)
        m.lora_proj_B.normal_(0, 0.05)
    m.eval()
    names = list(m.exit_names)
    with torch.no_grad():
        before = dict(zip(names, m.exits(x)))
        old = m.lora_qkv_B[4].clone()
        m.lora_qkv_B[4].add_(0.5)  # recursion 5 only
        o = dict(zip(names, m.exits(x)))
        assert torch.equal(o["rec2"], before["rec2"]) and torch.equal(o["rec4"], before["rec4"])
        assert mx(o["rec6"], before["rec6"]) > 1e-4
        m.lora_qkv_B[4].copy_(old)
        m.fold_lora()
        after = dict(zip(names, m.exits(x)))
        for k in names:
            assert mx(after[k], before[k]) < 1e-5, (k, mx(after[k], before[k]))
        for k in range(10):
            w = m.attn[0].qkv.weight + m.lora_qkv_B[k] @ m.lora_qkv_A[k]
            assert mx(m.fold_qkv[k], w) < 1e-6
    r, n = 4, 10
    lora = n * (r * D + 3 * D * r) + n * (r * D + D * r)
    m2 = shared_loops.RecLoop(TI, C, 4, 1, True, 0)
    assert sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m2.parameters()) == lora
    print(f"  LoRA is per recursion (changing recursion 5's B leaves exits 2/4 bitwise unchanged); folding changes "
          f"no output beyond 1e-5; {lora:,} LoRA params counted")


def test_recloop_macs_by_hand():
    m = shared_loops.RecLoop(TI, C, 4, 1, False, 0)
    info = shared_loops.macs_info(m, 224)
    blk, hx, hf = block_macs(NT, D), 2 * D * C, D * C
    want = [PATCH + 3 * blk + hx, PATCH + 5 * blk + 2 * hx, PATCH + 7 * blk + 3 * hx, PATCH + 12 * blk + 3 * hx + hf]
    assert info["schedules"]["rec2/rec4/rec6/final"] == want, (info["schedules"]["rec2/rec4/rec6/final"], want)
    assert info["schedules"]["rec4/final"] == [PATCH + 5 * blk + hx, PATCH + 12 * blk + hx + hf]
    assert info["exit_alone"]["final"] == PATCH + 12 * blk + hf
    assert info["exit_alone"]["rec6"] == PATCH + 7 * blk + hx
    rel = [w / REF for w in want]
    assert abs(rel[-1] - info["exit_alone"]["final"] / REF) < 1e-3 and abs(info["exit_alone"]["final"] / REF - 0.0714) < 5e-4
    # accounting: 6 images, leave at exits 0,0,1,2,3,3 (by construction of the confidences)
    th = 0.9
    hi, lo = np.full(C, -10.0, np.float32), np.zeros(C, np.float32)
    hi[0] = 10.0
    take = [0, 0, 1, 2, 3, 3]
    lg = {k: np.stack([hi if (t == j) else lo for t in take]) for j, k in enumerate(["a", "b", "c", "d"])}
    lab = np.zeros(6, dtype=np.int64)
    row = ER.curve_rows({"val": lg}, {"val": lab}, ["a", "b", "c", "d"], want, ["val"], grid=[th])[0]
    exp = sum(want[t] for t in take) / 6 / REF
    assert row["val_exit_counts"] == "2/1/1/2" and abs(row["val_mean_rel_macs"] - round(exp, 5)) < 1e-9, row
    print(f"  recloop cumulative rel MACs by hand {[round(r, 5) for r in rel]}; mean cost of a known exit mix "
          f"{exp:.5f} matches; each image counted once")


def test_val_only_threshold():
    rng = np.random.default_rng(0)
    keys = ["e1", "e2", "f"]
    lv = {k: rng.normal(size=(200, C)).astype(np.float32) * 3 for k in keys}
    yv = rng.integers(0, C, 200)
    for k in keys:
        lv[k][np.arange(200), yv] += 6.0 + 2.0 * keys.index(k)
    t1 = {k: rng.normal(size=(100, C)).astype(np.float32) for k in keys}
    t2 = {k: rng.normal(size=(100, C)).astype(np.float32) * 10 for k in keys}
    yt = rng.integers(0, C, 100)
    cc = [1.0e9, 2.0e9, 3.0e9]
    accs = [100.0 * float((lv[k].argmax(1) == yv).mean()) for k in keys]
    tgt = 0.5 * (accs[0] + max(accs))
    a = ER.mr_chosen({"val": lv, "test": t1}, {"val": yv, "test": yt}, keys, cc, tgt, ["val", "test"])
    b = ER.mr_chosen({"val": lv, "test": t2}, {"val": yv, "test": yt}, keys, cc, tgt, ["val", "test"])
    assert a["threshold"] is not None and a["threshold"] > 0, a
    assert a["threshold"] == b["threshold"] and a["val_top1"] == b["val_top1"], (a, b)
    print(f"  exit accuracies {accs}, target {tgt:.1f}: threshold {a['threshold']} unchanged when the test logits are replaced (VAL only)")


# ------------------------------------------------------------------------------------------ blockloop
def test_blockloop_identity_all_configs_and_tying():
    v, x = vit(8), img(2, 8)
    outs, z = hooked(v, x)
    for cfg in shared_loops.BL_CONFIGS:
        m = shared_loops.BlockLoop(TI, C, *cfg, anneal=True)
        m.init_from_vit(v)
        m.eval()
        with torch.no_grad():
            d0 = mx(m(x), z)
            _, hs = m.run(x, feats=True)
        assert d0 < 1e-5, (cfg, d0)
        assert len(hs) == 12 and all(mx(h, t) < 1e-5 for h, t in zip(hs, outs)), cfg
        # alpha = 1 must equal the hard-tied model built from the same ViT
        m.set_alpha(1.0)
        t = shared_loops.BlockLoop(TI, C, *cfg, anneal=False)
        t.init_from_vit(v)
        t.eval()
        with torch.no_grad():
            d1 = mx(m(x), t(x))
        assert d1 < 1e-6, (cfg, d1)
        m.drop_own()
        assert not any(k.startswith("own.") for k in m.state_dict())
        H_, M_, L_, T_ = cfg
        core = 3 * D * D + 3 * D + D * D + D + 2 * D * 4 * D + 4 * D + D
        blk = core + 4 * D
        nonblk = (768 * D + D) + D + NT * D + 2 * D + D * C + C
        want = nonblk + (H_ + T_) * blk + M_ * core + L_ * M_ * (4 * D + D)
        assert sum(p.numel() for p in m.parameters()) == want, (cfg, sum(p.numel() for p in m.parameters()), want)
    print("  alpha=0 equals timm and every application j equals timm block j (hooks), all 5 configs; alpha=1 "
          "equals the hard-tied model; after drop only shared weights, unique params equal the hand count")


def test_blockloop_anneal_gradients():
    v, x = vit(9), img(2, 9)
    m = shared_loops.BlockLoop(TI, C, 2, 4, 2, 2, anneal=True)
    m.init_from_vit(v)
    m.train()
    m.set_alpha(0.5)
    m(x).sum().backward()
    for mm in range(4):
        assert float(m.shared[mm].fc1.weight.grad.abs().sum()) > 0
        assert float(m.own[mm].qkv.weight.grad.abs().sum()) > 0
    print("  alpha=0.5: gradients reach both the shared and the own weights")


@torch.no_grad()
def manual_blockloop(m, x):
    """Hand-written forward of a hard-tied BlockLoop with step-norm and gate. kv reuse follows the
    model_shared_loops.py docstring."""
    t = m.embed(x)
    for b in m.head_blocks:
        t = b(t)
    cache = {}
    nh, hd = m.nh, D // m.nh
    for p in range(m.L):
        for j in range(m.M):
            s, i = m.shared[j], p * m.M + j
            h1 = m.app_norm1[i](t)
            Bn, N, _ = h1.shape
            qkv = (h1 @ s.qkv.weight.t() + s.qkv.bias).reshape(Bn, N, 3, nh, hd)
            q, k, vv = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            if m.kv_reuse:
                if p == 0:
                    cache[j] = (k, vv)
                else:
                    k, vv = cache[j]
            a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd), -1) @ vv
            y = a.transpose(1, 2).reshape(Bn, N, D) @ s.proj.weight.t() + s.proj.bias
            u = t + y
            f = F.gelu(m.app_norm2[i](u) @ s.fc1.weight.t() + s.fc1.bias) @ s.fc2.weight.t() + s.fc2.bias
            u = u + f
            t = t + m.gate[i] * (u - t)
    for b in m.tail_blocks:
        t = b(t)
    return m.vit.head(m.vit.norm(t)[:, 0])


def test_blockloop_manual_forward_kv_gate():
    v, x = vit(10), img(2, 10)
    for kv in (False, True):
        m = shared_loops.BlockLoop(TI, C, 2, 2, 4, 2, anneal=False, kv_reuse=kv)
        m.init_from_vit(v)
        with torch.no_grad():
            m.gate.copy_(1.0 + 0.2 * torch.randn(m.gate.shape, generator=torch.Generator().manual_seed(1)))
        m.eval()
        with torch.no_grad():
            d0 = mx(m(x), manual_blockloop(m, x))
        assert d0 < 2e-5, (kv, d0)
    print("  hard-tied (2,2,4,2) with random gates equals a hand-written forward, without and with kv reuse")


def test_blockloop_loop_exit_and_macs():
    v, x = vit(11), img(2, 11)
    m = shared_loops.BlockLoop(TI, C, 2, 4, 2, 2, anneal=False, kv_reuse=True, loop_exit=True)
    m.init_from_vit(v)
    m.eval()
    with torch.no_grad():
        o = m.exits(x)
        assert len(o) == 2
        assert mx(o[0], m(x, 1)) < 1e-6 and mx(o[1], m(x, 2)) < 1e-6
    blk = block_macs(NT, D)
    kvs = 2 * NT * D * D
    tail = 2 * blk + D * C
    want = [PATCH + 6 * blk + tail, PATCH + 10 * blk - 4 * kvs + 2 * tail]
    info = shared_loops.macs_info(m, 224)
    assert info["schedules"]["loop1/loop2"] == want, (info["schedules"], want)
    assert info["exit_alone"]["loop2"] == PATCH + 12 * blk - 4 * kvs + D * C
    print(f"  loop-exit outputs equal fixed loop counts; cumulative MACs by hand {[round(w / REF, 5) for w in want]} "
          "(tail paid at every check, kv saving on 4 attentions)")


# ------------------------------------------------------------------------------------------ trainer
def run_trainer(argv):
    rec = {"snaps": [], "teacher_same_input": [], "fteacher": []}
    orig = shared_loops.compute_loss

    def wrap(student, teacher, x, y, args, ctx):
        rec["student"] = student
        if not rec["snaps"] or rec["snaps"][-1][0] != ctx["warm"]:
            rec["snaps"].append((ctx["warm"], {k: t.detach().clone() for k, t in student.state_dict().items()}))
        f = ctx["fteacher"]
        rec["fteacher"].append((f.training, any(p.requires_grad for p in f.parameters())))
        rec["teacher_training"] = teacher.training

        def tcall(inp):
            rec["teacher_same_input"].append(torch.equal(inp, x))
            return teacher(inp)
        return orig(student, tcall, x, y, args, ctx)

    shared_loops.compute_loss = wrap
    try:
        res = TR.main(argv)
    finally:
        shared_loops.compute_loss = orig
    rec["final"] = {k: t.detach().clone() for k, t in rec["student"].state_dict().items()}
    return rec, res


def _check_frozen(rec, frozen, trainable, after):
    (w0, s0), (w1, s1) = rec["snaps"][0], rec["snaps"][1]
    assert w0 is True and w1 is False
    common = [k for k in s0 if k in s1]
    for k in common:
        if k.startswith(frozen):
            assert torch.equal(s0[k], s1[k]), f"frozen tensor changed in the warm epoch: {k}"
    changed = [k for k in common if k.startswith(trainable) and not torch.equal(s0[k], s1[k])]
    assert changed, "no recursion tensor changed in the warm epoch"
    moved = [k for k in s1 if k.startswith(after) and k in rec["final"] and not torch.equal(s1[k], rec["final"][k])]
    assert moved, "frozen parts did not train after the warm epoch"
    return len(changed), len(moved)


def _check_ckpt(out, eligible_key=None):
    h = json.loads((out / "history.json").read_text(encoding="utf-8"))
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    best, ep = -1, None
    for r in h["history"]:
        if eligible_key and not r.get(eligible_key, True):
            continue
        if r["val"]["top1"][-1] > best:
            best, ep = r["val"]["top1"][-1], r["epoch"]
    assert ck["epoch"] == ep, (ck["epoch"], ep)
    return h


def test_trainer_recloop_warm_and_teachers():
    out = OUT / "tr_rec"
    argv = ["--mode", "recloop", "--arch", TI, "--synthetic", "8", "--out", str(out), "--epochs", "2",
            "--feat-warm-epochs", "1", "--batch", "4", "--eval-batch", "4", "--device", "cpu", "--no-amp",
            "--select-n", "4", "--workers", "0", "--lr", "1e-3"]
    rec, _ = run_trainer(argv)
    assert all(t == (False, False) for t in rec["fteacher"]), "feature teacher not frozen/eval"
    assert rec["teacher_training"] is False
    assert rec["teacher_same_input"] and all(rec["teacher_same_input"])
    nc, nm = _check_frozen(rec, ("head_block.", "tail_block.", "exit_heads.", "vit."),
                           ("attn.", "ffn.", "norm1.", "norm2."), ("exit_heads.", "tail_block."))
    h = _check_ckpt(out)
    assert h["beta_info"]["source"] == "auto"
    sel = json.loads((out / "select_table.json").read_text(encoding="utf-8"))
    assert sel["subset"]["split"] == "train" and sel["search"] is not None
    print(f"  recloop trainer: feature and logit teachers frozen in eval mode, logit teacher sees the student's "
          f"input; warm epoch leaves head/tail/exits/embedding bitwise unchanged ({nc} recursion tensors moved); "
          f"exit heads and tail train afterwards; best.pt = best VAL epoch")


def test_trainer_blockloop_warm_anneal():
    out = OUT / "tr_bl"
    argv = ["--mode", "blockloop", "--arch", TI, "--synthetic", "8", "--out", str(out), "--epochs", "2",
            "--feat-warm-epochs", "1", "--bl-tie-epochs", "1", "--bl-exit", "--bl-kv-reuse", "--batch", "4",
            "--eval-batch", "4", "--device", "cpu", "--no-amp", "--workers", "0", "--lr", "1e-3"]
    rec, _ = run_trainer(argv)
    assert all(t == (False, False) for t in rec["fteacher"])
    nc, nm = _check_frozen(rec, ("head_blocks.", "tail_blocks.", "vit."), ("shared.", "app_norm", "gate"),
                           ("tail_blocks.", "head_blocks."))
    assert not any(k.startswith("own.") for k in rec["final"])
    h = _check_ckpt(out, "tied")
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert not any(k.startswith("own.") for k in ck["model"])
    print(f"  blockloop trainer: warm epoch leaves head/tail/embedding unchanged ({nc} loop tensors moved); own "
          f"weights gone after the anneal and absent from best.pt; best.pt = best eligible VAL epoch")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    OUT.mkdir(parents=True, exist_ok=True)
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        print(name, flush=True)
        try:
            fn()
            print("  PASS", flush=True)
        except Exception:
            fails += 1
            traceback.print_exc()
            print("  FAIL", flush=True)
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
