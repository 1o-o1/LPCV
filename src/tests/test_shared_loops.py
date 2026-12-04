"""Shared-loop tests: recloop and blockloop in model_shared_loops.py, their MACs, losses, training and
evaluation dry runs, ONNX export and a latency smoke test. CPU, random weights standing in for the checkpoints,
no downloads. Run: python -B tests/test_shared_loops.py. Outputs go to tests/_shared_loops/ (overwritten per run).
"""
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import bench_latency as BL  # noqa: E402
import evaluate as ER  # noqa: E402
import export_onnx as EX  # noqa: E402
import macs as M  # noqa: E402
import model_shared_loops as H7  # noqa: E402
import train as TR  # noqa: E402
from model_shared_loops import BL_CONFIGS, BlockLoop, RecLoop, rec_table  # noqa: E402
from model_two_pass import create_vit  # noqa: E402

TI = "vit_tiny_patch16_224"
OUT = ROOT / "tests" / "_shared_loops"
D, HID, C, P = 192, 768, 45, 196
N = P + 1
# hand parameter counts (ViT-Ti, 45 classes)
QKV, PROJ = D * 3 * D + 3 * D, D * D + D            # 111,168 and 37,056
FC1, FC2 = D * HID + HID, HID * D + D               # 148,224 and 147,648
ATT, FFN, LN = QKV + PROJ, FC1 + FC2, 2 * D         # 148,224, 295,872, 384
BLOCK = ATT + FFN + 2 * LN                          # 444,864
CORE = ATT + FFN                                    # 444,096 (layer without its LayerNorms)
EMB = (768 * D + D) + D + N * D                     # patch embed, cls, pos = 185,664
FIN = LN + (D * C + C)                              # final norm + head = 9,069
EXIT = 2 * (2 * D) + (2 * D * C + C)                # LayerNorm(384) + Linear(384, 45) = 18,093
GATE = D


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def _src(seed=0, noise=0.02):
    """Plain timm ViT-Ti with random weights, every parameter perturbed (LayerNorms and biases too)."""
    torch.manual_seed(seed)
    v = create_vit(TI, C).eval()
    g = torch.Generator().manual_seed(seed + 100)
    for p in v.parameters():
        p.add_(noise * torch.randn(p.shape, generator=g))
    return v


def _rec(E=10, A=10, src=None, method="select", **kw):
    torch.manual_seed(1)
    m = RecLoop(TI, C, E, A, **kw)
    if src is not None:
        m.init_from_vit(src, method)
    return m.eval()


def _bl(cfg=(2, 4, 2, 2), src=None, **kw):
    torch.manual_seed(1)
    m = BlockLoop(TI, C, *cfg, **kw)
    if src is not None:
        m.init_from_vit(src)
    return m.eval()


def _maxdiff(a, b):
    return (a - b).abs().max().item()


class _Args:
    kd_temp, label_smoothing, exit_w_last, feat_beta = 2.0, 0.1, 1.0, None


# ================================================================================ recloop
@torch.no_grad()
def test_r1_e10_a10_equals_plain_timm():
    v = _src(0)
    x = _x(3, seed=1)
    ref = v(x)
    errs = {}
    for method in ("select", "mean"):
        for sn in (False, True):
            for r in (0, 4):
                m = _rec(10, 10, v, method, step_norm=sn, lora_rank=r)
                errs[(method, sn, r)] = max(_maxdiff(m(x), ref), _maxdiff(m.exits(x)[-1], ref))
    print(f"  E=10 A=10 vs plain timm ViT-Ti, final output, over init select/mean, step-norm off/on, LoRA 0/4: "
          f"max |diff| {max(errs.values()):.2e}")
    assert max(errs.values()) < 1e-5, errs


def test_r2_tables():
    hand = {1: [0] * 10, 2: [0] * 5 + [1] * 5, 4: [0, 0, 1, 1, 2, 2, 3, 3, 3, 3], 5: [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            10: list(range(10))}
    for n, t in hand.items():
        assert rec_table(n) == t, (n, rec_table(n))
    for E in H7.REC_EXPERT_CHOICES:
        for A in H7.REC_ATTN_CHOICES:
            m = RecLoop(TI, C, E, A)
            assert m.expert_index == hand[E] and m.attn_index == hand[A]
            assert len(m.ffn) == E and len(m.attn) == A
    print("  tables: E in {1,2,4,5,10} and A in {1,2,5,10} match the hand tables (E=4: 1-2, 3-4, 5-6, 7-10)")


def test_r3_shared_tensor_per_group_and_head_tail_unshared():
    for E, A in ((4, 1), (5, 2), (1, 1), (10, 10), (2, 5)):
        m = RecLoop(TI, C, E, A)
        qkv_ids = [id(m.attn_weights(k)[0]) for k in range(10)]
        fc1_ids = [id(m.ffn[m.expert_index[k]].fc1.weight) for k in range(10)]
        assert len(set(qkv_ids)) == A and len(set(fc1_ids)) == E
        for k in range(10):
            assert qkv_ids[k] == id(m.attn[m.attn_index[k]].qkv.weight)
            for kk in range(10):
                same_a = m.attn_index[k] == m.attn_index[kk]
                assert (qkv_ids[k] == qkv_ids[kk]) == same_a
                assert (fc1_ids[k] == fc1_ids[kk]) == (m.expert_index[k] == m.expert_index[kk])
        hb = {id(p) for p in m.head_block.parameters()}
        tb = {id(p) for p in m.tail_block.parameters()}
        rec_ids = {id(p) for mod in (m.attn, m.ffn, m.norm1, m.norm2) for p in mod.parameters()}
        assert not (hb & tb) and not (hb & rec_ids) and not (tb & rec_ids)
        assert m.head_block is not m.tail_block
    # head and tail are used once each: perturbing them changes only their own block's contribution
    v = _src(2)
    m = _rec(4, 1, v)
    x = _x(2, seed=3)
    with torch.no_grad():
        o0 = m(x)
        m.attn[0].qkv.weight.add_(0.05)
        o1 = m(x)
        h = m.head_block(m.embed(x))
        ref_h = v.blocks[0](v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x)))))
    assert _maxdiff(o0, o1) > 1e-4 and _maxdiff(h, ref_h) < 1e-6
    print("  one tensor per attention group / expert (id check), head and tail blocks never shared")


@torch.no_grad()
def test_r4_select_copies_one_block_and_mean_is_mean():
    v = _src(4)
    for E, A in ((4, 1), (5, 2), (2, 5)):
        m = _rec(E, A, v, "select")
        for kind, j, recs in m.groups():
            mem = [k + 1 for k in recs]
            if kind == "attn":
                w, srcs = m.attn[j].qkv.weight, [v.blocks[b].attn.qkv.weight for b in mem]
                n_w, n_srcs = m.norm1[j].weight, [v.blocks[b].norm1.weight for b in mem]
            else:
                w, srcs = m.ffn[j].fc2.weight, [v.blocks[b].mlp.fc2.weight for b in mem]
                n_w, n_srcs = m.norm2[j].weight, [v.blocks[b].norm2.weight for b in mem]
            hits = [b for b, s in zip(mem, srcs) if torch.equal(w, s)]
            assert len(hits) == 1, (kind, j, hits)
            assert torch.equal(n_w, n_srcs[mem.index(hits[0])])  # LN travels with the selected half
        mm = _rec(E, A, v, "mean")
        for kind, j, recs in mm.groups():
            mem = [k + 1 for k in recs]
            if kind == "attn":
                exp = torch.stack([v.blocks[b].attn.proj.weight for b in mem]).mean(0)
                assert _maxdiff(mm.attn[j].proj.weight, exp) < 1e-7
            else:
                exp = torch.stack([v.blocks[b].mlp.fc1.bias for b in mem]).mean(0)
                assert _maxdiff(mm.ffn[j].fc1.bias, exp) < 1e-7
    print("  select: every group equals exactly one member block (LN with it); mean: element-wise group mean")


def test_r5_greedy_search_uses_only_the_given_subset():
    v = _src(5)
    m = RecLoop(TI, C, 4, 1)
    torch.manual_seed(7)
    batches = [(_x(3, seed=50 + i), torch.randint(0, C, (3,))) for i in range(2)]
    seen = []
    hook = m.vit.patch_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
    info = m.init_from_vit(v, "select", batches)
    hook.remove()
    n_cand = sum(len(r) for kind, j, r in m.groups() if len(r) > 1)
    assert len(seen) == n_cand * len(batches), (len(seen), n_cand)
    for s in seen:
        assert any(torch.equal(s, b[0]) for b in batches), "the search ran on an input outside the subset"
    for rec in info["search"]:
        if rec["subset_top1"]:
            accs = {int(k) - 1: a for k, a in rec["subset_top1"].items()}
            assert rec["chosen_block"] == max(accs, key=lambda b: (accs[b], -b))
    # the final model's subset accuracy equals the accuracy recorded for the last searched group's choice
    last = [r for r in info["search"] if r["subset_top1"]][-1]
    acc = H7.subset_accuracy(m, batches)
    assert abs(acc - last["subset_top1"][str(last["chosen_block"] + 1)]) < 1e-9
    tab = info["table"]
    assert [t["source_block"] for t in tab if t["kind"] == "attn"][0] in range(2, 12)
    # the training script's subset is drawn from the synthetic TRAINING images (not the val images)
    a = TR.parser().parse_args(["--mode", "recloop", "--out", "u", "--synthetic", "8", "--select-n", "5"])
    dl, idx = TR.select_subset_loader(a, 0)
    tr = TR.SyntheticTrain(8, a.seed)
    xs = torch.cat([b[0][0] for b in dl])
    assert len(idx) == 5 and torch.equal(xs, tr.x[idx])
    print(f"  greedy search: {len(seen)} forward passes = {n_cand} candidates x {len(batches)} subset batches, "
          f"all on the given subset; chosen = arg-max of the logged accuracies; script subset = training images")


def test_r6_exit_heads_separate_and_input_384():
    m = RecLoop(TI, C, 4, 1, exit_recs=(2, 4, 6))
    ids = set()
    for k, h in m.exit_heads.items():
        assert h[1].in_features == 2 * D == 384 and h[1].out_features == C
        assert h[0].normalized_shape == (384,)
        for p in h.parameters():
            assert id(p) not in ids
            ids.add(id(p))
    fin = {id(p) for p in m.vit.norm.parameters()} | {id(p) for p in m.vit.head.parameters()}
    assert not (ids & fin) and m.exit_names == ("rec2", "rec4", "rec6", "final")
    x = _x(2, seed=8)
    with torch.no_grad():
        outs = m.exits(x)
        t = m.head_block(m.embed(x))
        for k in range(2):
            t = m.rec(k, t)
        man = m.exit_heads["2"](torch.cat([t[:, 0], t[:, 1:].mean(1)], -1))
    assert _maxdiff(outs[0], man) < 1e-6 and _maxdiff(m(x, 3), man) < 1e-6
    print("  exit heads: 3 separate LayerNorm(384) + Linear(384, 45) on concat(cls, patch mean)")


@torch.no_grad()
def test_r7_feature_term_hand_and_teacher_index():
    h = torch.tensor([[[1.0, 2.0, 4.0], [0.0, -1.0, 3.0]]])
    t = torch.tensor([[[2.0, 2.0, 1.0], [1.0, 1.0, 0.5]]])

    def ln0(a):
        mu = a.mean(-1, keepdim=True)
        var = ((a - mu) ** 2).mean(-1, keepdim=True)
        return (a - mu) / torch.sqrt(var + 1e-6)
    hand = ((ln0(h) - ln0(t)) ** 2).sum(-1).mean()
    got = H7.feature_term([(h, t)])
    hand2 = (hand + ((ln0(2 * h + 1) - ln0(t)) ** 2).sum(-1).mean()) / 2
    got2 = H7.feature_term([(h, t), (2 * h + 1, t)])
    assert abs(got.item() - hand.item()) < 1e-6 and abs(got2.item() - hand2.item()) < 1e-6
    v = _src(6)
    x = _x(2, seed=9)
    tf = H7.block_outputs(v, x)
    m = _rec(10, 10, v)
    _, hs = m.run(x, feats=True)
    pairs = m.feature_pairs(hs, tf)
    assert len(pairs) == 10 and all(pairs[k - 1][1] is tf[k] for k in range(1, 11))
    zero = H7.feature_term(pairs).item()
    shifted = H7.feature_term([(hs[k - 1], tf[k - 1]) for k in range(1, 11)]).item()
    assert zero < 1e-10 and shifted > 1e-3
    print(f"  feature term: hand {hand.item():.6f} = code {got.item():.6f}; recursion k vs teacher block k+1; "
          f"E=A=10 value {zero:.1e} (index shifted by one: {shifted:.3f})")


def test_r8_auto_beta_equal_terms_at_step0():
    v, tv = _src(7), _src(8)
    x, y = _x(4, seed=10), torch.randint(0, C, (4,), generator=torch.Generator().manual_seed(1))
    rows = []
    for name, m in (("recloop E4 A1", _rec(4, 1, v).train()),
                    ("blockloop (2,4,2,2) hard-tied", _bl((2, 4, 2, 2), v, anneal=False).train())):
        ctx = {"fteacher": v, "beta": None, "warm": False}
        loss, _ = H7.compute_loss(m, tv, x, y, _Args, ctx)
        bi = ctx["beta_info"]
        with torch.no_grad():
            outs, hs = m.run(x, feats=True)
            lt = H7.logit_term(m, outs, tv(x), y, _Args).item()
            ft = H7.feature_term(m.feature_pairs(hs, H7.block_outputs(v, x))).item()
        assert abs(ctx["beta"] * ft - lt) < 1e-4 * lt and abs(loss.item() - 2 * lt) < 1e-4 * lt
        rows.append(f"{name}: beta {ctx['beta']:.3f}, logit term {lt:.4f}, beta*feature {ctx['beta'] * ft:.4f}")
    ctx = {"fteacher": v, "beta": None, "warm": False}
    H7.compute_loss(_rec(10, 10, v).train(), tv, x, y, _Args, ctx)
    assert ctx["beta"] == 1.0 and "zero" in ctx["beta_info"]["note"]
    print("  " + "; ".join(rows) + "; E=A=10 (feature term 0): beta = 1 with a note")


def test_r9_warm_freezes_head_tail_exits():
    v, tv = _src(9), _src(10)
    x, y = _x(2, seed=11), torch.randint(0, C, (2,))
    for m, train_prefixes in ((_rec(4, 1, v, step_norm=True, lora_rank=2).train(), RecLoop.WARM_TRAINABLE),
                              (_bl((2, 4, 2, 2), v).train(), BlockLoop.WARM_TRAINABLE)):
        m.set_warm(True)
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.05)
        for _ in range(2):
            ctx = {"fteacher": v, "beta": 1.0, "warm": True}
            loss, outs = H7.compute_loss(m, tv, x, y, _Args, ctx)
            assert outs == []
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for n, p in m.named_parameters():
                if not n.startswith(train_prefixes):
                    assert not p.requires_grad and p.grad is None, n
            opt.step()
        changed = {n for n, p in m.named_parameters() if not torch.equal(p, before[n])}
        frozen = {n for n in before if not n.startswith(train_prefixes)}
        assert not (changed & frozen), sorted(changed & frozen)[:5]
        assert any(n.startswith(("attn.", "ffn.", "shared.")) for n in changed)
        m.set_warm(False)
        assert all(p.requires_grad for p in m.parameters())
    print("  warm phase: embedding, head/tail blocks, final norm/head and exit heads have requires_grad False, "
          "no gradient and stay bitwise unchanged after 2 AdamW steps (weight decay on); recursions change")


@torch.no_grad()
def test_r10_lora_noop_and_fold():
    v = _src(11)
    x = _x(2, seed=12)
    base = _rec(4, 1, v)
    lo = _rec(4, 1, v, lora_rank=4)
    assert torch.equal(base(x), lo(x)), "LoRA at init is not an exact no-op"
    g = torch.Generator().manual_seed(3)
    lo.lora_qkv_B.copy_(0.02 * torch.randn(lo.lora_qkv_B.shape, generator=g))
    lo.lora_proj_B.copy_(0.02 * torch.randn(lo.lora_proj_B.shape, generator=g))
    ref = lo.exits(x)
    keys = set(lo.state_dict())
    lo.fold_lora()
    got = lo.exits(x)
    err = max(_maxdiff(a, b) for a, b in zip(ref, got))
    assert set(lo.state_dict()) == keys and err < 1e-5 and _maxdiff(ref[-1], base(x)) > 1e-4
    print(f"  LoRA: exact no-op at init (torch.equal); folded vs unfolded max |diff| {err:.1e}; state-dict keys unchanged")


def test_r11_unique_params_hand_count():
    ex3 = 3 * EXIT
    hand = {(10, 10): EMB + 2 * BLOCK + 10 * (ATT + LN) + 10 * (FFN + LN) + FIN + ex3,
            (4, 1): EMB + 2 * BLOCK + 1 * (ATT + LN) + 4 * (FFN + LN) + FIN + ex3,
            (1, 1): EMB + 2 * BLOCK + (ATT + LN) + (FFN + LN) + FIN + ex3}
    for (E, A), n in hand.items():
        got = sum(p.numel() for p in RecLoop(TI, C, E, A).parameters())
        assert got == n, (E, A, got, n)
    vit = sum(p.numel() for p in create_vit(TI, C).parameters())
    assert hand[(10, 10)] == vit + ex3
    r = 4
    lora = 10 * (r * D + 3 * D * r + r * D + D * r)
    got = sum(p.numel() for p in RecLoop(TI, C, 4, 1, step_norm=True, lora_rank=r).parameters())
    assert got == EMB + 2 * BLOCK + ATT + 4 * FFN + 20 * LN + FIN + ex3 + lora
    print(f"  unique params (exits 2/4/6): (10,10) {hand[(10, 10)]:,} = ViT-Ti {vit:,} + exits; (4,1) {hand[(4, 1)]:,}; "
          f"(1,1) {hand[(1, 1)]:,}; (4,1)+step-norm+LoRA4 {got:,}")


def test_r12_macs_cumulative_once_per_sample():
    blk = 12 * N * D * D + 2 * N * N * D
    emb, hx, hf = P * 768 * D, 2 * D * C, D * C
    for e in (2, 4, 6):
        assert M.recloop_alone(D, 224, e) == emb + (1 + e) * blk + hx
    assert M.recloop_alone(D, 224) == M.single(D, 224) == emb + 12 * blk + hf
    cc = M.recloop_schedule(D, 224, [2, 4, 6])
    assert cc == [emb + 3 * blk + hx, emb + 5 * blk + 2 * hx, emb + 7 * blk + 3 * hx, emb + 12 * blk + 3 * hx + hf]
    rng = np.random.default_rng(0)
    n = 400
    confs = [rng.random(n) for _ in cc]
    preds = [rng.integers(0, C, n) for _ in cc]
    for th in (0.0, 0.5, 0.9, 1.01):
        pred, counts, taken, mean = ER.multi_exit_accounting(confs, preds, th, cc)
        hand_taken = np.array([next((j for j in range(3) if confs[j][i] >= th), 3) for i in range(n)])
        assert (taken == hand_taken).all() and sum(counts) == n
        assert abs(mean - float(np.mean([cc[j] for j in hand_taken]))) < 1e-6
    print(f"  recloop cumulative rel MACs (exits 2/4/6/final): {[round(c / M.REF, 5) for c in cc]}; "
          f"one cost per sample at 4 thresholds")


# ================================================================================ blockloop
@torch.no_grad()
def test_b1_alpha0_equals_plain_timm_every_config():
    v = _src(20)
    x = _x(3, seed=21)
    ref = v(x)
    errs = {}
    for cfg in BL_CONFIGS:
        for sn in (True, False):
            for gate in (True, False):
                m = _bl(cfg, v, step_norm=sn, gate=gate)
                assert m.alpha == 0.0 and m.own is not None
                errs[(cfg, sn, gate)] = max(_maxdiff(m(x), ref), _maxdiff(m.exits(x)[-1], ref))
    print(f"  alpha=0, all 5 configurations x step-norm on/off x gate on/off: max |diff| vs timm {max(errs.values()):.2e}")
    assert max(errs.values()) < 1e-5, errs


@torch.no_grad()
def test_b2_alpha1_uses_pass1_tensors_own_irrelevant():
    v = _src(22)
    x = _x(2, seed=23)
    for cfg in ((2, 4, 2, 2), (1, 2, 5, 1)):
        for sn in (True, False):
            m = _bl(cfg, v, step_norm=sn)
            m.set_alpha(1.0)
            for p in range(1, m.L):
                for mm in range(m.M):
                    blend, s = m.layer_tensors(p, mm), m.shared[mm].tensors()
                    assert all(torch.equal(blend[k], s[k]) for k in s)
            o1 = m(x)
            for q in m.own.parameters():
                q.add_(torch.randn_like(q))
            assert torch.equal(m(x), o1), "own weights affect the output at alpha = 1"
            m.drop_own()
            for p in range(m.L):
                for mm in range(m.M):
                    t = m.layer_tensors(p, mm)
                    assert all(t[k] is m.shared[mm].tensors()[k] for k in t)
            assert torch.equal(m(x), o1)
            # gradient check at alpha = 1 during the anneal: own weights receive zero gradient
    m = _bl((2, 4, 2, 2), v).train()
    m.set_alpha(1.0)
    with torch.enable_grad():
        m(x).sum().backward()
    assert all(q.grad is None or q.grad.abs().max() == 0 for q in m.own.parameters())
    m.zero_grad(); m.set_alpha(0.5)
    with torch.enable_grad():
        m(x).sum().backward()
    assert all(q.grad is not None and q.grad.abs().max() > 0 for q in m.own.parameters() if q.ndim == 2)
    print("  alpha=1: pass p>1 tensors equal the pass-1 tensors (after drop: the same objects); perturbing own "
          "weights leaves the output bitwise unchanged; own gradient 0 at alpha 1, non-zero at 0.5")


def test_b3_post_anneal_state_and_param_counts():
    v = _src(24)
    hand = {(2, 4, 2, 2): EMB + 4 * BLOCK + 4 * CORE + 8 * 2 * LN + 8 * GATE + FIN,
            (1, 2, 5, 1): EMB + 2 * BLOCK + 2 * CORE + 10 * 2 * LN + 10 * GATE + FIN}
    for cfg, n in hand.items():
        m = _bl(cfg, v)
        m.drop_own()
        sd = m.state_dict()
        assert not any(k.startswith("own.") for k in sd)
        got = sum(p.numel() for p in m.parameters())
        assert got == n == sum(t.numel() for k, t in sd.items()), (cfg, got, n)
        path = OUT / f"bl_state_{'_'.join(map(str, cfg))}.pt"
        torch.save({"model": sd}, path)
        fresh = _bl(cfg)
        assert fresh.own is not None
        fresh.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
        assert fresh.own is None
        x = _x(2, seed=25)
        with torch.no_grad():
            assert torch.equal(fresh(x), m.eval()(x))
    print(f"  post-anneal state: shared weights only; unique params (2,4,2,2) {hand[(2, 4, 2, 2)]:,}, "
          f"(1,2,5,1) {hand[(1, 2, 5, 1)]:,} (= hand count; step-norm and gates on); reload is exact")


def test_b4_application_order():
    for cfg in BL_CONFIGS:
        H, Mm, L, Tn = cfg
        m = BlockLoop(TI, C, *cfg)
        s = m.schedule()
        exp = [("head", i) for i in range(H)] + [("mid", p, j) for p in range(L) for j in range(Mm)] + \
              [("tail", i) for i in range(Tn)]
        assert s == exp and len(s) == 12 and [m.original_depth(a) for a in s] == list(range(12))
        distinct = H + Mm + Tn
        assert distinct == {(3, 3, 2, 3): 9, (2, 4, 2, 2): 8, (2, 2, 4, 2): 6, (1, 5, 2, 1): 7, (1, 2, 5, 1): 4}[cfg]
        x = _x(1, seed=26)
        with torch.no_grad():
            _, hs = m.run(x, feats=True)
        assert len(hs) == 12
    print("  application order = head, (middle x L), tail; 12 applications; distinct layers 9/8/6/7/4")


@torch.no_grad()
def test_b5_gates_start_as_noop():
    v = _src(27)
    x = _x(2, seed=28)
    errs = []
    for cfg in BL_CONFIGS:
        g = _bl(cfg, v, gate=True)
        n = _bl(cfg, v, gate=False)
        assert torch.equal(g.gate, torch.ones_like(g.gate))
        errs.append(_maxdiff(g(x), n(x)))
    print(f"  gates = 1 exactly at init; gated vs ungated model max |diff| {max(errs):.1e} "
          f"(h + 1*(u - h) vs u: float rounding only)")
    assert max(errs) < 1e-6


@torch.no_grad()
def _bl_slow_kv(m, x):
    """Reference: pass-1 LN outputs stored; in passes 2..L the keys and values are recomputed from them
    with the shared qkv weights, queries from the current state."""
    d, nh = m.d, m.nh
    hd = d // nh
    t = m.embed(x)
    for blk in m.head_blocks:
        t = blk(t)
    stored = {}
    for p in range(m.L):
        for j in range(m.M):
            i = p * m.M + j
            s = m.shared[j]
            h1 = m.app_norm1[i](t)
            if p == 0:
                stored[j] = h1
            W, bb = s.qkv.weight, s.qkv.bias
            q = h1 @ W[:d].T + bb[:d]
            k = stored[j] @ W[d:2 * d].T + bb[d:2 * d]
            vv = stored[j] @ W[2 * d:].T + bb[2 * d:]
            B, Nn, _ = q.shape
            sp = lambda z: z.reshape(B, Nn, nh, hd).transpose(1, 2)  # noqa: E731
            att = torch.softmax(sp(q) @ sp(k).transpose(-2, -1) / math.sqrt(hd), -1)
            o = (att @ sp(vv)).transpose(1, 2).reshape(B, Nn, d)
            u = t + (o @ s.proj.weight.T + s.proj.bias)
            u = u + s.fc2(F.gelu(s.fc1(m.app_norm2[i](u))))
            t = t + m.gate[i] * (u - t)
    for blk in m.tail_blocks:
        t = blk(t)
    return m.vit.forward_head(m.vit.norm(t))


@torch.no_grad()
def test_b6_kv_reuse_reference_and_mac_saving():
    v = _src(29)
    x = _x(2, seed=30)
    errs = {}
    for cfg in ((2, 4, 2, 2), (1, 2, 5, 1), (3, 3, 2, 3)):
        m = _bl(cfg, v, kv_reuse=True)
        m.drop_own()
        with torch.no_grad():
            m.gate.add_(0.1 * torch.randn(m.gate.shape, generator=torch.Generator().manual_seed(1)))
        nokv = _bl(cfg, v, kv_reuse=False)
        nokv.drop_own()
        nokv.load_state_dict(m.state_dict())
        errs[cfg] = _maxdiff(m(x), _bl_slow_kv(m, x))
        assert _maxdiff(m(x), nokv(x)) > 1e-4  # reuse is active
        H, Mm, L, Tn = cfg
        save = M.blockloop_alone(D, 224, cfg, L, False) - M.blockloop_alone(D, 224, cfg, L, True)
        assert save == (L - 1) * Mm * 2 * N * D * D
        assert M.blockloop_alone(D, 224, cfg, L, False) == M.single(D, 224)
    print(f"  kv reuse vs slow reference (pass-1 keys/values recomputed): max |diff| {max(errs.values()):.1e}; "
          f"MAC saving = (L-1)*M*2*N*d^2, e.g. (2,4,2,2): {(1 * 4 * 2 * N * D * D):,}")
    assert max(errs.values()) < 1e-5


@torch.no_grad()
def test_b7_loop_exit_tail_on_copy_and_cost():
    v = _src(31)
    x = _x(2, seed=32)
    for cfg in ((2, 4, 2, 2), (1, 2, 5, 1)):
        ex = _bl(cfg, v, loop_exit=True)
        ex.set_alpha(0.3)
        no = _bl(cfg, v, loop_exit=False)
        no.load_state_dict(ex.state_dict())
        no.set_alpha(0.3)
        outs = ex.exits(x)
        assert len(outs) == ex.L and torch.equal(outs[-1], no(x)), "the exit altered the state that continues"
        for p in range(1, ex.L):
            assert _maxdiff(outs[p - 1], ex(x, p)) < 1e-6  # tail run on the pre-tail state after pass p
    H, Mm, L, Tn = cfg = (2, 4, 2, 2)
    blk = 12 * N * D * D + 2 * N * N * D
    emb, hf = P * 768 * D, D * C
    cc = M.blockloop_schedule(D, 224, cfg, [1, 2])
    assert cc[0] == emb + (H + Mm) * blk + Tn * blk + hf
    assert cc[1] == emb + (H + 2 * Mm) * blk + 2 * (Tn * blk + hf)  # tail and head twice for a continuing image
    assert cc[1] - M.single(D, 224) == Tn * blk + hf
    cck = M.blockloop_schedule(D, 224, cfg, [1, 2], True)
    assert cck[1] == cc[1] - Mm * 2 * N * D * D and cck[0] == cc[0]
    print(f"  loop exit: tail on a copy (final output bitwise unchanged), earlier outputs = fixed loop count; "
          f"(2,4,2,2) cumulative rel MACs {[round(c / M.REF, 5) for c in cc]} (continuing image pays the tail twice)")


# ================================================================================ dry runs, eval, export
def _common(out, steps=2, epochs=1):
    return ["--arch", TI, "--out", str(out), "--synthetic", "8", "--batch", "4", "--eval-batch", "4",
            "--epochs", str(epochs), "--max-steps", str(steps), "--device", "cpu", "--no-amp", "--teacher-arch", TI]


def _eval(out, name, extra=()):
    return ER.main(["--ckpt", str(out / "best.pt"), "--out", str(out / "eval"), "--tag", name, "--synthetic", "6",
                    "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0", "50", "--val-match", "0", *extra])


def test_d1_recloop_dry_runs_and_eval():
    runs = {"rec_e4a1_ex": ["--rec-experts", "4", "--rec-attn", "1"],
            "rec_e4a1_noexit": ["--rec-experts", "4", "--rec-attn", "1", "--exit-recs"],
            "rec_e5a2_mean_lora": ["--rec-experts", "5", "--rec-attn", "2", "--rec-init", "mean", "--rec-step-norm",
                                   "--rec-step-lora", "2", "--exit-w-last", "2"],
            "rec_e4a1_warm": ["--rec-experts", "4", "--rec-attn", "1", "--feat-warm-epochs", "1"]}
    for name, extra in runs.items():
        out = OUT / name
        steps, epochs = (4, 2) if "warm" in name else (2, 1)
        r = TR.main(["--mode", "recloop", *_common(out, steps, epochs), *extra])
        assert r["steps"] == steps and (out / "best.pt").exists()
        h = json.loads((out / "history.json").read_text(encoding="utf-8"))
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        names = h["initial_val"]["outputs"]
        assert names == (["final"] if "noexit" in name else ["rec2", "rec4", "rec6", "final"])
        assert h["beta_info"]["source"] == "auto" and h["beta_info"]["beta"] > 0
        if "warm" in name:
            assert [e["feature_warm_epoch"] for e in h["history"]] == [True, False]
        tab = json.loads((out / "select_table.json").read_text(encoding="utf-8"))
        assert tab["method"] == ck["args"]["rec_init"]
        if tab["method"] == "select":
            assert tab["subset"]["split"] == "train" and tab["subset"]["n"] == 8 and tab["search"]
        s = _eval(out, name)
        for k in names:
            for split in ("val", "test"):
                assert (out / "eval" / "logits" / f"{name}_{k}_{split}.npy").exists()
            assert s["per_pass"][k]["test"]["rel_macs"] == s["macs"]["exit_alone"][k] / M.REF
        assert (out / "eval" / f"{name}_curve.csv").exists()
        assert set(s["macs"]["schedules"]) == {"/".join(sc) for sc in H7.schedules(names)}
        for row in s["chosen"]:
            if row.get("threshold") is not None:
                assert sum(int(c) for c in row["test_exit_counts"].split("/")) == row["test_n"] == 6
        assert any("val-match" in str(rw.get("note", "")) for rw in s["chosen"])
        print(f"  {name}: {steps} steps, outputs {names}, beta {h['beta_info']['beta']:.3f}, "
              f"EVAL0 {h['initial_val']['val']['top1']}, params {s['macs']['params_unique']:,}")


def test_d2_blockloop_dry_runs_and_eval():
    runs = {"bl_2422_anneal_exit_kv": ["--bl-head", "2", "--bl-mid", "4", "--bl-loops", "2", "--bl-tail", "2",
                                       "--bl-tie-epochs", "0.5", "--bl-exit", "--bl-kv-reuse"],
            "bl_1251_hard": ["--bl-head", "1", "--bl-mid", "2", "--bl-loops", "5", "--bl-tail", "1",
                             "--bl-tie-epochs", "0", "--bl-exit"],
            "bl_3323_anneal_warm": ["--bl-head", "3", "--bl-mid", "3", "--bl-loops", "2", "--bl-tail", "3",
                                    "--bl-tie-epochs", "1.5", "--feat-warm-epochs", "1", "--no-bl-gate"]}
    for name, extra in runs.items():
        out = OUT / name
        steps, epochs = (4, 2) if "warm" in name else (2, 1)
        r = TR.main(["--mode", "blockloop", *_common(out, steps, epochs), *extra])
        assert r["steps"] == steps and (out / "best.pt").exists()
        h = json.loads((out / "history.json").read_text(encoding="utf-8"))
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        assert not any(k.startswith("own.") for k in ck["model"])
        log = (out / "log.txt").read_text(encoding="utf-8")
        if "anneal" in name:
            assert h["initial_val"]["alpha"] == 0.0 and "ANNEAL done at step" in log
            assert "measured at alpha = 1" in h["beta_info"]["note"]
        assert h["history"][-1]["tied"] is True and h["history"][-1]["alpha"] == 1.0
        if "warm" in name:
            assert [e["tied"] for e in h["history"]] == [False, True]  # epoch 1 not eligible for a checkpoint
            assert ck["epoch"] == 2
        s = _eval(out, name)
        L = ck["args"]["bl_loops"]
        names = [f"loop{p}" for p in range(1, L + 1)] if ck["args"]["bl_exit"] else [f"loop{L}"]
        for k in names:
            assert (out / "eval" / "logits" / f"{name}_{k}_test.npy").exists()
        cfg = [ck["args"][k] for k in ("bl_head", "bl_mid", "bl_loops", "bl_tail")]
        assert s["macs"]["schedules"]["/".join(names)] == M.blockloop_schedule(
            D, 224, cfg, [int(n[4:]) for n in names], ck["args"]["bl_kv_reuse"])
        assert s["macs"]["params_unique"] == sum(t.numel() for t in ck["model"].values())
        print(f"  {name}: {steps} steps, outputs {names}, beta {h['beta_info']['beta']:.3f}, "
              f"params {s['macs']['params_unique']:,}, saved epoch {ck['epoch']}")


def test_d3_export_onnx_and_bench_latency():
    try:
        import onnxruntime  # noqa: F401
        have_ort = True
    except ImportError:
        have_ort = False
        print("  onnxruntime is not installed: the PyTorch comparison is skipped")
    od = OUT / "onnx"
    secrets = [s for s in {os.environ.get("USERNAME"), os.environ.get("USER"), os.environ.get("COMPUTERNAME"),
                           str(Path.home())} if s]
    jobs = [(OUT / "rec_e5a2_mean_lora" / "best.pt", d) for d in ("3", "5", "7", "12")]
    jobs += [(OUT / "bl_2422_anneal_exit_kv" / "best.pt", d) for d in ("1", "2")]
    jobs += [(OUT / "bl_1251_hard" / "best.pt", "5")]
    for ck, dep in jobs:
        info = EX.main(["--ckpt", str(ck), "--out-dir", str(od), "--n-check", "8", "--depth", dep])
        js = (od / info["file"].replace(".onnx", ".json")).read_text(encoding="utf-8")
        for s in secrets:
            assert s.lower() not in js.lower(), "user or host name written to the JSON"
        c = info["check"]
        if info["mode"] == "recloop":
            n = int(dep)
            assert info["macs"] == M.recloop_alone(D, 224, None if n == 12 else n - 1)
        else:
            a = torch.load(ck, map_location="cpu", weights_only=False)["args"]
            cfg = [a[k] for k in ("bl_head", "bl_mid", "bl_loops", "bl_tail")]
            assert info["macs"] == M.blockloop_alone(D, 224, cfg, int(dep), a["bl_kv_reuse"])
        print(f"  {info['file']}: params {info['params']:,}, rel MACs {info['rel_macs_vs_vit_b_224']:.5f}, "
              f"max diff {c.get('max_abs_logit_diff')}, argmax equal {c.get('argmax_equal')}/{c.get('n_inputs')}")
        if have_ort:
            assert c["passed"] is True, c
    bench = OUT / "bench.jsonl"
    if bench.exists():
        bench.unlink()
    common = ["--device", "cpu", "--warmup", "1", "--iters", "5", "--out", str(bench)]
    runs = [["--mode", "recloop", "--depth", d, "--rec-experts", "4", "--rec-attn", "1"] for d in ("3", "5", "7", "12")]
    runs += [["--mode", "recloop", "--depth", "12", "--rec-step-lora", "4", "--rec-step-norm"],
             ["--mode", "blockloop", "--depth", "2", "--bl-config", "2", "4", "2", "2", "--bl-kv-reuse"],
             ["--mode", "blockloop", "--depth", "3", "--bl-config", "1", "2", "5", "1"],
             ["--ckpt", str(OUT / "rec_e4a1_ex" / "best.pt"), "--depth", "5"],
             ["--ckpt", str(OUT / "bl_2422_anneal_exit_kv" / "best.pt"), "--depth", "1"]]
    for r in runs:
        rec = BL.main(r + common)
        assert rec["iters"] == 5 and rec["median_ms"] > 0 and rec["mode"] in ("recloop", "blockloop")
        print(f"  bench {rec['mode']} {rec.get('recloop') or rec.get('blockloop')}: median {rec['median_ms']:.1f} ms "
              f"(CPU fp32, smoke only), rel MACs {rec['rel_macs_vs_vit_b_224']:.5f}, params {rec['params']:,}")
    recs = [json.loads(s) for s in bench.read_text(encoding="utf-8").strip().splitlines()]
    assert len(recs) == len(runs) and recs[0]["macs"] == M.recloop_alone(D, 224, 2)


@torch.no_grad()
def test_d4_deploy_graph_equals_model():
    from model_merge_and_timm import deploy
    v = _src(40)
    x = _x(2, seed=41)
    errs = {}
    for dep in (3, 5, 7, 12):
        a = TR.parser().parse_args(["--mode", "recloop", "--arch", TI, "--out", "u", "--synthetic", "2",
                                    "--rec-step-lora", "2"])
        m = TR.build_student(a).eval()
        m.init_from_vit(v)
        m.lora_qkv_B.normal_(0, 0.02)
        ref = m.exits(x)[[3, 5, 7, 12].index(dep)]
        errs[("rec", dep)] = _maxdiff(deploy(m, a, 224, dep)["module"](x), ref)
    for p in (1, 2):
        a = TR.parser().parse_args(["--mode", "blockloop", "--arch", TI, "--out", "u", "--synthetic", "2", "--bl-exit",
                                    "--bl-kv-reuse", "--bl-tie-epochs", "0"])
        m = TR.build_student(a).eval()
        m.init_from_vit(v)
        ref = m.exits(x)[p - 1]
        errs[("bl", p)] = _maxdiff(deploy(m, a, 224, p)["module"](x), ref)
    print(f"  deploy graph vs model outputs (recloop 3/5/7/12 blocks with LoRA folded, blockloop 1/2 loops, kv reuse): "
          f"max |diff| {max(errs.values()):.1e}")
    assert max(errs.values()) < 1e-5, errs


def test_d5_bad_flags_rejected():
    bad = [["--mode", "recloop", "--exit-recs", "10"], ["--mode", "blockloop", "--bl-head", "3"],
           ["--mode", "blockloop", "--bl-tie-epochs", "5"], ["--mode", "recloop", "--feat-beta", "0",
                                                              "--feat-warm-epochs", "1"]]
    for b in bad:
        try:
            TR.main([*b, *_common(OUT / "bad")])
            raise AssertionError(f"accepted {b}")
        except SystemExit:
            pass
    print("  rejected: exit recursion 10, H+M*L+Tn != 12, tie epochs > epochs, warm epochs with beta 0")


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as ex:  # noqa
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {ex!r}")
            fails += 1
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
