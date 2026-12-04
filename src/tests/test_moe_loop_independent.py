"""Second, independently written test set for the MoE loop. The reference loop (per image, explicit
mixing), the group formula, the MAC formula, the loss and the exit accounting are written here. They are
only compared with model_moe_loop.py, macs.py and evaluate.py. CPU only, random weights, no downloads.

Run: python -B tests/test_moe_loop_independent.py
Outputs go to tests/_moe_loop_independent/ and are overwritten per run.
"""
import csv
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
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import evaluate as ER  # noqa: E402
import macs as M  # noqa: E402
import train as TR  # noqa: E402
import model_moe_loop as moe_loop  # noqa: E402

TI = "vit_tiny_patch16_224"
OUT = ROOT / "tests" / "_moe_loop_independent"
D, H, NCLS = 192, 768, 45


# ------------------------------------------------------------------ independent helpers
def grp(t, A):
    """Step t (0..11) -> group, from the definition in model_moe_loop.py: floor(t * A / 12)."""
    return math.floor(t * A / 12)


def plain_vit(seed):
    import timm
    torch.manual_seed(seed)
    v = timm.create_model(TI, pretrained=False, num_classes=NCLS)
    with torch.no_grad():
        for n, p in v.named_parameters():
            p.add_(torch.randn_like(p) * (0.05 if "norm" in n else 0.03))
    return v.eval()


def save_vit(v, name):
    path = OUT / f"{name}.pt"
    torch.save({"model": v.state_dict()}, path)
    return path


def plain_trunc(v, x, n):
    t = v._pos_embed(v.patch_embed(x))
    for b in v.blocks[:n]:
        t = b(t)
    return v.head(v.norm(t)[:, 0])


def randomise(m, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.add_(torch.randn(p.shape, generator=g) * (0.5 if ("gate" in n or "scale" in n) else 0.03))
            if n == "gate_table":  # leave the saturated init so the mixture is not one-hot
                p.copy_(torch.randn(p.shape, generator=g))


def ref_loop(m, x, n_steps, hard=False):
    """Per-image reference of the definition in model_moe_loop.py. Returns logits after each step
    1..n_steps (only for steps that have an exit head)."""
    outs = {}
    for b in range(x.shape[0]):
        t = m.embed(x[b:b + 1])[0]  # (N, d)
        for s in range(n_steps):
            att = m.attn[grp(s, m.A)]
            t = t + m.scale_attn[s] * att(m.norm1[s](t)[None])[0]
            if m.K == 1:
                w1, b1, w2, b2 = m.fc1_w[0], m.fc1_b[0], m.fc2_w[0], m.fc2_b[0]
            else:
                lg = m.gate_table[s] + t[0] @ m.gate.weight.T + m.gate.bias
                if hard:
                    a = torch.zeros(m.K); a[int(lg.argmax())] = 1.0
                else:
                    a = torch.softmax(lg, 0)
                w1 = sum(a[k] * m.fc1_w[k] for k in range(m.K)); b1 = sum(a[k] * m.fc1_b[k] for k in range(m.K))
                w2 = sum(a[k] * m.fc2_w[k] for k in range(m.K)); b2 = sum(a[k] * m.fc2_b[k] for k in range(m.K))
            h = m.norm2[s](t)
            t = t + m.scale_mlp[s] * (F.gelu(h @ w1.T + b1) @ w2.T + b2)
            if str(s + 1) in m.exit_head:
                o = m.exit_head[str(s + 1)](m.exit_norm[str(s + 1)](t[0]))
                outs.setdefault(s + 1, []).append(o)
    return {k: torch.stack(v) for k, v in outs.items()}


def args_for(extra):
    return TR.parser().parse_args(["--mode", "moeloop", "--arch", TI, "--out", "u", "--synthetic", "1"] + extra)


# ------------------------------------------------------------------ tests
def test_k12_a12_equals_plain_vit():
    v = plain_vit(1)
    path = save_vit(v, "vit1")
    x = torch.randn(3, 3, 224, 224)
    for hard in (False, True):
        m = moe_loop.MoELoop(TI, NCLS, 12, 12, list(range(1, 13)), hard=hard)
        m.load_vit(path)
        m.eval()
        with torch.no_grad():
            outs = m.exits(x)
            worst = max(float((o - plain_trunc(v, x, n)).abs().max()) for n, o in zip(m.exit_steps, outs))
            fin = float((m(x) - v(x)).abs().max())
        print(f"  hard={hard}: worst over 12 exits {worst:.2e}, final vs timm forward {fin:.2e}")
        assert worst < 1e-4 and fin < 1e-4


def test_reference_loop_soft_hard_and_no_batch_leak():
    x = torch.randn(4, 3, 224, 224)
    for (k, a) in [(12, 12), (4, 3), (5, 4), (3, 2), (1, 1), (6, 1)]:
        torch.manual_seed(0)
        m = moe_loop.MoELoop(TI, NCLS, k, a, [4, 7, 12])
        randomise(m, 10 + k)
        for hard in (False, True):
            m.hard = hard
            m.eval()
            with torch.no_grad():
                got = m.exits(x)
                ref = ref_loop(m, x, 12, hard)
                d = max(float((g - ref[n]).abs().max()) for n, g in zip(m.exit_steps, got))
                single = torch.cat([m.exits(x[i:i + 1])[-1] for i in range(4)])
                leak = float((single - got[-1]).abs().max())
                # the router varies per image (otherwise the leak test checks nothing)
                if k > 1:
                    t = m.embed(x)
                    t = t + m.scale_attn[0] * m.attn[0](m.norm1[0](t))
                    pr = torch.softmax(m.gate_table[0] + m.gate(t[:, 0]), -1)
                    spread = float((pr - pr.mean(0)).abs().max())
                else:
                    spread = float("nan")
            print(f"  K={k} A={a} hard={hard}: ref diff {d:.2e}, batch-vs-single {leak:.2e}, gate spread {spread:.3f}")
            assert d < 1e-4 and leak < 1e-4
            if k > 1:
                assert spread > 1e-3
        # training mode ignores hard (always mixes)
        m.hard = True
        m.train()
        with torch.no_grad():
            tr = m.exits(x[:2])[-1]
            ref = ref_loop(m, x[:2], 12, False)[12]
        assert float((tr - ref).abs().max()) < 1e-4


def test_biases_are_mixed():
    torch.manual_seed(0)
    m = moe_loop.MoELoop(TI, NCLS, 4, 4, None)
    randomise(m, 3)
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y0 = m(x)
        # same weights in every expert, only biases differ: output must still depend on the gate
        for p in (m.fc1_w, m.fc2_w):
            p.copy_(p[0:1].expand_as(p))
        ya = m(x)
        m.gate_table.copy_(torch.randn_like(m.gate_table) * 2)
        yb = m(x)
        ref = ref_loop(m, x, 12)[12]
    print(f"  only-bias experts: output change from gate change {float((ya - yb).abs().max()):.3e}, "
          f"ref diff {float((yb - ref).abs().max()):.2e}")
    assert float((ya - yb).abs().max()) > 1e-4 and float((yb - ref).abs().max()) < 1e-4
    assert y0.shape == (2, NCLS)


def test_gate_reads_current_cls_and_gets_gradient():
    torch.manual_seed(0)
    m = moe_loop.MoELoop(TI, NCLS, 4, 3, [6])
    randomise(m, 4)
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    seen = []
    hk = m.gate.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].detach().clone()))
    with torch.no_grad():
        m(x)
    hk.remove()
    assert len(seen) == 12
    with torch.no_grad():  # independent recomputation of the cls after the attention of each step
        t = m.embed(x)
        for s in range(12):
            t = t + m.scale_attn[s] * m.attn[grp(s, 3)](m.norm1[s](t))
            assert float((seen[s] - t[:, 0]).abs().max()) < 1e-5, s
            a = torch.softmax(m.gate_table[s] + m.gate(t[:, 0]), -1)
            mlp = torch.stack([F.gelu(m.norm2[s](t[i]) @ (a[i] @ m.fc1_w.flatten(1)).view(H, D).T + a[i] @ m.fc1_b)
                               @ (a[i] @ m.fc2_w.flatten(1)).view(D, H).T + a[i] @ m.fc2_b for i in range(2)])
            t = t + m.scale_mlp[s] * mlp
    # gradients: random router, and router at the default init from a ViT
    m.train(); m.zero_grad()
    sum(o.sum() for o in m.exits(x)).backward()
    g1, g2 = float(m.gate.weight.grad.abs().sum()), float(m.gate_table.grad.abs().sum())
    print(f"  random router: |grad gate W| {g1:.3e}, |grad table| {g2:.3e}")
    assert g1 > 0 and g2 > 0
    for gi in (12.0, 16.0):
        v = plain_vit(2)
        m2 = moe_loop.MoELoop(TI, NCLS, 4, 3, None, gate_init=gi)
        m2.init_from_vit(v)
        m2.train()
        lg = m2(x)
        F.cross_entropy(lg, torch.tensor([1, 2])).backward()
        print(f"  init from ViT, gate_init {gi}: |grad table| {float(m2.gate_table.grad.abs().sum()):.3e}, "
              f"|grad gate W| {float(m2.gate.weight.grad.abs().sum()):.3e}, "
              f"|grad fc1_w| {float(m2.fc1_w.grad.abs().sum()):.3e}")
        assert torch.isfinite(m2.gate_table.grad).all()


def test_shared_attention_is_one_tensor_per_group():
    for A in moe_loop.ATTN_GROUP_CHOICES:
        m = moe_loop.MoELoop(TI, NCLS, 2, A, None)
        qkv = [n for n, _ in m.named_parameters() if n.endswith("qkv.weight")]
        assert len(qkv) == A, (A, qkv)
        ids = [id(m.attn[m.attn_index[t]].qkv.weight) for t in range(12)]
        for t in range(12):
            for u in range(12):
                assert (ids[t] == ids[u]) == (grp(t, A) == grp(u, A)), (A, t, u)
        calls = [0] * A
        hks = [m.attn[j].register_forward_hook(lambda mod, i, o, j=j: calls.__setitem__(j, calls[j] + 1))
               for j in range(A)]
        with torch.no_grad():
            m.eval()(torch.randn(1, 3, 224, 224))
        for h in hks:
            h.remove()
        exp = [sum(1 for t in range(12) if grp(t, A) == j) for j in range(A)]
        assert calls == exp, (A, calls, exp)
    print("  qkv tensors per A and call counts per group match floor(t*A/12)")


def test_merge_init_mean_first_and_table():
    v = plain_vit(5)
    for init in ("mean", "first"):
        for (k, a) in [(4, 3), (5, 2), (12, 1), (1, 6), (7, 12)]:
            m = moe_loop.MoELoop(TI, NCLS, k, a, [6], init=init)
            m.init_from_vit(v)
            for j in range(a):
                mem = [t for t in range(12) if grp(t, a) == j]
                for nm in ("qkv.weight", "qkv.bias", "proj.weight", "proj.bias"):
                    src = [dict(v.blocks[t].attn.named_parameters())[nm] for t in mem]
                    exp = torch.stack(src).mean(0) if init == "mean" else src[0]
                    got = dict(m.attn[j].named_parameters())[nm]
                    assert float((got - exp).abs().max()) < 1e-6, (init, k, a, j, nm)
            for j in range(k):
                mem = [t for t in range(12) if grp(t, k) == j]
                for got, nm in ((m.fc1_w[j], "fc1.weight"), (m.fc1_b[j], "fc1.bias"),
                                (m.fc2_w[j], "fc2.weight"), (m.fc2_b[j], "fc2.bias")):
                    src = [dict(v.blocks[t].mlp.named_parameters())[nm] for t in mem]
                    exp = torch.stack(src).mean(0) if init == "mean" else src[0]
                    assert float((got - exp).abs().max()) < 1e-6, (init, k, a, j, nm)
            for t in range(12):
                assert torch.equal(m.norm1[t].weight, v.blocks[t].norm1.weight)
                assert torch.equal(m.norm2[t].bias, v.blocks[t].norm2.bias)
            if k > 1:
                tab = torch.zeros(12, k)
                for t in range(12):
                    tab[t, grp(t, k)] = m.gate_init
                assert torch.equal(m.gate_table.detach(), tab)
                assert float(m.gate.weight.abs().sum()) == 0 and float(m.gate.bias.abs().sum()) == 0
            assert torch.all(m.scale_attn == 1) and torch.all(m.scale_mlp == 1)
    print("  mean/first merges, norms, table one-hot and scales match the definition in model_moe_loop.py")


def test_exit_heads_separate_and_unique_params():
    v = plain_vit(6)
    m = moe_loop.MoELoop(TI, NCLS, 12, 12, [6, 8, 10])
    m.init_from_vit(v)
    ptrs = set()
    for n in m.exit_steps:
        for p in list(m.exit_norm[str(n)].parameters()) + list(m.exit_head[str(n)].parameters()):
            assert p.data_ptr() not in ptrs
            ptrs.add(p.data_ptr())
        assert torch.equal(m.exit_head[str(n)].weight, v.head.weight)
    # an update through exit 6 only does not move the step-12 head
    w12 = m.exit_head["12"].weight.detach().clone()
    opt = torch.optim.SGD(m.parameters(), lr=1.0)
    m.train()
    m.exits(torch.randn(2, 3, 224, 224), [6])[0].sum().backward()
    opt.step()
    assert torch.equal(w12, m.exit_head["12"].weight) and m.exit_head["6"].weight.grad is not None
    # unique parameter count by hand
    tot = sum(p.numel() for p in v.parameters())
    blk_attn = sum(p.numel() for p in v.blocks[0].attn.parameters())
    blk_mlp = sum(p.numel() for p in v.blocks[0].mlp.parameters())
    nrm = sum(p.numel() for p in v.norm.parameters())
    hd = sum(p.numel() for p in v.head.parameters())
    for (k, a, ex) in [(12, 12, None), (4, 1, None), (1, 1, None), (4, 3, [6, 8, 10])]:
        mm = moe_loop.MoELoop(TI, NCLS, k, a, ex)
        n_ex = len(set(ex or []) | {12})
        exp = (tot - 12 * (blk_attn + blk_mlp) + a * blk_attn + k * blk_mlp + 24
               + (12 * k + D * k + k if k > 1 else 0) + (n_ex - 1) * (nrm + hd))
        got = sum(p.numel() for p in mm.parameters())
        print(f"  K={k} A={a} exits={n_ex}: params {got:,} (hand {exp:,})")
        assert got == exp


def ref_kd_ce(lg, tl, y, T=2.0, ls=0.1):
    n = lg.shape[1]
    logp = F.log_softmax(lg, 1)
    q = torch.full_like(logp, ls / n); q[torch.arange(len(y)), y] += 1 - ls
    ce = -(q * logp).sum(1).mean()
    pt = F.softmax(tl / T, 1)
    kl = (pt * (pt.log() - F.log_softmax(lg / T, 1))).sum(1).mean() * T * T
    return ce, kl


def test_loss_and_detached_final_target():
    a = args_for(["--exit-steps", "6", "9"])
    torch.manual_seed(0)
    st = TR.build_student(a)
    randomise(st, 7)
    st.train()
    teacher = plain_vit(8)
    x, y = torch.randn(2, 3, 224, 224), torch.tensor([3, 7])
    loss, outs = TR.compute_loss(st, teacher, x, y, a)
    with torch.no_grad():
        tl = teacher(x)
        lf = outs[-1]
        exp = sum(ref_kd_ce(lf, tl, y))
        for o in outs[:-1]:
            ce, kd = ref_kd_ce(o, tl, y)
            pf = F.softmax(lf / 2, 1)
            self_kd = (pf * (pf.log() - F.log_softmax(o / 2, 1))).sum(1).mean() * 4
            exp = exp + ce + kd + self_kd
    print(f"  loss {float(loss):.6f}, hand {float(exp):.6f}, exits {len(outs)}")
    assert abs(float(loss) - float(exp)) < 1e-4 and len(outs) == 3
    st.zero_grad(); loss.backward()
    g_all = st.exit_head["12"].weight.grad.clone()
    st.zero_grad()
    outs2 = st.exits(x)
    ce, kd = ref_kd_ce(outs2[-1], tl, y)
    (ce + kd).backward()
    d = float((g_all - st.exit_head["12"].weight.grad).abs().max())
    print(f"  step-12 head grad: total loss vs final-step loss only, max diff {d:.2e}")
    assert d < 1e-6


def hand_macs(r, steps, k, hard, heads=1):
    n = (r // 16) ** 2 + 1
    per = 4 * n * D * D + 2 * n * n * D + 2 * n * D * H
    if k > 1:
        per += D * k + (0 if hard else k * (D * H * 2 + H + D))
    return (r // 16) ** 2 * 768 * D + steps * per + heads * D * NCLS


def test_macs_hand_formula_and_flop_counter():
    for k in (12, 4, 1):
        m = moe_loop.MoELoop(TI, NCLS, k, 3 if k == 4 else 12, [6, 8, 10]).eval()
        for mod in m.modules():
            if hasattr(mod, "fused_attn"):
                mod.fused_attn = False
        for hard in (False, True):
            m.hard = hard
            for n in (6, 12):
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    m(torch.zeros(1, 3, 224, 224), n)
                fl = fc.get_total_flops() // 2
                hm = hand_macs(224, n, k, hard)
                lib = M.moeloop_alone(D, 224, n, k, hard)
                assert lib == hm, (k, hard, n, lib, hm)
                assert fl == hm, (k, hard, n, fl, hm)
            print(f"  K={k} hard={hard}: 12 steps {hand_macs(224, 12, k, hard) / M.REF:.5f} rel "
                  f"(counter = hand = macs.py)")
    if True:
        assert M.moeloop_alone(D, 224, 12, 1) == M.depth_alone(D, 224, 12)
        for k, hard in ((12, False), (4, True)):
            s = M.moeloop_schedule(D, 224, (6, 8, 12), k, hard)
            assert s == [hand_macs(224, e, k, hard, j + 1) for j, e in enumerate((6, 8, 12))]


def dry_train(name, extra):
    out = OUT / name
    TR.main(["--mode", "moeloop", "--arch", TI, "--synthetic", "16", "--batch", "4", "--eval-batch", "4",
             "--epochs", "1", "--max-steps", "1", "--device", "cpu", "--no-amp", "--workers", "0",
             "--out", str(out)] + extra)
    return out


def test_eval_exit_accounting_and_val_only():
    out = dry_train("ex", ["--moe-k", "4", "--attn-groups", "2", "--exit-steps", "6", "9"])
    ev = OUT / "ex_eval"
    s = ER.main(["--ckpt", str(out / "best.pt"), "--out", str(ev), "--tag", "t", "--synthetic", "24",
                 "--device", "cpu", "--no-amp", "--workers", "0", "--batch", "8", "--val-match", "0"])
    L = {sp: {n: np.load(ev / "logits" / f"t_exit{n}_{sp}.npy").astype(np.float32) for n in (6, 9, 12)}
         for sp in ("val", "test")}
    Y = {sp: np.load(ev / "logits" / f"labels_{sp}.npy") for sp in ("val", "test")}
    rows = list(csv.DictReader(open(ev / "t_curve.csv")))
    checked = 0
    for r in rows:
        sched = [int(v) for v in r["schedule"].split("/")]
        th = float(r["threshold"])
        for sp in ("val", "test"):
            conf = {n: np.exp(L[sp][n] - L[sp][n].max(1, keepdims=True)) for n in sched}
            conf = {n: (c / c.sum(1, keepdims=True)).max(1) for n, c in conf.items()}
            cost, corr = 0.0, 0
            for i in range(len(Y[sp])):
                for j, n in enumerate(sched):
                    if j == len(sched) - 1 or conf[n][i] >= th:
                        cost += hand_macs(224, n, 4, False, j + 1)
                        corr += int(L[sp][n][i].argmax() == Y[sp][i])
                        break
            assert int(r[f"{sp}_correct"]) == corr, (r, corr)
            assert abs(float(r[f"{sp}_mean_rel_macs"]) - cost / len(Y[sp]) / M.REF) < 1e-5
            checked += 1
    print(f"  {checked} curve cells recomputed by hand (cumulative cost incl. mixing and heads)")
    # thresholds depend on VAL only: garbage TEST logits give the same threshold
    keys = ["exit6", "exit9", "exit12"]
    cc = M.moeloop_schedule(D, 224, (6, 9, 12), 4, False)
    lg = {sp: {f"exit{n}": L[sp][n] for n in (6, 9, 12)} for sp in ("val", "test")}
    bad = {"val": lg["val"], "test": {k: np.random.default_rng(0).normal(size=v.shape).astype(np.float32)
                                      for k, v in lg["test"].items()}}
    for tgt in (0.0, 5.0, 50.0):
        r1 = ER.mr_chosen(lg, Y, keys, cc, tgt, ["val", "test"])
        r2 = ER.mr_chosen(bad, Y, keys, cc, tgt, ["val", "test"])
        assert r1["threshold"] == r2["threshold"]
    assert any(c.get("note", "").startswith("val-match") for c in s["chosen"])


def test_zero_step_eval_equals_plain_vit():
    v = plain_vit(9)
    path = save_vit(v, "vit9")
    out = OUT / "e0"
    real = TR.SyntheticMultiRes

    class Labelled(real):  # labels = plain ViT predictions for 6 of 8 images, so the counts are not empty
        def __init__(self, n, seed, res):
            super().__init__(n, seed, res)
            with torch.no_grad():
                p = v(self.x).argmax(1)
            self.y = torch.where(torch.arange(n) < 6, p, (p + 1) % NCLS)

    TR.SyntheticMultiRes = Labelled
    try:
        r = TR.main(["--mode", "moeloop", "--arch", TI, "--init", str(path), "--synthetic", "16", "--epochs", "0",
                     "--exit-steps", "6", "--device", "cpu", "--no-amp", "--workers", "0", "--eval-batch", "4",
                     "--out", str(out)])
        ds = Labelled(8, 1, [224])
    finally:
        TR.SyntheticMultiRes = real
    iv = r["initial_val"]
    x = torch.stack([ds[i][0][0] for i in range(8)]); y = torch.tensor([ds[i][1] for i in range(8)])
    with torch.no_grad():
        c6 = int((plain_trunc(v, x, 6).argmax(1) == y).sum())
        c12 = int((v(x).argmax(1) == y).sum())
    print(f"  plain ViT correct (exit 6, 12) = ({c6}, {c12}); moeloop soft {iv['val_soft']['correct']}, "
          f"hard {iv['val_hard']['correct']}")
    assert iv["val_soft"]["correct"] == [c6, c12] == iv["val_hard"]["correct"] and c12 == 6
    assert json.loads((out / "history.json").read_text())["initial_val"]["val_soft"]["correct"] == [c6, c12]


def test_recipe_and_decay_groups():
    a, s = args_for([]), TR.parser().parse_args(["--mode", "single", "--out", "u"])
    keys = ["lr", "batch", "epochs", "warmup_epochs", "label_smoothing", "kd_weight", "kd_temp",
            "weight_decay", "min_lr", "teacher_arch", "res", "eval_batch", "amp", "seed"]
    assert all(getattr(a, k) == getattr(s, k) for k in keys)
    assert (s.lr, s.batch, s.epochs, s.warmup_epochs, s.label_smoothing, s.kd_temp, s.kd_weight) == \
           (5e-5, 64, 10, 1, 0.1, 2.0, 1.0)
    real, captured = torch.optim.AdamW, []

    def spy(groups, **kw):
        captured.append([(g["weight_decay"], list(g["params"])) for g in groups]); return real(groups, **kw)

    torch.optim.AdamW = spy
    try:
        dry_train("wd", ["--moe-k", "4", "--attn-groups", "3", "--exit-steps", "6"])
    finally:
        torch.optim.AdamW = real
    (wd0, dec), (wd1, nod) = captured[0]
    torch.manual_seed(0)
    m = TR.build_student(args_for(["--moe-k", "4", "--attn-groups", "3", "--exit-steps", "6"]))
    names = [n for n, _ in m.named_parameters()]
    exp_dec = [n for n, p in m.named_parameters() if p.ndim >= 2 and n not in
               ("vit.cls_token", "vit.pos_embed", "gate_table", "fc1_b", "fc2_b")]
    assert wd0 == 0.05 and wd1 == 0.0 and len(dec) == len(exp_dec) and len(dec) + len(nod) == len(names)
    assert "fc1_w" in exp_dec and "gate.weight" in exp_dec
    print(f"  recipe equals single mode; decayed tensors {len(dec)} of {len(names)}")


def test_single_mode_default_lr():
    def run(tag, extra):
        out = OUT / tag
        TR.main(["--mode", "single", "--arch", TI, "--synthetic", "8", "--batch", "4", "--eval-batch", "4",
                 "--epochs", "1", "--max-steps", "2", "--device", "cpu", "--no-amp", "--workers", "0",
                 "--out", str(out)] + extra)
        return torch.load(out / "best.pt", map_location="cpu", weights_only=False)["model"]

    a, b, c = run("s_def", []), run("s_5e5", ["--lr", "5e-5"]), run("s_2e4", ["--lr", "2e-4"])
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)
    print("  default lr == explicit 5e-5 (bitwise); 2e-4 differs")


def test_deploy_fixed_steps():
    from model_merge_and_timm import deploy
    torch.manual_seed(0)
    a = args_for(["--moe-k", "4", "--attn-groups", "3", "--exit-steps", "6", "8", "10"])
    for hard in (False, True):
        m = TR.build_student(a); randomise(m, 11); m.hard = hard; m.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            ref = {n: o for n, o in zip(m.exit_steps, m.exits(x))}
            for n in (6, 8, 10, 12):
                dep = deploy(m, a, 224, n)
                assert dep["macs"] == hand_macs(224, n, 4, hard)
                assert float((dep["module"](x) - ref[n]).abs().max()) < 1e-5
    print("  deploy at 6/8/10/12 steps equals the exit logits, soft and hard")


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
