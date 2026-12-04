"""MoE-loop tests: moeloop mode (model_moe_loop.py), its MACs, training/eval dry runs, export and latency smoke,
plus the --lr option of single mode and the --res option of timm-single. CPU, random weights standing in for the checkpoint, no
downloads. Run: python -B tests/test_moe_loop.py. Outputs go to tests/_moe_loop/ (overwritten per run).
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
import torch.nn as nn  # noqa: E402

import bench_latency as BL  # noqa: E402
import evaluate as ER  # noqa: E402
import export_onnx as EX  # noqa: E402
import macs as M  # noqa: E402
import train as TR  # noqa: E402
from model_moe_loop import MoELoop, group_members, moe_schedules  # noqa: E402
from model_two_pass import create_vit  # noqa: E402

TI = "vit_tiny_patch16_224"
OUT = ROOT / "tests" / "_moe_loop"
D, H, C, T, P = 192, 768, 45, 12, 196


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def _src(seed=0, noise=0.02):
    """Plain timm ViT-Ti with random weights, every parameter perturbed (LayerNorms and biases too)."""
    torch.manual_seed(seed)
    v = create_vit(TI, C, dynamic=False).eval()
    g = torch.Generator().manual_seed(seed + 100)
    for p in v.parameters():
        p.add_(noise * torch.randn(p.shape, generator=g))
    return v


def _moe(k=12, a=12, exits=None, init="mean", src=None, **kw):
    torch.manual_seed(1)
    m = MoELoop(TI, C, k, a, exits, init, **kw)
    if src is not None:
        m.init_from_vit(src)
    return m.eval()


@torch.no_grad()
def _plain_trunc(v, x, n):
    t = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
    for blk in v.blocks[:n]:
        t = blk(t)
    return v.forward_head(v.norm(t))


def _linear(w, b):
    lin = nn.Linear(w.shape[1], w.shape[0])
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(b)
    return lin


@torch.no_grad()
def _slow(m, x, ns, mode):
    """Per-sample reference: builds the mixed MLP (soft) or takes the arg-max expert (hard) explicitly."""
    res = {n: [] for n in ns}
    for b in range(x.shape[0]):
        t = m.embed(x[b:b + 1])
        for s in range(max(ns)):
            t = t + m.scale_attn[s] * m.attn[m.attn_index[s]](m.norm1[s](t))
            if m.K == 1:
                fc1, fc2 = _linear(m.fc1_w[0], m.fc1_b[0]), _linear(m.fc2_w[0], m.fc2_b[0])
            else:
                lg = m.gate_table[s] + m.gate.weight @ t[0, 0] + m.gate.bias
                if mode == "hard":
                    k = int(lg.argmax())
                    fc1, fc2 = _linear(m.fc1_w[k], m.fc1_b[k]), _linear(m.fc2_w[k], m.fc2_b[k])
                else:
                    a = torch.softmax(lg, 0)
                    w1, b1 = torch.zeros(H, D), torch.zeros(H)
                    w2, b2 = torch.zeros(D, H), torch.zeros(D)
                    for k in range(m.K):
                        w1 += a[k] * m.fc1_w[k]; b1 += a[k] * m.fc1_b[k]
                        w2 += a[k] * m.fc2_w[k]; b2 += a[k] * m.fc2_b[k]
                    fc1, fc2 = _linear(w1, b1), _linear(w2, b2)
            t = t + m.scale_mlp[s] * fc2(nn.GELU()(fc1(m.norm2[s](t))))
            if s + 1 in ns:
                res[s + 1].append(m.exit_head[str(s + 1)](m.exit_norm[str(s + 1)](t[:, 0])))
    return [torch.cat(res[n]) for n in ns]


@torch.no_grad()
def _randomise_router(m, seed=3, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    m.gate_table.copy_(scale * torch.randn(m.gate_table.shape, generator=g))
    m.gate.weight.copy_(0.2 * torch.randn(m.gate.weight.shape, generator=g))
    m.gate.bias.copy_(0.5 * torch.randn(m.gate.bias.shape, generator=g))
    m.scale_attn.copy_(1 + 0.1 * torch.randn(T, generator=g))
    m.scale_mlp.copy_(1 + 0.1 * torch.randn(T, generator=g))


# ------------------------------------------------------------------ equality with the plain ViT
@torch.no_grad()
def test_m1_k12_a12_equals_plain_timm_and_every_exit():
    v = _src(0)
    x = _x(3, seed=1)
    ref = v(x)
    m = _moe(12, 12, list(range(1, 13)), src=v)
    errs = {}
    for hard in (False, True):
        m.hard = hard
        errs["hard" if hard else "soft"] = (m.single(x) - ref).abs().max().item()
        ex = m.exits(x)
        per = [(ex[n - 1] - _plain_trunc(v, x, n)).abs().max().item() for n in range(1, 13)]
        errs[("hard" if hard else "soft") + "_exits_max"] = max(per)
        if not hard:
            print(f"  soft, max |exit n - (first n blocks, norm, head)| for n = 1..12: "
                  f"{['%.1e' % e for e in per]}")
    # with the leak removed (gate init 40: 11 e^-40 ~ 5e-17) the soft path is the plain ViT at float precision
    m40 = _moe(12, 12, None, src=v, gate_init=40.0)
    errs["soft_gate40"] = (m40.single(x) - ref).abs().max().item()
    m12 = _moe(12, 12, list(range(1, 13)), src=v, gate_init=12.0)
    e12 = max((o - _plain_trunc(v, x, n + 1)).abs().max().item() for n, o in enumerate(m12.exits(x)))
    print(f"  for reference, gate init 12 (not the default, not asserted): max error over exits {e12:.2e}")
    assert m.gate_init == 16.0
    print(f"  max |moeloop - plain timm ViT-Ti| {({k: '%.2e' % e for k, e in errs.items()})}; "
          f"plain logits max |.| {ref.abs().max().item():.2f}")
    assert max(errs.values()) < 1e-4, errs
    # build_student path (the train student) gives the same structure and the step-12 exit
    a = TR.parser().parse_args(["--mode", "moeloop", "--arch", TI, "--out", "u", "--synthetic", "2"])
    s = TR.build_student(a)
    s.init_from_vit(v)
    assert (s.eval().single(x) - ref).abs().max().item() < 1e-4 and s.exit_steps == (12,)


# ------------------------------------------------------------------ mixing
@torch.no_grad()
def test_m2_soft_mixing_equals_slow_per_sample_loop():
    for k, a, exits in ((4, 3, [6, 9, 12]), (12, 12, [12]), (5, 2, [3, 12])):
        m = _moe(k, a, exits, src=_src(2))
        _randomise_router(m)
        x = _x(3, seed=4)
        fast, slow = m.exits(x), _slow(m, x, list(m.exit_steps), "soft")
        err = max((f - s).abs().max().item() for f, s in zip(fast, slow))
        # the mixture is really per image: gate probabilities differ between the images
        lg = m.gate_logits(0, m.embed(x)[:, 0] + m.attn[0](m.norm1[0](m.embed(x)))[:, 0])
        spread = (lg.softmax(-1).max(0).values - lg.softmax(-1).min(0).values).max().item()
        print(f"  K={k} A={a} exits {exits}: max |batched mix - per-sample explicit mix| {err:.2e}, "
              f"spread of gate probabilities over images at step 0 {spread:.3f}")
        assert err < 1e-4 and spread > 1e-3


@torch.no_grad()
def test_m3_hard_equals_argmax_expert():
    for k, a in ((4, 3), (12, 6)):
        m = _moe(k, a, [8, 12], src=_src(3))
        _randomise_router(m, seed=5, scale=2.0)
        x = _x(4, seed=6)
        m.hard = True
        hard, slow = m.exits(x), _slow(m, x, [8, 12], "hard")
        err = max((f - s).abs().max().item() for f, s in zip(hard, slow))
        m.hard = False
        soft = m.exits(x)
        diff = (soft[-1] - hard[-1]).abs().max().item()
        m.train(); m.hard = True
        tr = m.exits(x)  # training always mixes
        m.eval()
        print(f"  K={k} A={a}: max |hard - explicit arg-max expert| {err:.2e}; |soft - hard| {diff:.3f}; "
              f"train mode with hard=True equals soft: {(tr[-1] - soft[-1]).abs().max().item():.1e}")
        assert err < 1e-4 and diff > 1e-4 and (tr[-1] - soft[-1]).abs().max().item() < 1e-5
        m.hard = False


# ------------------------------------------------------------------ initialisation
@torch.no_grad()
def test_m4_merged_initial_parameters():
    v = _src(4)
    B = v.blocks
    for k, a in ((4, 3), (6, 2), (1, 1), (5, 4), (12, 1), (3, 12)):
        for init in ("mean", "first"):
            m = _moe(k, a, [6, 12], init=init, src=v)

            def ref(ts):
                return torch.stack(ts).mean(0) if init == "mean" else ts[0]
            worst = 0.0
            for j in range(k):
                mem = group_members(j, k)
                assert mem == [t for t in range(12) if (t * k) // 12 == j] and mem
                for got, name in ((m.fc1_w[j], "fc1.weight"), (m.fc1_b[j], "fc1.bias"),
                                  (m.fc2_w[j], "fc2.weight"), (m.fc2_b[j], "fc2.bias")):
                    exp = ref([dict(B[t].mlp.named_parameters())[name] for t in mem])
                    worst = max(worst, (got - exp).abs().max().item())
            for j in range(a):
                mem = group_members(j, a)
                for name, got in m.attn[j].named_parameters():
                    exp = ref([dict(B[t].attn.named_parameters())[name] for t in mem])
                    worst = max(worst, (got - exp).abs().max().item())
            for t in range(12):
                for got, exp in ((m.norm1[t].weight, B[t].norm1.weight), (m.norm2[t].bias, B[t].norm2.bias)):
                    worst = max(worst, (got - exp).abs().max().item())
            for n in (6, 12):
                worst = max(worst, (m.exit_head[str(n)].weight - v.head.weight).abs().max().item(),
                            (m.exit_norm[str(n)].weight - v.norm.weight).abs().max().item())
            assert worst < 1e-6, (k, a, init, worst)
            assert torch.equal(m.scale_attn, torch.ones(12)) and torch.equal(m.scale_mlp, torch.ones(12))
            if k > 1:
                exp_t = torch.zeros(12, k)
                for t in range(12):
                    exp_t[t, (t * k) // 12] = 16.0
                assert torch.equal(m.gate_table, exp_t)
                assert m.gate.weight.abs().sum() == 0 and m.gate.bias.abs().sum() == 0
            else:
                assert m.gate is None and m.gate_table is None
        # a distinct first and mean init exists whenever a group has more than one member
        if k < 12:
            mf, mm = _moe(k, a, None, "first", v), _moe(k, a, None, "mean", v)
            assert (mf.fc1_w - mm.fc1_w).abs().max() > 1e-4
    print("  mean / first initial parameters match for (K, A) = (4,3), (6,2), (1,1), (5,4), (12,1), (3,12)")
    # load_vit from a checkpoint file gives the same parameters as init_from_vit
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": v.state_dict()}, OUT / "src_vit.pt")
    m1, m2 = _moe(4, 3, None, src=v), _moe(4, 3)
    m2.load_vit(str(OUT / "src_vit.pt"))
    assert all(torch.equal(p, q) for p, q in zip(m1.state_dict().values(), m2.state_dict().values()))


def test_m5_attention_group_mapping():
    exp = {12: list(range(12)), 6: [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], 4: [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
           3: [0] * 4 + [1] * 4 + [2] * 4, 2: [0] * 6 + [1] * 6, 1: [0] * 12}
    x = _x(1, seed=7)
    for a, idx in exp.items():
        m = _moe(4, a)
        assert m.attn_index == idx and len(m.attn) == a, (a, m.attn_index)
        calls = []
        hooks = [mod.register_forward_hook(lambda mod_, i_, o_, j=j: calls.append(j)) for j, mod in enumerate(m.attn)]
        with torch.no_grad():
            m.single(x)
        for h in hooks:
            h.remove()
        assert calls == idx, (a, calls)
    print(f"  step -> attention group, recorded by forward hooks: {exp}")


def test_m6_gradients_reach_every_parameter():
    torch.manual_seed(0)
    teacher = create_vit(TI, C, dynamic=False).eval()
    for k, a, exits in ((4, 3, [6, 8, 10]), (12, 12, None), (1, 1, [6])):
        m = _moe(k, a, exits, src=_src(5)).train()
        args = TR.parser().parse_args(["--mode", "moeloop", "--arch", TI, "--out", "u", "--synthetic", "2"])
        loss, outs = TR.compute_loss(m, teacher, _x(2, seed=8), torch.tensor([3, 4]), args)
        loss.backward()
        zero = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum().item() == 0]
        g = {n: p.grad.abs().sum().item() for n, p in m.named_parameters()
             if n in ("fc1_w", "fc2_w", "fc1_b", "gate_table", "gate.weight", "gate.bias", "scale_attn",
                      "scale_mlp", "attn.0.qkv.weight", "norm1.11.weight")}
        print(f"  K={k} A={a} exits {list(m.exit_steps)}: loss {loss.item():.3f}, params without gradient {zero}; "
              f"grad L1 {({n: '%.2e' % v for n, v in g.items()})}")
        assert not zero and math.isfinite(loss.item()) and len(outs) == len(m.exit_steps)
    # the loss is CE+KD(final) + sum over earlier exits of CE+KD(teacher) + KD(detached final)
    m = _moe(4, 3, [6, 9], src=_src(5)).train()
    args = TR.parser().parse_args(["--mode", "moeloop", "--arch", TI, "--out", "u", "--synthetic", "2"])
    x, y = _x(2, seed=9), torch.tensor([1, 2])
    with torch.no_grad():
        loss, _ = TR.compute_loss(m, teacher, x, y, args)
        o, tl = m.exits(x), teacher(x)
        exp = TR.kd_ce(o[2], tl, y, args) + sum(TR.kd_ce(o[i], tl, y, args) + TR.self_kd(o[i], o[2], args)
                                                 for i in (0, 1))
    assert abs(loss.item() - exp.item()) < 1e-5


# ------------------------------------------------------------------ parameters and MACs
def _hand_params(k, a, n_exits):
    embed = 768 * D + D + D + 197 * D
    attn = a * (D * 3 * D + 3 * D + D * D + D)
    steps = T * (4 * D + 2)
    experts = k * (D * H + H + H * D + D)
    router = (T * k + D * k + k) if k > 1 else 0
    exits = n_exits * (2 * D + D * C + C)
    return embed + attn + steps + experts + router + exits


def test_m7_unique_parameter_count():
    plain = sum(p.numel() for p in create_vit(TI, C).parameters())
    rows = []
    for k, a in ((12, 12), (4, 1), (1, 1)):
        for exits in (None, [6, 8, 10]):
            m = _moe(k, a, exits)
            got = sum(p.numel() for p in m.parameters())
            ids = {id(p) for p in m.parameters()}
            assert len(ids) == len(list(m.parameters()))
            exp = _hand_params(k, a, len(m.exit_steps))
            rows.append((k, a, len(m.exit_steps), got))
            assert got == exp, (k, a, exits, got, exp)
    m = _moe(12, 12)
    assert sum(p.numel() for p in m.parameters()) == plain + 24 + 12 * 12 + 192 * 12 + 12
    print(f"  (K, A, exits, unique params): {rows}; plain ViT-Ti {plain:,}")


def _hand_step(n, k, hard):
    qkv, proj = n * D * 3 * D, n * D * D
    att = n * n * D + n * n * D
    mlp = n * D * H + n * H * D
    mix = 0 if (hard or k == 1) else k * (D * H + H + H * D + D)
    gate = D * k if k > 1 else 0
    return qkv + proj + att + mlp + mix + gate


def test_m8_macs_hand_formula_flop_counter_and_exit_accounting():
    for r in (160, 224):
        p = (r // 16) ** 2
        for k in (1, 4, 12):
            for hard in (False, True):
                for n in (6, 8, 10, 12):
                    exp = p * 768 * D + n * _hand_step(p + 1, k, hard) + D * C
                    assert M.moeloop_alone(D, r, n, k, hard) == exp, (r, k, hard, n)
                sch = [6, 8, 10, 12]
                exp = [p * 768 * D + e * _hand_step(p + 1, k, hard) + (j + 1) * D * C for j, e in enumerate(sch)]
                assert M.moeloop_schedule(D, r, sch, k, hard) == exp
        assert M.moeloop_alone(D, r, 8, 1) == M.depth_alone(D, r, 8)
        assert M.moeloop_schedule(D, r, [6, 12], 1) == M.depth_schedule(D, r, [6, 12])
    # FlopCounterMode on the model itself (fused attention switched off by flop_macs)
    rows = []
    for k, a, hard in ((12, 12, False), (12, 12, True), (4, 3, False), (1, 1, False)):
        m = _moe(k, a, None, hard=hard)
        fc, f = M.flop_macs(m, 224), M.moeloop_alone(D, 224, 12, k, hard)
        rows.append((k, a, "hard" if hard else "soft", fc, f, round(f / M.REF, 5)))
        assert fc == f, rows[-1]
    print(f"  (K, A, mix, FlopCounterMode, formula, rel) {rows}")
    print(f"  mixing overhead per step at K=12 soft: {12 * (2 * D * H + H + D):,} MACs vs attention+MLP "
          f"{_hand_step(197, 1, True):,}")
    # cumulative exit accounting: every sample counted once, mean cost equals the per-sample sum
    rng = np.random.default_rng(0)
    n, sch = 500, (6, 8, 12)
    cc = M.moeloop_schedule(D, 224, sch, 4)
    confs = [rng.random(n) for _ in sch]
    preds = [rng.integers(0, C, n) for _ in sch]
    for th in (0.0, 0.3, 0.7, 1.01):
        pred, counts, taken, mean = ER.multi_exit_accounting(confs, preds, th, cc)
        hand_taken = []
        for i in range(n):
            j = next((j for j in range(len(sch) - 1) if confs[j][i] >= th), len(sch) - 1)
            hand_taken.append(j)
        hand_taken = np.array(hand_taken)
        assert sum(counts) == n and (taken == hand_taken).all()
        assert abs(mean - np.mean([cc[j] for j in hand_taken])) < 1e-6
        assert (pred == np.stack(preds)[hand_taken, np.arange(n)]).all()
    print(f"  cumulative costs (6/8/12, K=4 soft): {[round(c / M.REF, 5) for c in cc]}; accounting checked at 4 thresholds")


# ------------------------------------------------------------------ dry runs
def _common(out):
    return ["--arch", TI, "--out", str(out), "--synthetic", "8", "--batch", "4", "--eval-batch", "4", "--epochs", "1",
            "--max-steps", "2", "--device", "cpu", "--no-amp", "--teacher-arch", TI]


def test_m9_dry_runs_and_eval():
    runs = {"moe_k4a3": ["--moe-k", "4", "--attn-groups", "3"],
            "moe_k4a3_ex": ["--moe-k", "4", "--attn-groups", "3", "--exit-steps", "6", "8", "10"],
            "moe_k12a12_hard_ex": ["--moe-hard", "--exit-steps", "8", "--moe-init", "first"]}
    for name, extra in runs.items():
        out = OUT / name
        r = TR.main(["--mode", "moeloop", *_common(out), *extra])
        assert r["steps"] == 2 and (out / "best.pt").exists()
        h = json.loads((out / "history.json").read_text(encoding="utf-8"))
        init = h["initial_val"]
        assert set(init) >= {"val_soft", "val_hard", "exits"}
        assert len(init["val_soft"]["top1"]) == len(init["exits"]) and init["val_soft"]["n"] == 4
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        print(f"  {name}: 2 steps, exits {init['exits']}, EVAL0 soft {init['val_soft']['top1']} "
              f"hard {init['val_hard']['top1']} (random weights, 4 images)")
        for mix in ("ckpt", "soft", "hard"):
            s = ER.main(["--ckpt", str(out / "best.pt"), "--out", str(out / f"eval_{mix}"), "--tag", name,
                         "--synthetic", "6", "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0", "50",
                         "--val-match", "0", "--moe-mix", mix])
            hard = (mix == "hard") or (mix == "ckpt" and ck["args"]["moe_hard"])
            assert s["macs"]["mixing"].startswith("hard" if hard else "soft")
            ex = init["exits"]
            for n in ex:
                for split in ("val", "test"):
                    assert (out / f"eval_{mix}" / "logits" / f"{name}_exit{n}_{split}.npy").exists()
                assert s["per_pass"][f"exit{n}"]["test"]["rel_macs"] == M.moeloop_alone(D, 224, n, ck["args"]["moe_k"],
                                                                                          hard) / M.REF
            assert (out / f"eval_{mix}" / f"{name}_curve.csv").exists()
            for row in s["chosen"]:
                if row.get("threshold") is not None:
                    cnt = [int(c) for c in row["test_exit_counts"].split("/")]
                    assert sum(cnt) == row["test_n"] == 6
            assert any("val-match" in str(rw.get("note", "")) for rw in s["chosen"])
        assert set(s["macs"]["schedules"]) == {"/".join(map(str, sc)) for sc in moe_schedules(ex)}
    # --epochs 0: zero-step evaluation only
    out = OUT / "moe_eval0"
    TR.main(["--mode", "moeloop", "--arch", TI, "--out", str(out), "--synthetic", "8", "--batch", "4",
             "--eval-batch", "4", "--device", "cpu", "--no-amp", "--teacher-arch", TI,
             "--epochs", "0", "--moe-k", "6", "--attn-groups", "2"])
    h = json.loads((out / "history.json").read_text(encoding="utf-8"))
    assert h["history"] == [] and "val_soft" in h["initial_val"]
    print(f"  --epochs 0 (zero-step evaluation): {h['initial_val']['val_soft']['top1']}")
    # weight-decay split
    m = _moe(4, 3, [6])
    nd = [n for n, _ in m.named_parameters() if n.endswith(MoELoop.NO_DECAY_SUFFIXES)]
    assert set(nd) == {"gate_table", "fc1_b", "fc2_b", "scale_attn", "scale_mlp"}
    try:
        TR.main(["--mode", "moeloop", *_common(OUT / "bad"), "--exit-steps", "13"])
        raise AssertionError("accepted exit step 13")
    except SystemExit:
        pass


@torch.no_grad()
def test_m10_deploy_graph_equals_model():
    from model_merge_and_timm import deploy
    errs = {}
    for hard in (False, True):
        for n in (6, 8, 10, 12):
            for res in (224, 160):
                a = TR.parser().parse_args(["--mode", "moeloop", "--arch", TI, "--out", "u", "--synthetic", "2",
                                            "--moe-k", "4", "--attn-groups", "3", "--exit-steps", "6", "8", "10",
                                            "--res", str(res)])
                m = TR.build_student(a).eval()
                _randomise_router(m)
                m.hard = hard
                x = _x(2, res, seed=10)
                ref = m.exits(x, [n])[0]
                dep = deploy(m, a, res, n)
                errs[(hard, n, res)] = (dep["module"](x) - ref).abs().max().item()
                assert dep["macs"] == M.moeloop_alone(D, res, n, 4, hard)
    print(f"  max |deploy graph - exits()| over soft/hard, steps 6/8/10/12, res 224/160: {max(errs.values()):.1e}")
    assert max(errs.values()) < 1e-5


def test_m11_export_onnx_and_bench_latency():
    try:
        import onnxruntime  # noqa: F401
        have_ort = True
    except ImportError:
        have_ort = False
        print("  onnxruntime is not installed: the PyTorch comparison is skipped")
    od = OUT / "onnx"
    ck = OUT / "moe_k4a3_ex" / "best.pt"
    secrets = [s for s in {os.environ.get("USERNAME"), os.environ.get("USER"), os.environ.get("COMPUTERNAME"),
                           str(Path.home())} if s]
    for extra in (["--depth", "8", "--moe-mix", "soft"], ["--depth", "8", "--moe-mix", "hard"],
                  ["--moe-mix", "hard"], ["--depth", "6"]):
        info = EX.main(["--ckpt", str(ck), "--out-dir", str(od), "--n-check", "16", *extra])
        js = (od / info["file"].replace(".onnx", ".json")).read_text(encoding="utf-8")
        for s in secrets:
            assert s.lower() not in js.lower(), "user or host name written to the JSON"
        c = info["check"]
        hard = "hard" in extra
        assert info["macs"] == M.moeloop_alone(D, 224, info["moeloop"]["steps"], 4, hard)
        print(f"  {info['file']}: params {info['params']:,}, rel MACs {info['rel_macs_vs_vit_b_224']:.5f}, "
              f"max diff {c.get('max_abs_logit_diff')}, argmax equal {c.get('argmax_equal')}/{c.get('n_inputs')}")
        if have_ort:
            assert c["passed"] is True, c
    # randomised router: the arg-max expert differs between inputs, so a traced graph that froze the
    # index would disagree with PyTorch on some of the 32 inputs
    a = TR.parser().parse_args(["--mode", "moeloop", "--arch", TI, "--out", "~/lpcv/runs/moe_rand_router",
                                "--synthetic", "2", "--moe-k", "4", "--attn-groups", "3", "--moe-hard"])
    m = TR.build_student(a)
    _randomise_router(m, seed=11, scale=0.3)
    with torch.no_grad():
        m.gate.weight.mul_(20.0)
    rp = OUT / "moe_rand_router.pt"
    torch.save({"model": m.state_dict(), "mode": "moeloop", "args": vars(a), "epoch": 1}, rp)
    with torch.no_grad():
        m.eval()
        xs = torch.randn(32, 3, 224, 224, generator=torch.Generator().manual_seed(2))
        t = m.embed(xs)
        t = t + m.scale_attn[0] * m.attn[0](m.norm1[0](t))
        used = sorted(set(m.gate_logits(0, t[:, 0]).argmax(-1).tolist()))
    info = EX.main(["--ckpt", str(rp), "--out-dir", str(od), "--n-check", "32", "--depth", "12"])
    c = info["check"]
    print(f"  randomised router, hard: experts chosen at step 0 over 32 inputs {used}; ONNX max diff "
          f"{c.get('max_abs_logit_diff')}, argmax equal {c.get('argmax_equal')}/{c.get('n_inputs')}")
    assert len(used) > 1
    if have_ort:
        assert c["passed"] is True, c
    bench = OUT / "bench.jsonl"
    if bench.exists():
        bench.unlink()
    common = ["--device", "cpu", "--warmup", "1", "--iters", "5", "--out", str(bench)]
    runs = [["--mode", "moeloop", "--depth", str(n), "--moe-mix", mix, "--moe-k", "12", "--attn-groups", "12"]
            for n in (6, 8, 10, 12) for mix in ("soft", "hard")]
    runs += [["--mode", "moeloop", "--depth", "8", "--moe-k", "4", "--attn-groups", "1"],
             ["--ckpt", str(ck), "--depth", "10", "--moe-mix", "hard"]]
    for r in runs:
        rec = BL.main(r + common)
        assert rec["iters"] == 5 and rec["median_ms"] > 0 and rec["mode"] == "moeloop"
        print(f"  bench {rec['moeloop']} steps {rec['depth']}: median {rec['median_ms']:.1f} ms (CPU fp32, smoke only), "
              f"rel MACs {rec['rel_macs_vs_vit_b_224']:.5f}, params {rec['params']:,}")
    recs = [json.loads(s) for s in bench.read_text(encoding="utf-8").strip().splitlines()]
    assert len(recs) == len(runs)
    assert recs[0]["macs"] == M.moeloop_alone(D, 224, 6, 12, False) and recs[1]["macs"] == M.moeloop_alone(D, 224, 6, 12, True)


# ------------------------------------------------------------------ --lr and --res options
def test_l1_single_lr_and_timm_single_res():
    for lr in ("1e-4", "2e-4"):
        out = OUT / f"single_lr{lr}"
        r = TR.main(["--mode", "single", "--res", "224", *_common(out), "--lr", lr])
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        log = (out / "log.txt").read_text(encoding="utf-8")
        assert r["steps"] == 2 and ck["args"]["lr"] == float(lr) and f'"lr": {float(lr)}' in log
    print("  single mode: --lr 1e-4 and 2e-4 recorded in args and log")
    for res in (160, 192):
        out = OUT / f"ts_fastvit_r{res}"
        r = TR.main(["--mode", "timm-single", "--arch", "fastvit_t8", "--res", str(res), "--out", str(out),
                     "--synthetic", "8", "--batch", "4", "--eval-batch", "4", "--epochs", "1", "--max-steps", "2",
                     "--device", "cpu", "--no-amp", "--teacher-arch", TI, "--lr", "2e-4"])
        assert r["steps"] == 2
        s = ER.main(["--ckpt", str(out / "best.pt"), "--out", str(out / "eval"), "--tag", f"ts{res}", "--synthetic", "4",
                     "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0"])
        from model_merge_and_timm import TimmSingle
        exp = M.flop_macs(TimmSingle("fastvit_t8", 45).deploy_copy(), res)
        assert s["macs"]["single"] == exp and exp < M.flop_macs(TimmSingle("fastvit_t8", 45).deploy_copy(), 224)
        print(f"  timm-single fastvit_t8 --res {res}: 2 steps, eval rel MACs {exp / M.REF:.5f}")


def test_l2_lr_schedule_peak():
    """The optimizer's lr after warmup equals --lr (one warmup step per epoch with 1 step/epoch)."""
    seen = []
    orig = torch.optim.lr_scheduler.LambdaLR.step

    def spy(self, *a, **k):
        orig(self, *a, **k)
        seen.append(self.optimizer.param_groups[0]["lr"])
    torch.optim.lr_scheduler.LambdaLR.step = spy
    try:
        TR.main(["--mode", "single", "--res", "224", "--arch", TI, "--out", str(OUT / "lr_spy"), "--synthetic", "4",
                 "--batch", "4", "--eval-batch", "4", "--epochs", "3", "--device", "cpu", "--no-amp",
                 "--teacher-arch", TI, "--lr", "1e-4"])
    finally:
        torch.optim.lr_scheduler.LambdaLR.step = orig
    print(f"  lr per step with --lr 1e-4, 3 epochs of 1 step: {seen}")
    assert abs(max(seen) - 1e-4) < 1e-12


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
