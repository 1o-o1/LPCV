"""CPU tests of the depth-exit and nested-width models, their MAC counts, exit accounting and dry runs.
Random weights, no downloads.

Run: python -B tests/test_depth_exit.py
Outputs go to tests/_depth_exit/ and are overwritten per run.
"""
import copy
import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import cascade as CASC  # noqa: E402
import macs as M  # noqa: E402
from evaluate import CURVE_GRID, curve_rows, exit_accounting, main as eval_main, multi_exit_accounting  # noqa: E402
from model_depth_exit import EVAL_EXITS, SCHEDULES, DepthViT, WLoop  # noqa: E402
from model_two_pass import create_vit  # noqa: E402
from train import compute_loss, kd_ce, main as train_main, parser, resize  # noqa: E402

TI, S = "vit_tiny_patch16_224", "vit_small_patch16_224"
TOL = 1e-5
OUT = ROOT / "tests" / "_depth_exit"


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


def _plain(arch, sd):
    p = create_vit(arch, 45, dynamic=False)
    p.load_state_dict(sd, strict=True)
    return p.eval()


def _wloop(seed=0):
    torch.manual_seed(seed)
    return WLoop(S, 45).eval()


def _tiny_ckpt(seed=7):
    """Random ViT-Ti weights saved like a fine-tuned checkpoint ({'model': state_dict})."""
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    t = create_vit(TI, 45, dynamic=False)
    with torch.no_grad():  # make the head/norm non-trivial so a wrong copy would show
        t.norm.weight.normal_(1.0, 0.1); t.norm.bias.normal_(0, 0.1); t.head.weight.normal_(0, 0.05)
        t.head.bias.normal_(0, 0.05)
    path = OUT / "tiny_init.pt"
    torch.save({"model": t.state_dict()}, path)
    return path, t.eval()


# ---------------------------------------------------------------- depth
@torch.no_grad()
def test_depth_full_equals_timm():
    x = _x()
    for arch in (TI, S):
        torch.manual_seed(0)
        m = DepthViT(arch, 45).eval()
        ref = _plain(arch, m.vit.state_dict())(x)
        outs = m.exits(x, EVAL_EXITS)
        ln, lf = m(x, 8)
        err = max((outs[-1] - ref).abs().max().item(), (lf - ref).abs().max().item())
        print(f"  {arch}: max |depth n=12 - timm forward| = {err:.2e}")
        assert len(outs) == 4 and err < TOL


@torch.no_grad()
def test_truncated_equals_first_n_blocks():
    x = _x(seed=1)
    torch.manual_seed(0)
    m = DepthViT(TI, 45).eval()
    outs = dict(zip(EVAL_EXITS, m.exits(x, EVAL_EXITS)))
    for n in (6, 8, 10):
        ref = _plain(TI, m.vit.state_dict())
        ref.blocks = ref.blocks[:n]  # timm forward with only the first n blocks, then norm and head
        r = ref(x)
        ln, _ = m(x, n)
        alone = m.exits(x, [n])[0]
        err = max((outs[n] - r).abs().max().item(), (ln - r).abs().max().item(), (alone - r).abs().max().item())
        print(f"  n={n}: max |truncated - timm first {n} blocks + norm + head| = {err:.2e}")
        assert err < TOL
    assert (outs[6] - outs[12]).abs().max().item() > 1e-3  # the exits differ


def test_cumulative_cost_by_hand():
    # 6 samples, schedule of 4 exits with cumulative costs 10, 25, 45, 70 (arbitrary units)
    conf = [np.array([0.9, 0.1, 0.1, 0.1, 0.6, 0.2]),
            np.array([0.0, 0.8, 0.1, 0.1, 0.9, 0.3]),
            np.array([0.0, 0.0, 0.7, 0.2, 0.9, 0.4]),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])]
    preds = [np.array([1, 1, 1, 1, 1, 1]) * k for k in (1, 2, 3, 4)]
    cc = [10, 25, 45, 70]
    pred, counts, taken, cm = multi_exit_accounting(conf, preds, 0.5, cc)
    # by hand at th 0.5: s0 exit0, s1 exit1, s2 exit2, s3 last, s4 exit0 (0.6), s5 last
    exp_taken = [0, 1, 2, 3, 0, 3]
    exp_cost = (10 + 25 + 45 + 70 + 10 + 70) / 6
    print(f"  th 0.5: taken {taken.tolist()} counts {counts} mean cost {cm:.4f} (hand {exp_cost:.4f})")
    assert taken.tolist() == exp_taken and counts == [2, 1, 1, 2] and sum(counts) == 6
    assert pred.tolist() == [1, 2, 3, 4, 1, 4] and abs(cm - exp_cost) < 1e-12
    _, counts, _, cm = multi_exit_accounting(conf, preds, 0.0, cc)
    assert counts == [6, 0, 0, 0] and cm == 10
    _, counts, _, cm = multi_exit_accounting(conf, preds, 1.01, cc)
    assert counts == [0, 0, 0, 6] and cm == 70
    # K = 2 agrees with the two-pass accounting (exit_accounting) on random data
    rng = np.random.default_rng(0)
    c1 = rng.random(500); p1 = rng.integers(0, 45, 500); p2 = rng.integers(0, 45, 500)
    for th in (0.0, 0.3, 0.77, 1.01):
        a = exit_accounting(c1, p1, p2, th, 3.0, 8.0)
        b = multi_exit_accounting([c1, rng.random(500)], [p1, p2], th, [3.0, 8.0])
        assert (a[0] == b[0]).all() and [a[1], a[2]] == b[1] and a[3] == b[3]
    # depth schedule costs from macs.py on the same rule
    d, p = 192, 196
    blk = lambda n: n * (12 * 197 * d * d + 2 * 197 * 197 * d)  # noqa: E731
    hand = [p * 768 * d + blk(6) + d * 45, p * 768 * d + blk(8) + 2 * d * 45,
            p * 768 * d + blk(10) + 3 * d * 45, p * 768 * d + blk(12) + 4 * d * 45]
    assert M.depth_schedule(d, 224, (6, 8, 10, 12)) == hand
    assert M.depth_schedule(d, 224, (8, 12)) == [hand[1] - d * 45, hand[3] - 2 * d * 45]
    # curve on synthetic logits: every sample counted once at every threshold
    n = 50
    lg = {sp: {f"exit{k}": rng.normal(0, 2, (n, 45)).astype(np.float16) for k in EVAL_EXITS} for sp in ("val", "test")}
    lab = {sp: rng.integers(0, 45, n) for sp in ("val", "test")}
    rows = curve_rows(lg, lab, ["exit6", "exit8", "exit10", "exit12"], hand, ["val", "test"])
    assert len(rows) == len(CURVE_GRID) == 102
    for r in rows:
        for sp in ("val", "test"):
            assert sum(int(c) for c in r[f"{sp}_exit_counts"].split("/")) == n
    assert rows[0]["test_mean_rel_macs"] == round(hand[0] / M.REF, 5)
    assert rows[-1]["test_mean_rel_macs"] == round(hand[-1] / M.REF, 5)
    print("  multi-exit accounting matches hand values; K=2 equals exit_accounting; curve counts sum to n")


def test_depth_loss():
    args = parser().parse_args(["--mode", "depth", "--arch", TI, "--out", "u", "--synthetic", "4"])
    torch.manual_seed(0)
    m = DepthViT(TI, 45).train()
    t = create_vit(TI, 45, dynamic=False).eval()
    x, y = _x(), torch.tensor([3, 9])
    seen = []
    orig = m.forward
    m.forward = lambda z, n: (seen.append(n), orig(z, n))[1]
    l1, _ = compute_loss(m, t, x, y, args, torch.Generator().manual_seed(0))
    l2, _ = compute_loss(m, t, x, y, args, torch.Generator().manual_seed(0))
    g = torch.Generator().manual_seed(1)
    for _ in range(30):
        compute_loss(m, t, x, y, args, g)
    n = seen[0]
    with torch.no_grad():
        ref_n = m.exits(x, [n])[0]
        ref_f = m.vit(x)
        tl = t(x)
    ref = kd_ce(ref_n, tl, y, args) + kd_ce(ref_f, tl, y, args)
    print(f"  sampled n {sorted(set(seen))}; loss {l1.item():.6f} == {l2.item():.6f}, manual {ref.item():.6f}")
    assert set(seen) == {6, 8, 10} and l1.item() == l2.item() and abs(l1.item() - ref.item()) < 1e-4


# ---------------------------------------------------------------- wloop
@torch.no_grad()
def test_wloop_pass2_equals_timm_vits():
    m = _wloop()
    x = _x(seed=2)
    ref = _plain(S, m.vit.state_dict())(x)
    err = (m.pass2(x) - ref).abs().max().item()
    _, l2 = m(x)
    err = max(err, (l2 - ref).abs().max().item())
    print(f"  max |wloop pass 2 - timm ViT-S| = {err:.2e}")
    assert err < TOL


@torch.no_grad()
def test_wloop_pass1_equals_sliced_vit_ti():
    m = _wloop()
    with torch.no_grad():  # non-trivial narrow head so the slice copy matters
        m.vit.norm.weight.normal_(1.0, 0.1); m.vit.head.weight.normal_(0, 0.05); m.vit.head.bias.normal_(0, 0.05)
    m.reset_narrow_head_from_slice()
    sd = m.narrow_state_dict()
    ti = _plain(TI, sd)  # strict load: every ViT-Ti parameter has a sliced source
    # independent spot checks of the slicing rule
    q = m.vit.blocks[3].attn.qkv.weight
    exp_qkv = torch.cat([q[0:192, :192], q[384:576, :192], q[768:960, :192]])
    assert torch.equal(sd["blocks.3.attn.qkv.weight"], exp_qkv)
    assert torch.equal(sd["blocks.3.mlp.fc1.weight"], m.vit.blocks[3].mlp.fc1.weight[:768, :192])
    assert torch.equal(sd["blocks.3.mlp.fc2.weight"], m.vit.blocks[3].mlp.fc2.weight[:192, :768])
    assert torch.equal(sd["pos_embed"], m.vit.pos_embed[..., :192])
    assert torch.equal(sd["patch_embed.proj.weight"], m.vit.patch_embed.proj.weight[:192])
    assert torch.equal(sd["head.weight"], m.vit.head.weight[:, :192])
    x = _x(seed=3)
    err = (m.pass1(x) - ti(x)).abs().max().item()
    print(f"  max |wloop pass 1 - timm ViT-Ti with sliced weights| = {err:.2e}")
    assert err < TOL


@torch.no_grad()
def test_narrow_init_tiny():
    path, ti = _tiny_ckpt()
    m = _wloop()
    before = {k: v.clone() for k, v in m.vit.state_dict().items()}
    x = _x(seed=4)
    l2_before = m.pass2(x)
    m.load_tiny(path)
    err = (m.pass1(x) - ti(x)).abs().max().item()
    # Parameters outside the slice keep their values. Inside the slice they hold the ViT-Ti values.
    q_old, q_new = before["blocks.0.attn.qkv.weight"], m.vit.blocks[0].attn.qkv.weight
    outside = torch.ones_like(q_new, dtype=torch.bool)
    for j in range(3):
        outside[j * 384:j * 384 + 192, :192] = False
    same_out = torch.equal(q_old[outside], q_new[outside])
    assert torch.equal(q_new[384:576, :192], ti.blocks[0].attn.qkv.weight[192:384])
    assert torch.equal(m.vit.norm.weight, before["norm.weight"]) and torch.equal(m.vit.head.weight, before["head.weight"])
    shift = (m.pass2(x) - l2_before).abs().max().item()
    print(f"  max |pass 1 - ViT-Ti| = {err:.2e}; weights outside slice unchanged {same_out}; "
          f"full-width logits moved by {shift:.3e} (perturbed start)")
    assert err < TOL and same_out and shift > 0


def test_gradients_from_both_passes_reach_slice():
    m = _wloop().train()
    x = _x(seed=5)
    W = m.vit.blocks[2].mlp.fc1.weight
    l1 = m.pass1(x)
    l1.square().mean().backward()
    g1 = W.grad.clone()
    in1, out1 = g1[:768, :192].abs().sum().item(), g1.abs().sum().item() - g1[:768, :192].abs().sum().item()
    m.zero_grad(set_to_none=True)
    m.pass2(x).square().mean().backward()
    in2 = W.grad[:768, :192].abs().sum().item()
    m.zero_grad(set_to_none=True)
    args = parser().parse_args(["--mode", "wloop", "--out", "u", "--synthetic", "4"])
    t = create_vit(TI, 45, dynamic=False).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    loss, outs = compute_loss(m, t, x, torch.tensor([1, 2]), args)
    loss.backward()
    names = ["patch_embed.proj.weight", "cls_token", "pos_embed", "blocks.0.attn.qkv.weight",
             "blocks.0.attn.proj.weight", "blocks.0.norm1.weight", "blocks.11.mlp.fc2.weight"]
    P = dict(m.vit.named_parameters())
    joint = {k: m.nar(P[k].grad).abs().sum().item() for k in names}
    print(f"  fc1 slice grad: pass1 only {in1:.3e} (outside slice {out1:.1e}), pass2 only {in2:.3e}; "
          f"joint loss reaches {sum(v > 0 for v in joint.values())}/{len(names)} sliced params; "
          f"norm_n/head_n grads {m.norm_n.weight.grad is not None}/{m.head_n.weight.grad is not None}")
    assert in1 > 0 and out1 == 0.0 and in2 > 0 and all(v > 0 for v in joint.values())
    assert m.head_n.weight.grad.abs().sum() > 0 and all(p.grad is None for p in t.parameters())


def test_wloop_mixed_precision_runs():
    m = _wloop().train()
    args = parser().parse_args(["--mode", "wloop", "--out", "u", "--synthetic", "4"])
    t = create_vit(TI, 45, dynamic=False).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, outs = compute_loss(m, t, _x(), torch.tensor([1, 2]), args)
    loss.backward()
    print(f"  bf16 autocast: loss {loss.item():.4f} dtype {loss.dtype}, finite {bool(torch.isfinite(loss))}")
    assert torch.isfinite(loss) and torch.isfinite(m.vit.blocks[0].attn.qkv.weight.grad).all()


# ---------------------------------------------------------------- MACs
def test_macs_hand_formulas():
    def hand_single(d, r):
        p = (r // 16) ** 2
        n = p + 1
        return 12 * (12 * n * d * d + 2 * n * n * d) + p * 768 * d + d * 45
    macs_tiny_224 = hand_single(192, 224)
    w = M.wloop(384, 224)
    assert w["pass1"] == macs_tiny_224 == M.single(192, 224)
    assert w["pass2_only"] == hand_single(384, 224) == M.single(384, 224)
    assert w["pass2_cum"] == macs_tiny_224 + hand_single(384, 224) and w["narrow_dim"] == 192
    for d in (192, 384):
        assert M.depth_alone(d, 224, 12) == M.single(d, 224) == hand_single(d, 224)
        assert M.depth_schedule(d, 224, (12,)) == [M.single(d, 224)]
        for n in (6, 8, 10):
            assert M.depth_alone(d, 224, n) == n * (12 * 197 * d * d + 2 * 197 * 197 * d) + 196 * 768 * d + d * 45
        for r in (176, 192):
            assert M.single(d, r) == hand_single(d, r)
    # the narrow pass runs 197 tokens at width 192 (shape check of what is counted)
    m = _wloop()
    shapes = []
    hook = m.vit.blocks[0].mlp.fc1.register_forward_hook(lambda mod, i, o: shapes.append(tuple(o.shape)))
    with torch.no_grad():
        m(_x(1))
    hook.remove()
    rel = {k: round(v / M.REF, 5) for k, v in w.items() if k != "narrow_dim"}
    print(f"  wloop rel MACs {rel}; ViT-Ti/224 {macs_tiny_224 / M.REF:.5f}; S/192 {M.single(384, 192) / M.REF:.5f}, "
          f"S/176 {M.single(384, 176) / M.REF:.5f}, Ti/192 {M.single(192, 192) / M.REF:.5f}, "
          f"Ti/176 {M.single(192, 176) / M.REF:.5f}; full fc1 output {shapes}")
    assert shapes == [(1, 197, 1536)]  # pass 2 goes through the module, pass 1 uses F.linear on the slice
    for s in SCHEDULES:
        cc = M.depth_schedule(192, 224, s)
        assert all(b > a for a, b in zip(cc, cc[1:]))


# ---------------------------------------------------------------- dry runs
def _dry(name, extra, eval_targets=("0", "95.5", "96.0", "96.5")):
    out = OUT / name
    common = ["--out", str(out), "--synthetic", "8", "--batch", "4", "--eval-batch", "4", "--epochs", "1",
              "--max-steps", "2", "--device", "cpu", "--no-amp", "--teacher-arch", TI]
    r = train_main(extra + common)
    assert r["steps"] == 2 and (out / "best.pt").exists()
    s = eval_main(["--ckpt", str(out / "best.pt"), "--out", str(out / "eval"), "--tag", name, "--synthetic", "6",
                   "--device", "cpu", "--no-amp", "--batch", "4", "--targets", *eval_targets])
    return r, s, out / "eval"


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_dry_runs():
    for name, arch, res in (("single_tiny_r192", TI, 192), ("single_small_r176", S, 176)):
        _, s, _ = _dry(name, ["--mode", "single", "--arch", arch, "--res", str(res)])
        pp = s["per_pass"]["pass1"]["test"]
        assert abs(pp["rel_macs"] - M.single(M.DIM[arch], res) / M.REF) < 1e-12 and pp["n"] == 6
        print(f"  {name}: rel MACs {pp['rel_macs']:.5f}, chosen rows {len(s['chosen'])}")
    for arch in (TI, S):
        name = f"depth_{'ti' if arch == TI else 's'}"
        _, s, ev = _dry(name, ["--mode", "depth", "--arch", arch])
        assert sorted(s["per_pass"]) == sorted(f"exit{n}" for n in EVAL_EXITS)
        curve = _read(ev / f"{name}_curve.csv")
        assert len(curve) == len(SCHEDULES) * len(CURVE_GRID)
        assert all(sum(map(int, r["test_exit_counts"].split("/"))) == 6 for r in curve)
        assert len(s["chosen"]) == len(SCHEDULES) * 4 and s["chosen"][0]["threshold"] is not None
        for n in EVAL_EXITS:
            assert (ev / "logits" / f"{name}_exit{n}_test.npy").exists()
        print(f"  {name}: per-exit test rel MACs "
              f"{[round(s['per_pass'][f'exit{n}']['test']['rel_macs'], 5) for n in EVAL_EXITS]}, "
              f"curve rows {len(curve)}, chosen rows {len(s['chosen'])}")
    path, _ = _tiny_ckpt()
    for ni in ("slice", "tiny"):
        name = f"wloop_{ni}"
        extra = ["--mode", "wloop", "--narrow-init", ni] + (["--tiny-init", str(path)] if ni == "tiny" else [])
        r, s, ev = _dry(name, extra)
        iv = r["initial_val"]["val"]
        curve = _read(ev / f"{name}_curve.csv")
        assert len(curve) == len(CURVE_GRID) and all(int(c["test_exit_counts"].split("/")[0]) +
                                                     int(c["test_exit_counts"].split("/")[1]) == 6 for c in curve)
        w = M.wloop(384, 224)
        assert abs(s["per_pass"]["pass1"]["test"]["rel_macs"] - w["pass1"] / M.REF) < 1e-12
        assert abs(s["per_pass"]["pass2"]["test"]["rel_macs"] - w["pass2_cum"] / M.REF) < 1e-12
        assert (ev / f"{name}_sweep.csv").exists() and len(s["chosen"]) == 4
        print(f"  {name}: initial val top1 pass1/pass2 {iv['top1']} (random weights, synthetic), "
              f"curve rows {len(curve)}, chosen rows {len(s['chosen'])}")
    # non-shared cascade curve from two dry-run single runs
    CASC.main(["--a", str(OUT / "single_tiny_r192" / "eval"), "single_tiny_r192", "--b", str(OUT / "single_small_r176" / "eval"),
             "single_small_r176", "--out", str(OUT / "cascade"), "--tag", "cascade_tiny_r192_small_r176", "--targets", "0", "96.5"])
    curve = _read(OUT / "cascade" / "cascade_tiny_r192_small_r176_curve.csv")
    assert len(curve) == len(CURVE_GRID)
    exp_both = round((M.single(192, 192) + M.single(384, 176)) / M.REF, 5)
    assert float(curve[-1]["test_mean_rel_macs"]) == exp_both
    print(f"  cascade curve rows {len(curve)}, threshold 1.01 rel MACs {curve[-1]['test_mean_rel_macs']}")


if __name__ == "__main__":
    torch.set_num_threads(4)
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
