"""CPU tests of the resolution loop (--mode mrloop): model, training loss, exit accounting, MAC counts and
a dry run. Random weights, no downloads.

Run: python -B tests/test_resolution_loop.py
Outputs go to tests/_resolution_loop/ and are overwritten per run.
"""
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import evaluate as ER  # noqa: E402
import macs as M  # noqa: E402
import train as TR  # noqa: E402
from evaluate import CURVE_GRID, GRID, curve_rows, mr_chosen, mr_select  # noqa: E402
from model_resolution_loop import MRLoop, chains  # noqa: E402
from model_two_pass import create_vit  # noqa: E402
from train import build_student, compute_loss, draw_res, kd_ce, parser, resize, self_kd  # noqa: E402

TI = "vit_tiny_patch16_224"
TOL = 1e-5
OUT = ROOT / "tests" / "_resolution_loop"


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


def _mr(seed=0):
    torch.manual_seed(seed)
    return MRLoop(TI, 45).eval()


def _args(extra=()):
    return parser().parse_args(["--mode", "mrloop", "--arch", TI, "--out", "u", "--synthetic", "4", *extra])


def _teacher():
    t = create_vit(TI, 45, dynamic=False).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def _logit(cls, p, k=45):
    """Logit row whose softmax has max p at class cls (p > 1/k)."""
    v = np.zeros(k, dtype=np.float32)
    v[cls] = math.log((k - 1) * p / (1 - p))
    return v


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- model
@torch.no_grad()
def test_224_pass_equals_plain_timm():
    m = _mr()
    plain = create_vit(TI, 45, dynamic=False)
    plain.load_state_dict(m.vit.state_dict(), strict=True)
    plain.eval()
    x = _x(seed=1)
    ref = plain(x)
    l224, _ = m(x, resize(x, 160))
    err = max((m.single(x) - ref).abs().max().item(), (l224 - ref).abs().max().item())
    print(f"  max |mrloop 224 pass - plain timm ViT-Ti| = {err:.2e}")
    assert err < TOL


@torch.no_grad()
def test_low_res_pass_equals_single_mode():
    m = _mr()
    x = _x(seed=2)
    for r in (160, 176, 192):
        a = parser().parse_args(["--mode", "single", "--arch", TI, "--res", str(r), "--out", "u", "--synthetic", "4"])
        s = build_student(a).eval()  # the single-mode student
        s.load_state_dict({f"vit.{k}": v for k, v in m.vit.state_dict().items()}, strict=True)
        xr = resize(x, r)
        ref = s.single(xr)
        _, lr = m(x, xr)
        err = max((m.single(xr) - ref).abs().max().item(), (lr - ref).abs().max().item())
        diff224 = (m.single(x) - ref).abs().max().item()
        print(f"  r={r}: max |mrloop pass - single-mode forward| = {err:.2e} (vs 224 pass {diff224:.2e})")
        assert err < TOL and diff224 > 1e-4


# ---------------------------------------------------------------- training
def test_low_res_input_from_same_crop():
    args = _args(["--mr-res", "160", "176", "192"])
    m = _mr().train()
    t = _teacher()
    seen, tin = [], []
    orig_s, orig_t = m.single, t.forward
    m.single = lambda z: (seen.append(z.detach().clone()), orig_s(z))[1]
    t.forward = lambda z: (tin.append(z.detach().clone()), orig_t(z))[1]
    x, y = _x(seed=3), torch.tensor([3, 9])
    r = draw_res(args, torch.Generator().manual_seed(11))
    loss, outs = compute_loss(m, t, x, y, args, torch.Generator().manual_seed(11))
    ref = F.interpolate(x, size=(r, r), mode="bicubic", align_corners=False, antialias=True)
    print(f"  drawn r {r}; student inputs {[tuple(s.shape) for s in seen]}; teacher inputs {[tuple(s.shape) for s in tin]}")
    assert len(seen) == 2 and torch.equal(seen[0], x) and torch.equal(seen[1], ref)
    assert len(tin) == 1 and torch.equal(tin[0], x)
    with torch.no_grad():
        tl = t(x)
        manual = kd_ce(orig_s(x), tl, y, args) + kd_ce(orig_s(ref), tl, y, args)
    assert abs(loss.item() - manual.item()) < 1e-4 and outs[0].shape == outs[1].shape == (2, 45)


def test_resolution_draw_reproducible():
    args = _args(["--mr-res", "192", "160", "176"])
    seq = lambda s: [draw_res(args, g) for g in [torch.Generator().manual_seed(s)] for _ in range(60)]  # noqa: E731
    a, b, c = seq(5), seq(5), seq(6)
    g = torch.Generator().manual_seed(5)
    hand = [[160, 176, 192][int(torch.randint(3, (1,), generator=g))] for _ in range(60)]
    print(f"  seed 5 first draws {a[:10]}; seed 6 {c[:10]}; counts {[a.count(r) for r in (160, 176, 192)]}")
    assert a == b == hand and a != c and set(a) == {160, 176, 192}
    # main() uses a CPU generator seeded by --seed for mrloop: record the draws of two 3-step runs
    draws, orig = [], TR.draw_res
    TR.draw_res = lambda a_, g_: (lambda r: (draws.append(r), r)[1])(orig(a_, g_))
    try:
        for k in range(2):
            TR.main(["--mode", "mrloop", "--arch", TI, "--mr-res", "160", "176", "192", "--out", str(OUT / f"draw{k}"),
                     "--synthetic", "8", "--batch", "2", "--eval-batch", "4", "--epochs", "1", "--max-steps", "3",
                     "--device", "cpu", "--no-amp", "--teacher-arch", TI, "--seed", "5"])
    finally:
        TR.draw_res = orig
    print(f"  main() draws run A {draws[:3]}, run B {draws[3:]}, expected {hand[:3]}")
    assert draws[:3] == draws[3:] == hand[:3]


def test_self_kd_target_detached():
    args = _args()
    low = torch.randn(4, 45, requires_grad=True)
    full = torch.randn(4, 45, requires_grad=True)
    self_kd(low, full, args).backward()
    assert full.grad is None and low.grad.abs().sum() > 0
    # through compute_loss: the 224-logit gradient is identical with and without the self-KD term
    t = _teacher()
    x, y = _x(seed=4), torch.tensor([1, 2])
    res = {}
    for flag in (False, True):
        m = _mr().train()
        kept = []
        orig = m.single

        def rec(z, orig=orig, kept=kept):
            o = orig(z)
            o.retain_grad()
            kept.append(o)
            return o
        m.single = rec
        a = _args(["--mr-self-kd"] if flag else [])
        loss, _ = compute_loss(m, t, x, y, a, torch.Generator().manual_seed(0))
        loss.backward()
        res[flag] = (loss.item(), kept[0].grad.clone(), kept[1].grad.clone(), kept[0].detach(), kept[1].detach())
    g224 = (res[True][1] - res[False][1]).abs().max().item()
    glow = (res[True][2] - res[False][2]).abs().max().item()
    term = self_kd(res[True][4], res[True][3], _args()).item()
    dl = res[True][0] - res[False][0]
    print(f"  max |d grad 224 logits| = {g224:.2e}; max |d grad low logits| = {glow:.2e}; "
          f"loss diff {dl:.6f} vs self-KD term {term:.6f}")
    assert g224 < 1e-9 and glow > 1e-6 and abs(dl - term) < 1e-4


# ---------------------------------------------------------------- accounting
def test_cumulative_cost_by_hand():
    d, ref = 192, M.REF
    c = {r: M.single(d, r) for r in (160, 176, 192, 224)}
    # two-step 176 -> 224
    cc2 = M.mrloop_chain(d, (176, 224))
    assert cc2 == [c[176], c[176] + c[224]]
    conf1 = [0.9, 0.3, 0.6, 0.2]
    p1, p2, y = [1, 2, 3, 4], [1, 7, 8, 4], [1, 7, 0, 5]
    lg = {"val": {"r176": np.stack([_logit(k, p) for k, p in zip(p1, conf1)]),
                  "r224": np.stack([_logit(k, 0.5) for k in p2])}}
    lab = {"val": np.array(y)}
    row = curve_rows(lg, lab, ["r176", "r224"], cc2, ["val"], grid=[0.5])[0]
    # th 0.5: s0 exits (pred 1, correct), s1 -> 224 (7, correct), s2 exits (3, wrong), s3 -> 224 (4, wrong)
    hand = (2 * c[176] + 2 * (c[176] + c[224])) / 4
    print(f"  2-step th 0.5: {row['val_exit_counts']}, top1 {row['val_top1']}, rel MACs {row['val_mean_rel_macs']} "
          f"(hand {hand / ref:.5f})")
    assert row["val_exit_counts"] == "2/2" and row["val_correct"] == 2 and row["val_mean_rel_macs"] == round(hand / ref, 5)
    # three-step 160 -> 192 -> 224
    cc3 = M.mrloop_chain(d, (160, 192, 224))
    assert cc3 == [c[160], c[160] + c[192], c[160] + c[192] + c[224]]
    conf = [[0.9, 0.2, 0.3, 0.6, 0.1], [0.3, 0.7, 0.2, 0.3, 0.4], [0.5, 0.5, 0.5, 0.5, 0.5]]
    preds = [[0, 1, 2, 3, 4], [10, 11, 12, 13, 14], [20, 21, 22, 23, 24]]
    lab = {"val": np.array([0, 11, 22, 13, 4])}
    lg = {"val": {f"r{r}": np.stack([_logit(k, p) for k, p in zip(preds[j], conf[j])])
                  for j, r in enumerate((160, 192, 224))}}
    keys = ["r160", "r192", "r224"]
    row = curve_rows(lg, lab, keys, cc3, ["val"], grid=[0.5])[0]
    # th 0.5: s0 leaves at 160 (0 ok), s1 at 192 (11 ok), s2 at 224 (22 ok), s3 at 160 (3, wrong), s4 at 224 (24, wrong)
    hand = (2 * cc3[0] + cc3[1] + 2 * cc3[2]) / 5
    print(f"  3-step th 0.5: {row['val_exit_counts']}, correct {row['val_correct']}, rel MACs "
          f"{row['val_mean_rel_macs']} (hand {hand / ref:.5f})")
    assert row["val_exit_counts"] == "2/1/2" and row["val_correct"] == 3
    assert row["val_mean_rel_macs"] == round(hand / ref, 5)
    # Every sample is counted once at every curve threshold. The endpoints equal pass 1 only and the full chain.
    rows = curve_rows(lg, lab, keys, cc3, ["val"])
    assert len(rows) == len(CURVE_GRID)
    assert all(sum(map(int, r["val_exit_counts"].split("/"))) == 5 for r in rows)
    assert rows[0]["val_mean_rel_macs"] == round(cc3[0] / ref, 5) and rows[-1]["val_mean_rel_macs"] == round(cc3[2] / ref, 5)
    print("  two-step and three-step cumulative costs match hand values; curve counts sum to n")


class _Guard(dict):
    active = False

    def __getitem__(self, k):
        if _Guard.active:
            raise AssertionError("TEST logits read during threshold selection")
        return dict.__getitem__(self, k)


def test_val_match_val_only():
    cc = [0.25 * M.REF, 1.0 * M.REF]
    conf1 = [0.905, 0.805, 0.505, 0.305]
    p1, p2, y = [1, 2, 3, 4], [1, 5, 3, 7], [1, 5, 3, 6]
    val = {"r160": np.stack([_logit(k, p) for k, p in zip(p1, conf1)]), "r224": np.stack([_logit(k, 0.5) for k in p2])}
    # By hand (cumulative costs 0.25 and 1.0): th <= 0.805 gives 50 % (s0, s2 right). 0.81..0.905: s0 exits,
    # s1..s3 take pass 2 -> 75 %, cost (0.25 + 3 * 1.0) / 4 = 0.8125. th > 0.905: 75 %, cost 1.0.
    # Cheapest GRID threshold for X = 75 is 0.81.
    b = mr_select(val, np.array(y), ["r160", "r224"], cc, 75.0)
    print(f"  X=75: threshold {b['threshold']}, val {b['val_top1']}, rel MACs {b['val_mean_rel_macs']}")
    assert b["threshold"] == 0.81 and b["val_top1"] == 75.0 and b["val_mean_rel_macs"] == 0.8125
    b = mr_select(val, np.array(y), ["r160", "r224"], cc, 50.0)
    assert b["threshold"] == 0.0 and b["val_mean_rel_macs"] == 0.25
    assert mr_select(val, np.array(y), ["r160", "r224"], cc, 80.0) is None
    # TEST logits are never read during selection. Changing them does not change the chosen threshold.
    rng = np.random.default_rng(0)
    ys = {"val": np.array(y), "test": np.array([1, 2, 3, 4])}
    chosen = []
    orig = ER.mr_select

    def guarded(*a, **k):
        _Guard.active = True
        try:
            return orig(*a, **k)
        finally:
            _Guard.active = False
    ER.mr_select = guarded
    try:
        for test in (dict(val), {k: rng.normal(0, 3, v.shape).astype(np.float32) for k, v in val.items()}):
            lg = {"val": val, "test": _Guard(test)}
            chosen.append(ER.mr_chosen(lg, ys, ["r160", "r224"], cc, 75.0, ["val", "test"]))
    finally:
        ER.mr_select = orig
    print(f"  chosen thresholds with two different TEST sets: {[c['threshold'] for c in chosen]}, "
          f"test top1 {[c['test_top1'] for c in chosen]}")
    assert chosen[0]["threshold"] == chosen[1]["threshold"] == 0.81
    assert all(c["val_top1"] == 75.0 and c["test_n"] == 4 for c in chosen)
    import inspect
    assert "test" not in inspect.signature(mr_select).parameters


# ---------------------------------------------------------------- MACs
def test_macs_hand_formula():
    def hand_body(d, r):
        p = (r // 16) ** 2
        n = p + 1
        return 12 * (12 * n * d * d + 2 * n * n * d) + p * 768 * d
    d, h = 192, 192 * 45
    for ch in ((160, 224), (176, 224), (192, 224), (160, 192, 224), (224,)):
        exp, body = [], 0
        for j, r in enumerate(ch):
            body += hand_body(d, r)
            exp.append(body + (j + 1) * h)
        assert M.mrloop_chain(d, ch) == exp, ch
    assert M.mrloop_chain(d, (224,)) == [M.single(192, 224)]
    assert M.single(192, 224) == hand_body(192, 224) + h
    assert chains([192, 160]) == [(160, 224), (192, 224), (160, 192, 224)] and chains([176]) == [(176, 224)]
    m, shapes = _mr(), []
    hook = m.vit.blocks[0].mlp.fc1.register_forward_hook(lambda mod, i, o: shapes.append(tuple(o.shape)))
    with torch.no_grad():
        for r in (160, 176, 192, 224):
            m.single(_x(1, r))
    hook.remove()
    rel = {"/".join(map(str, ch)): [round(v / M.REF, 5) for v in M.mrloop_chain(d, ch)]
           for ch in ((160, 224), (176, 224), (192, 224), (160, 192, 224))}
    print(f"  ViT-Ti rel MACs, single 160/176/192/224: "
          f"{[round(M.single(d, r) / M.REF, 5) for r in (160, 176, 192, 224)]}; chains {rel}; fc1 outputs {shapes}")
    assert shapes == [(1, 101, 768), (1, 122, 768), (1, 145, 768), (1, 197, 768)]


# ---------------------------------------------------------------- dry run
def test_dry_run_two_steps():
    out = OUT / "mr"
    for f in ("log.txt",):
        if (out / f).exists():
            (out / f).unlink()
    r = TR.main(["--mode", "mrloop", "--arch", TI, "--mr-res", "160", "192", "--mr-self-kd", "--out", str(out),
                 "--synthetic", "8", "--batch", "4", "--eval-batch", "4", "--epochs", "1", "--max-steps", "2",
                 "--device", "cpu", "--no-amp", "--teacher-arch", TI])
    assert r["steps"] == 2 and (out / "best.pt").exists()
    hist = json.loads((out / "history.json").read_text(encoding="utf-8"))["history"][-1]
    assert hist["selection_metric"] == "val top1 of the 224 pass" and len(hist["val"]["top1"]) == 3
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert ck["args"]["mr_res"] == [160, 192] and ck["args"]["mr_self_kd"] is True
    ev = out / "eval"
    s = ER.main(["--ckpt", str(out / "best.pt"), "--out", str(ev), "--tag", "mr", "--synthetic", "6", "--device", "cpu",
                 "--no-amp", "--batch", "4", "--targets", "0", "95.5", "--val-match", "0"])
    for r_ in (160, 192, 224):
        for sp in ("val", "test"):
            assert (ev / "logits" / f"mr_r{r_}_{sp}.npy").exists()
        assert abs(s["per_pass"][f"r{r_}"]["test"]["rel_macs"] - M.single(192, r_) / M.REF) < 1e-12
    curve, sweep = _read(ev / "mr_curve.csv"), _read(ev / "mr_sweep.csv")
    loops = ["160/224", "192/224", "160/192/224"]
    assert len(curve) == 3 * len(CURVE_GRID) and len(sweep) == 3 * len(GRID)
    assert [c["loop"] for c in curve[::len(CURVE_GRID)]] == loops
    assert all(sum(map(int, c[f"{sp}_exit_counts"].split("/"))) == 6 for c in curve for sp in ("val", "test"))
    assert len(s["chosen"]) == 3 * 3
    vm = [c for c in s["chosen"] if "val-match" in str(c.get("note", ""))]
    assert len(vm) == 3 and all(c["threshold"] == 0.0 for c in vm)
    for lp in loops:
        last = [c for c in curve if c["loop"] == lp][-1]
        assert float(last["test_mean_rel_macs"]) == round(M.mrloop_chain(192, map(int, lp.split("/")))[-1] / M.REF, 5)
    s2 = ER.main(["--ckpt", str(out / "best.pt"), "--out", str(ev), "--tag", "mr_b", "--synthetic", "6",
                  "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0", "--val-match", "101"])
    assert all(c["threshold"] is None for c in s2["chosen"] if "val-match" in str(c.get("note", "")))
    # --val-match is refused for other modes
    a = parser().parse_args(["--mode", "single", "--arch", TI, "--out", "u", "--synthetic", "4"])
    torch.save({"model": build_student(a).state_dict(), "args": vars(a), "epoch": 1}, OUT / "single.pt")
    try:
        ER.main(["--ckpt", str(OUT / "single.pt"), "--out", str(OUT / "single_ev"), "--tag", "x", "--synthetic", "2",
                 "--device", "cpu", "--no-amp", "--val-match", "50"])
        raise AssertionError("val-match accepted for single mode")
    except SystemExit:
        pass
    print(f"  dry run: val top1 per res {hist['val']['top1']} (random weights, synthetic); curve rows {len(curve)}, "
          f"sweep rows {len(sweep)}, chosen rows {len(s['chosen'])}")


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
