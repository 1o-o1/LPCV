"""CPU tests of the multi-resolution timm model (--mode timm-mr): loss, MAC counts, BN recalibration, dry
run, export and latency. Random weights, no downloads.

Run: python -B tests/test_multires.py
Outputs go to tests/_multires/ and are overwritten per run.
"""
import csv
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import bench_latency as BL  # noqa: E402
import evaluate as ER  # noqa: E402
import export_onnx as EX  # noqa: E402
import macs as M  # noqa: E402
import model_multires as multires  # noqa: E402
import train as TR  # noqa: E402
from model_resolution_loop import MRLoop  # noqa: E402
from model_merge_and_timm import TimmSingle  # noqa: E402
from model_multires import TimmMR, bn_layers, bn_recalibrate, chain_costs, res_macs  # noqa: E402
from train import parser  # noqa: E402

ARCH, TI = "fastvit_t8", "vit_tiny_patch16_224"
TOL = 1e-5
OUT = ROOT / "tests" / "_multires"
FASTVIT_EVAL = ROOT.parent / "results" / "single_models" / "fastvit_t8_r224_lr2e4_seed0" / "fastvit_t8_r224_lr2e4_seed0_eval.json"


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


def _args(mode="timm-mr", arch=ARCH, extra=()):
    return parser().parse_args(["--mode", mode, "--arch", arch, "--out", "u", "--synthetic", "2",
                                "--mr-res", "160", "192", *extra])


def _mr(seed=0):
    torch.manual_seed(seed)
    return TimmMR(ARCH, 45, mr_res=(160, 192))


class RecTeacher(nn.Module):
    """Fake teacher: records its inputs and returns fixed logits."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        return torch.randn(x.shape[0], 45, generator=torch.Generator().manual_seed(5))


def _record_single(model):
    rec = []
    orig = model.single

    def single(x):
        rec.append(x.detach().clone())
        return orig(x)
    model.single = single
    return rec


# ------------------------------------------------------------------ model and loss
@torch.no_grad()
def test_224_pass_equals_timm_single():
    mr = _mr(0).eval()
    ts = TimmSingle(ARCH, 45).eval()
    assert set(mr.state_dict()) == set(ts.state_dict())  # same keys: a timm-single checkpoint loads as timm-mr
    ts.load_state_dict(mr.state_dict(), strict=True)
    x = _x(2, 224, 3)
    d = max((mr.single(x) - ts(x)).abs().max().item(), (mr(x) - ts.single(x)).abs().max().item())
    print(f"  max |timm-mr 224 pass - TimmSingle forward| = {d:.2e}")
    assert d < TOL
    m = TR.build_student(_args())
    assert isinstance(m, TimmMR) and isinstance(m, TimmSingle) and m.mr_res == [160, 192]


def test_low_res_input_rule_and_teacher_sees_224_only():
    a = _args()
    am = parser().parse_args(["--mode", "mrloop", "--arch", TI, "--out", "u", "--synthetic", "2",
                              "--mr-res", "160", "192"])
    s = _mr(1).train()
    torch.manual_seed(1)
    v = MRLoop(TI, 45).train()
    rec_s, rec_v = _record_single(s), _record_single(v)
    g_s, g_v = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    drawn = []
    for step in range(6):
        x, y = _x(2, 224, 10 + step), torch.tensor([0, 1])
        t_s, t_v = RecTeacher(), RecTeacher()
        rec_s.clear(); rec_v.clear()
        TR.compute_loss(s, t_s, x, y, a, g_s)
        TR.compute_loss(v, t_v, x, y, am, g_v)
        # teacher: exactly one call, on the 224 crop itself
        assert len(t_s.seen) == 1 and torch.equal(t_s.seen[0], x) and t_s.seen[0].shape[-1] == 224
        # student: pass 1 = the 224 crop, pass 2 = that crop resized (bicubic, antialias), as in MRLoop
        assert len(rec_s) == 2 and torch.equal(rec_s[0], x)
        r = rec_s[1].shape[-1]
        drawn.append(r)
        assert r in (160, 192)
        ref = F.interpolate(x, size=(r, r), mode="bicubic", align_corners=False, antialias=True)
        assert torch.equal(rec_s[1], ref)
        assert len(rec_v) == 2 and rec_v[1].shape[-1] == r and torch.equal(rec_v[1], rec_s[1])
    print(f"  low resolutions drawn (timm-mr and mrloop, same seed): {drawn}")
    assert set(drawn) == {160, 192}


def test_self_kd_target_detached():
    # unit: no gradient reaches the 224 logits through self_kd
    a = _args(extra=["--mr-self-kd", "--mr-self-kd-weight", "0.7"])
    lf = torch.randn(4, 45, requires_grad=True)
    lr = torch.randn(4, 45, requires_grad=True)
    TR.self_kd(lr, lf, a).backward()
    assert lf.grad is None and lr.grad is not None and lr.grad.abs().sum() > 0
    # full loss: gradients equal those of the loss written with an explicit detach, and differ from
    # the loss without detach (so the check can fail)
    x, y = _x(4, 224, 21), torch.tensor([0, 1, 2, 3])
    t = RecTeacher()
    T, w = a.kd_temp, a.mr_self_kd_weight

    def grads(fn):
        s = _mr(2).train()
        loss = fn(s)
        loss.backward()
        return torch.cat([p.grad.flatten() for p in s.parameters() if p.grad is not None]), loss.item()

    def pipeline(s):
        return TR.compute_loss(s, t, x, y, a, torch.Generator().manual_seed(4))[0]
    r = TR.draw_res(a, torch.Generator().manual_seed(4))

    def manual(detach):
        def f(s):
            tl = t(x)
            l224, low = s.single(x), s.single(TR.resize(x, r))
            tgt = l224.detach() if detach else l224
            sk = F.kl_div(F.log_softmax(low / T, 1), F.softmax(tgt / T, 1), reduction="batchmean") * T * T
            return TR.kd_ce(l224, tl, y, a) + TR.kd_ce(low, tl, y, a) + w * sk
        return f
    g_p, l_p = grads(pipeline)
    g_d, l_d = grads(manual(True))
    g_n, l_n = grads(manual(False))
    dd, dn = (g_p - g_d).abs().max().item(), (g_p - g_n).abs().max().item()
    print(f"  r={r}: loss {l_p:.5f} (manual {l_d:.5f}); max |grad - grad(detached)| {dd:.1e}, "
          f"max |grad - grad(not detached)| {dn:.1e}")
    assert abs(l_p - l_d) < 1e-4 and dd < 1e-5 and dn > 1e-4


# ------------------------------------------------------------------ MACs and chains
def test_macs_per_resolution():
    m = _mr(0)
    pm = res_macs(m, [160, 192, 224])
    existing = M.flop_macs(TimmSingle(ARCH, 45).deploy_copy(), 224)  # the timm-single counting path
    msg = f"  fastvit_t8 reparameterised MACs: {pm} rel {[round(v / M.REF, 5) for v in pm.values()]}; " \
          f"timm-single path at 224 {existing:,}"
    if FASTVIT_EVAL.exists():
        ex = json.loads(FASTVIT_EVAL.read_text(encoding="utf-8"))["macs"]["single"]
        msg += f"; single_models fastvit_t8_r224_lr2e4_seed0 eval.json {ex:,}"
        assert pm[224] == ex
    print(msg)
    print(f"  ratios to 224: 192 {pm[192] / pm[224]:.4f} (pixels {192 ** 2 / 224 ** 2:.4f}), "
          f"160 {pm[160] / pm[224]:.4f} (pixels {160 ** 2 / 224 ** 2:.4f})")
    assert pm[224] == existing and pm[160] < pm[192] < pm[224]
    a = _args()
    from model_merge_and_timm import deploy
    for r in (160, 192, 224):
        dep = deploy(m, a, r)
        assert dep["macs"] == pm[r] and dep["inputs"] == [(1, 3, r, r)]
        with torch.no_grad():
            x = _x(2, r, 7)
            assert (dep["module"](x) - m.eval().single(x)).abs().max().item() < 1e-3


def test_chain_cost_cumulative_each_sample_once():
    pm = {160: 100, 192: 150, 224: 210}
    assert chain_costs(pm, (160, 224)) == [100, 310]
    assert chain_costs(pm, (160, 192, 224)) == [100, 250, 460]
    # exit accounting on synthetic logits: every sample once, mean cost from the cumulative table
    n = 50
    g = np.random.default_rng(0)
    lg = {"val": {k: g.normal(size=(n, 45)).astype(np.float16) * s for k, s in (("r160", 3), ("r192", 3), ("r224", 3))}}
    lb = {"val": g.integers(0, 45, n)}
    cc = chain_costs(pm, (160, 192, 224))
    for th in (0.0, 0.2, 0.5, 1.01):
        row = ER.curve_rows(lg, lb, ["r160", "r192", "r224"], cc, ["val"], grid=[th])[0]
        counts = [int(c) for c in row["val_exit_counts"].split("/")]
        assert sum(counts) == n
        mean = sum(c * k for c, k in zip(counts, cc)) / n
        assert abs(row["val_mean_rel_macs"] - round(mean / M.REF, 5)) < 1e-12
    # duplicated sample in a loader is rejected
    m = _mr(0).eval()

    class Dup(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return [torch.zeros(3, 160, 160), torch.zeros(3, 224, 224)], 0, 0
    dl = torch.utils.data.DataLoader(Dup(), batch_size=2)
    try:
        multires.multi_model_logits({160: m, 224: m}, [160, 224], dl, torch.device("cpu"), False)
        raise RuntimeError("duplicate accepted")
    except AssertionError:
        pass


# ------------------------------------------------------------------ BN recalibration
class _Batches:
    """Iterable of ([x], y, idx) batches that counts how often it is iterated."""

    def __init__(self, sizes, r, seed):
        g = torch.Generator().manual_seed(seed)
        self.batches, k = [], 0
        for b in sizes:
            self.batches.append(([torch.randn(b, 3, r, r, generator=g) * 1.7 + 0.3], torch.zeros(b, dtype=torch.long),
                                 torch.arange(k, k + b)))
            k += b
        self.iters = 0

    def __iter__(self):
        self.iters += 1
        return iter(self.batches)


def test_bn_recal_given_loader_bn_buffers_only():
    m = _mr(3).eval()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    loader = _Batches([3, 2, 4], 160, 0)
    rc, info = bn_recalibrate(m, loader, None, 160)
    assert loader.iters == 1 and info["images"] == 9 and info["batches"] == 3 and info["indices"] == list(range(9))
    # the input model is untouched
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    bn_names = {n for n, mod in rc.named_modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)}
    bn_buf = {f"{n}.{b}" for n in bn_names for b in ("running_mean", "running_var", "num_batches_tracked")}
    changed, other_changed = [], []
    for k, v in rc.state_dict().items():
        same = torch.equal(before[k], v)
        if not same:
            (changed if k in bn_buf else other_changed).append(k)
    for (n1, p1), (n2, p2) in zip(m.named_parameters(), rc.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    n_bn = len(bn_layers(rc))
    print(f"  BN layers {n_bn}; changed state entries {len(changed)} (all BN buffers), other changed {len(other_changed)}")
    assert not other_changed and len(changed) >= 2 * n_bn
    assert not rc.training and all(not b.training for b in bn_layers(rc))
    assert [b.momentum for b in bn_layers(rc)] == [b.momentum for b in bn_layers(m)]
    # the first BN in forward order: its input does not depend on any BN statistic, so its new running
    # statistics must equal the size-weighted mean of the batch means / unbiased batch variances
    order, ins = [], {}
    hooks = [b.register_forward_hook(lambda mod, inp, out: order.append(mod)) for b in bn_layers(m)]
    with torch.no_grad():
        m.single(loader.batches[0][0][0][:1])
    for h in hooks:
        h.remove()
    first = order[0]
    name = [n for n, mod in m.named_modules() if mod is first][0]
    h = first.register_forward_hook(lambda mod, inp, out: ins.setdefault("x", []).append(inp[0].detach()))
    with torch.no_grad():
        for (xs, _, _) in loader.batches:
            m.single(xs[0])
    h.remove()
    means = [t.mean((0, 2, 3)) for t in ins["x"]]
    vars_ = [t.transpose(0, 1).flatten(1).var(1, unbiased=True) for t in ins["x"]]
    w = torch.tensor([float(t.shape[0]) for t in ins["x"]])
    em = sum(wi * mi for wi, mi in zip(w, means)) / w.sum()
    ev = sum(wi * vi for wi, vi in zip(w, vars_)) / w.sum()
    allmean = torch.cat(ins["x"]).mean((0, 2, 3))
    rbn = dict(rc.named_modules())[name]
    dm, dv = (rbn.running_mean - em).abs().max().item(), ((rbn.running_var - ev).abs() / ev).max().item()
    print(f"  first BN ({name}): |running_mean - weighted batch mean| {dm:.1e} (overall pixel mean diff "
          f"{(rbn.running_mean - allmean).abs().max().item():.1e}), rel |running_var - weighted var| {dv:.1e}")
    assert dm < 1e-4 and dv < 1e-4 and (rbn.running_mean - allmean).abs().max().item() < 1e-4
    # The result depends only on the loader. Another loader gives other statistics.
    rc2, _ = bn_recalibrate(m, loader, None, 160)
    rc3, _ = bn_recalibrate(m, _Batches([3, 2, 4], 160, 1), None, 160)
    assert all(torch.equal(a_, b_) for a_, b_ in zip(rc.state_dict().values(), rc2.state_dict().values()))
    assert not torch.equal(dict(rc3.named_modules())[name].running_mean, rbn.running_mean)
    try:  # wrong resolution rejected
        bn_recalibrate(m, _Batches([2], 192, 0), None, 160)
        raise RuntimeError("wrong resolution accepted")
    except ValueError:
        pass


def _fake_data(root, n=4):
    from PIL import Image
    g = np.random.default_rng(0)
    (root / "lists").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (root / "img" / split).mkdir(parents=True, exist_ok=True)
        lines = []
        for i in range(n):
            rel = f"img/{split}/{i}.png"
            Image.fromarray(g.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(root / rel)
            lines.append(f"{rel}\t{i % 45}")
        (root / "lists" / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_eval_bn_recal_reads_training_split_only():
    root = OUT / "fake_data"
    _fake_data(root)
    a = parser().parse_args(["--mode", "timm-mr", "--arch", ARCH, "--out", "runs/mr_fake", "--synthetic", "4",
                             "--mr-res", "160", "192"])
    torch.manual_seed(5)
    ck = OUT / "mr_fake.pt"
    torch.save({"model": TR.build_student(a).state_dict(), "mode": "timm-mr", "args": vars(a), "epoch": 1}, ck)
    calls = []
    orig = TR.MultiRes

    class Spy(orig):
        def __init__(self, root_, split, res):
            calls.append((split, list(res)))
            super().__init__(root_, split, res)
    TR.MultiRes = Spy
    try:
        s = ER.main(["--ckpt", str(ck), "--out", str(OUT / "fake_eval"), "--tag", "mrf", "--data-root", str(root),
                     "--workers", "0", "--device", "cpu", "--no-amp", "--batch", "2", "--targets", "0",
                     "--bn-recal", "--bn-recal-n", "3"])
    finally:
        TR.MultiRes = orig
    print(f"  datasets built: {calls}")
    evals = [c for c in calls if c[1] == [160, 192, 224]]
    recal = [c for c in calls if c not in evals]
    assert sorted(c[0] for c in evals) == ["test", "val"]
    assert recal == [("train", [160]), ("train", [192]), ("train", [224])]
    src = s["bn_recal"]["bn_recal"]["source"]
    assert src["split"] == "train" and src["n"] == 3 and set(src["indices_in_train_list"]) <= set(range(4))
    assert s["bn_stats"] == "shared" and s["bn_recal"]["bn_stats"] == "recalibrated"
    assert "storage is no longer one set of weights" in s["bn_recal"]["storage"]
    ts =parser().parse_args(["--mode", "timm-single", "--arch", ARCH, "--out", "u", "--synthetic", "4"])
    torch.save({"model": TR.build_student(ts).state_dict(), "mode": "timm-single", "args": vars(ts), "epoch": 1},
               OUT / "fake_single.pt")
    try:
        ER.main(["--ckpt", str(OUT / "fake_single.pt"), "--out", str(OUT / "x"), "--tag", "x", "--bn-recal",
                 "--synthetic", "2", "--device", "cpu"])
        raise RuntimeError("--bn-recal accepted for timm-single")
    except SystemExit:
        pass


# ------------------------------------------------------------------ dry run, export, latency
def test_two_step_dry_run_and_eval():
    out = OUT / "mr_run"
    r = TR.main(["--mode", "timm-mr", "--arch", ARCH, "--mr-res", "160", "192", "--mr-self-kd",
                 "--mr-self-kd-weight", "0.5", "--out", str(out), "--synthetic", "8", "--batch", "4",
                 "--eval-batch", "4", "--epochs", "1", "--max-steps", "2", "--device", "cpu", "--no-amp",
                 "--teacher-arch", TI])
    assert r["steps"] == 2 and (out / "best.pt").exists()
    h = json.loads((out / "history.json").read_text(encoding="utf-8"))["history"][-1]
    assert len(h["val"]["top1"]) == 3 and h["selection_metric"] == "val top1 of the 224 pass"
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert ck["mode"] == "timm-mr" and ck["args"]["mr_res"] == [160, 192] and ck["args"]["mr_self_kd"]
    s = ER.main(["--ckpt", str(out / "best.pt"), "--out", str(out / "eval"), "--tag", "mr", "--synthetic", "6",
                 "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0", "50", "--val-match", "0",
                 "--bn-recal", "--bn-recal-n", "5"])
    pm = res_macs(TimmMR(ARCH, 45), [160, 192, 224])
    assert s["macs"]["pass_alone"] == {f"r{k}": v for k, v in pm.items()}
    assert s["macs"]["chains"] == {"160/224": chain_costs(pm, (160, 224)), "192/224": chain_costs(pm, (192, 224)),
                                   "160/192/224": chain_costs(pm, (160, 192, 224))}
    for tag in ("mr", "mr_bnrecal"):
        for suf in ("_curve.csv", "_sweep.csv", "_chosen.csv", "_eval.json"):
            assert (out / "eval" / f"{tag}{suf}").exists(), tag + suf
        for split in ("val", "test"):
            for rr in (160, 192, 224):
                assert (out / "eval" / "logits" / f"{tag}_r{rr}_{split}.npy").exists()
        with open(out / "eval" / f"{tag}_curve.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert {row["loop"] for row in rows} == {"160/224", "192/224", "160/192/224"}
        for row in rows:
            for split in ("val", "test"):
                assert sum(int(c) for c in row[f"{split}_exit_counts"].split("/")) == int(row[f"{split}_n"]) == 6
    chosen = s["chosen"]
    assert len(chosen) == 3 * 3 and any("val-match" in c.get("note", "") for c in chosen)
    assert len(s["bn_recal"]["chosen"]) == 9
    vm = [c for c in chosen if "val-match" in c.get("note", "")]
    assert all(c["threshold"] is not None for c in vm)
    print(f"  dry run ok: 2 steps; chains {list(s['macs']['chains'])}; rel MACs per pass "
          f"{ {k: round(v / M.REF, 5) for k, v in s['macs']['pass_alone'].items()} }")
    try:  # without --synthetic, --init or --timm-pretrained is required
        TR.main(["--mode", "timm-mr", "--arch", ARCH, "--out", str(OUT / "x"), "--teacher", "t.pt"])
        raise RuntimeError("accepted timm-mr without init")
    except SystemExit:
        pass
    try:
        TR.main(["--mode", "timm-mr", "--arch", ARCH, "--out", str(OUT / "x"), "--synthetic", "2", "--mr-res", "150"])
        raise RuntimeError("accepted --mr-res 150")
    except SystemExit:
        pass


def _save(mode, name):
    a = parser().parse_args(["--mode", mode, "--arch", ARCH, "--out", f"runs/{name}", "--synthetic", "4",
                             "--mr-res", "160", "192"])
    torch.manual_seed(1)
    path = OUT / f"{name}.pt"
    torch.save({"model": TR.build_student(a).state_dict(), "mode": mode, "args": vars(a), "epoch": 1}, path)
    return path


def test_export_and_latency_160_192():
    try:
        import onnxruntime  # noqa: F401
        have_ort = True
    except ImportError:
        have_ort = False
        print("  onnxruntime is not installed: the PyTorch comparison is skipped")
    od = OUT / "onnx"
    secrets = [s for s in {os.environ.get("USERNAME"), os.environ.get("USER"), os.environ.get("COMPUTERNAME"),
                           str(Path.home())} if s]
    pm = res_macs(TimmMR(ARCH, 45), [160, 192, 224])
    for mode, name in (("timm-mr", "fv_mr"), ("timm-single", "fv_ts")):
        ck = _save(mode, name)
        for r in (160, 192):
            info = EX.main(["--ckpt", str(ck), "--out-dir", str(od), "--res", str(r), "--n-check", "8"])
            assert info["file"] == f"{name}_{mode}_r{r}.onnx" and (od / info["file"]).exists()
            js = (od / info["file"].replace(".onnx", ".json")).read_text(encoding="utf-8")
            for s in secrets:
                assert s.lower() not in js.lower(), "user or host name written to the JSON"
            assert info["resolution"] == r and info["input_shapes"] == [[1, 3, r, r]] and info["batch"] == 1
            assert info["macs"] == pm[r] and info["preprocessing"]["mean"] == [0.5] * 3
            assert "whole image to" in info["preprocessing"]["resize"] and "in_graph_conversion" in info["preprocessing"]
            if mode == "timm-mr":
                assert info["timm_mr"]["trained_res"] == [160, 192, 224] and info["timm_mr"]["res_was_trained"]
            c = info["check"]
            print(f"  {info['file']}: rel MACs {info['rel_macs_vs_vit_b_224']:.5f}, max diff {c.get('max_abs_logit_diff')}, "
                  f"argmax {c.get('argmax_equal')}/{c.get('n_inputs')}")
            if have_ort:
                assert c["passed"] is True, c
            import onnx
            g = onnx.load(str(od / info["file"]))
            assert [d.dim_value for d in g.graph.input[0].type.tensor_type.shape.dim] == [1, 3, r, r]
    bj = OUT / "bench.jsonl"
    if bj.exists():
        bj.unlink()
    common = ["--device", "cpu", "--warmup", "1", "--iters", "5", "--out", str(bj)]
    runs = [["--mode", mode, "--arch", ARCH, "--res", str(r)] for mode in ("timm-mr", "timm-single") for r in (160, 192)]
    runs += [["--ckpt", str(OUT / "fv_mr.pt"), "--res", "192"]]
    for rr in runs:
        rec = BL.main(rr + common)
        assert rec["iters"] == 5 and rec["median_ms"] > 0 and rec["reparameterised"] is True
        assert rec["macs"] == pm[rec["res"]]
        print(f"  bench {rec['mode']} res {rec['res']} ({rec['weights']}): median {rec['median_ms']:.1f} ms "
              f"(CPU fp32, smoke only), rel MACs {rec['rel_macs_vs_vit_b_224']:.5f}")
    assert len(bj.read_text(encoding="utf-8").strip().splitlines()) == len(runs)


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
