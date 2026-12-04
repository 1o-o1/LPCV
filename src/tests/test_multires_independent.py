"""Second, independently written test set for --mode timm-mr and its use in train, evaluate, deploy,
export_onnx and bench_latency. It does not use the helpers of test_multires.py. References come from
forward hooks, a numpy version of the exit rule, fake splits told apart by grey level and the eval
JSON in results/single_models. CPU only, random weights, no downloads.

Run: python -B tests/test_multires_independent.py
Outputs go to tests/_multires_independent/ and are overwritten per run.
"""
import csv
import json
import os
import sys
import traceback
from argparse import Namespace
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import evaluate as ER  # noqa: E402
import export_onnx as EX  # noqa: E402
import macs as M  # noqa: E402
import model_multires as multires  # noqa: E402
import train as TR  # noqa: E402
from model_resolution_loop import MRLoop  # noqa: E402
from model_merge_and_timm import TimmSingle, deploy  # noqa: E402

ARCH, TI = "fastvit_t8", "vit_tiny_patch16_224"
OUT = ROOT / "tests" / "_multires_independent"
SINGLE_MODELS_EVAL = ROOT.parent / "results" / "single_models" / "fastvit_t8_r224_lr2e4_seed0" / "fastvit_t8_r224_lr2e4_seed0_eval.json"
COLOURS = {"train": 40, "val": 200, "test": 120}  # solid grey level per split of the fake dataset


def targs(mode="timm-mr", arch=ARCH, extra=()):
    return TR.parser().parse_args(["--mode", mode, "--arch", arch, "--out", "u", "--synthetic", "2",
                                   "--mr-res", "160", "192", *extra])


def perturbed_mr(seed):
    """TimmMR with random weights and non-trivial BN statistics/affine (so BN fusion is not an identity)."""
    torch.manual_seed(seed)
    m = multires.TimmMR(ARCH, 45, mr_res=(160, 192))
    g = torch.Generator().manual_seed(seed + 11)
    with torch.no_grad():
        for b in multires.bn_layers(m):
            b.running_mean.copy_(0.2 * torch.randn(b.running_mean.shape, generator=g))
            b.running_var.copy_(0.5 + torch.rand(b.running_var.shape, generator=g))
            if b.weight is not None:
                b.weight.mul_(1 + 0.3 * torch.randn(b.weight.shape, generator=g))
                b.bias.add_(0.1 * torch.randn(b.bias.shape, generator=g))
    return m.eval()


def fake_root():
    """Fake dataset whose splits are told apart by content: images of split s are grey level COLOURS[s] plus
    uniform noise in [-30, 30]. The noise keeps the BN variances away from 0."""
    from PIL import Image
    root = OUT / "fake_data"
    (root / "lists").mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(0)
    for split, n in (("train", 6), ("val", 4), ("test", 4)):
        (root / "img" / split).mkdir(parents=True, exist_ok=True)
        lines = []
        for i in range(n):
            rel = f"img/{split}/{i}.png"
            im = np.clip(COLOURS[split] + g.integers(-30, 31, (64, 64, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(im).save(root / rel)
            lines.append(f"{rel}\t{(7 * i) % 45}")
        (root / "lists" / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def save_ckpt(model, a, name):
    path = OUT / f"{name}.pt"
    torch.save({"model": model.state_dict(), "mode": a.mode, "args": vars(a), "epoch": 1}, path)
    return path


def np_softmax_conf(L):
    L = L.astype(np.float64)
    e = np.exp(L - L.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    return p.max(1), p.argmax(1)


# ------------------------------------------------------------------------------------------ other modes
def test_other_modes_keep_their_behaviour():
    """No source line mixes timm-mr code with recloop or blockloop code. The other modes keep their resolution
    lists, classes and messages."""
    for fn in ("train.py", "evaluate.py", "model_merge_and_timm.py", "export_onnx.py", "bench_latency.py"):
        lines = (ROOT / fn).read_text(encoding="utf-8").splitlines()
        multires_lines = [l for l in lines if any(k in l for k in ("timm-mr", "timm_mr", "model_multires", "bn_recal", "TimmMR"))]
        mixed = [l for l in multires_lines if any(k in l for k in ("recloop", "blockloop", "SHARED_LOOP_MODES", "shared_loops.", "model_shared_loops",
                                                     "deploy_shared_loops"))]
        # the only legitimate shared line is the --mode choices list
        mixed = [l for l in mixed if "choices" not in l and '"recloop", "blockloop", "timm-mr"]' not in l]
        assert not mixed, (fn, mixed)
    exp = {"mrloop": [160, 176, 192, 224], "rloop": [112, 224], "single": [224], "timm-single": [224],
           "merge": [224], "depth": [224], "wloop": [224], "moeloop": [224], "recloop": [224], "blockloop": [224]}
    for mode, res in exp.items():
        a = TR.parser().parse_args(["--mode", mode, "--out", "u", "--synthetic", "1"])
        assert TR.eval_res(a) == res, mode
    ts = TR.build_student(TR.parser().parse_args(["--mode", "timm-single", "--arch", ARCH, "--out", "u"]))
    assert type(ts) is TimmSingle
    mr = TR.build_student(TR.parser().parse_args(["--mode", "mrloop", "--arch", TI, "--out", "u"]))
    assert type(mr) is MRLoop
    try:
        TR.main(["--mode", "timm-single", "--arch", ARCH, "--out", str(OUT / "x"), "--teacher", "t.pt"])
        raise RuntimeError("timm-single accepted without init")
    except SystemExit as ex:
        assert str(ex).startswith("timm-single needs --teacher and --init or --timm-pretrained"), str(ex)
    # an mrloop checkpoint is evaluated by evaluate.main without model_multires and rejects --bn-recal
    a = TR.parser().parse_args(["--mode", "mrloop", "--arch", TI, "--out", "u", "--synthetic", "2",
                                "--mr-res", "160", "192"])
    torch.manual_seed(0)
    ck = save_ckpt(TR.build_student(a), a, "mrloop_ck")
    orig = multires.eval_timm_mr

    def boom(*_a, **_k):
        raise RuntimeError("model_multires called for mrloop")
    multires.eval_timm_mr = boom
    try:
        s = ER.main(["--ckpt", str(ck), "--out", str(OUT / "mrloop_eval"), "--tag", "m", "--synthetic", "3",
                     "--device", "cpu", "--no-amp", "--targets", "0"])
    finally:
        multires.eval_timm_mr = orig
    assert set(s["per_pass"]) == {"r160", "r192", "r224"} and s["macs_formula"] == M.FORMULA_RESOLUTION_LOOP
    try:
        ER.main(["--ckpt", str(ck), "--out", str(OUT / "x"), "--tag", "m", "--synthetic", "2", "--device", "cpu",
                 "--bn-recal"])
        raise RuntimeError("--bn-recal accepted for mrloop")
    except SystemExit:
        pass
    print("  timm-mr lines do not touch recloop/blockloop lines; resolution lists, classes, messages and mrloop eval unchanged")


# ------------------------------------------------------------------------------------------ shared weights
def test_low_and_224_pass_share_every_weight():
    s = multires.TimmMR(ARCH, 45, mr_res=(160, 192))
    ts = TimmSingle(ARCH, 45)
    assert [(n, p.shape) for n, p in s.named_parameters()] == [(n, p.shape) for n, p in ts.named_parameters()]
    assert list(s.state_dict()) == list(ts.state_dict()) and len(list(s.modules())) == len(list(ts.modules()))
    # both passes of compute_loss go through the very same timm module
    called = []
    h = s.net.register_forward_hook(lambda mod, i, o: called.append((id(mod), i[0].shape[-1])))
    a = targs()
    x, y = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(1)), torch.tensor([3, 4])
    s.train()
    TR.compute_loss(s, lambda t: torch.zeros(t.shape[0], 45), x, y, a, torch.Generator().manual_seed(0))
    h.remove()
    assert len(called) == 2 and called[0][0] == called[1][0] == id(s.net) and called[0][1] == 224
    assert called[1][1] in (160, 192)
    # gradient of the low-resolution loss alone and of the 224 loss alone reach the same parameter set
    sets = []
    for r in (called[1][1], 224):
        s.zero_grad(set_to_none=True)
        F.cross_entropy(s.single(TR.resize(x, r)), y).backward()
        sets.append({n for n, p in s.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0})
    allp = {n for n, _ in s.named_parameters()}
    print(f"  params {len(allp)}; with gradient from low pass {len(sets[0])}, from 224 pass {len(sets[1])}")
    assert sets[0] == sets[1] and len(sets[0]) >= len(allp) - 2


# ------------------------------------------------------------------------------------------ preprocessing
def test_student_and_teacher_preprocessing():
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    s = multires.TimmMR(ARCH, 45, mr_res=(160, 192)).train()
    assert np.allclose(s.renorm.mean, IMAGENET_DEFAULT_MEAN) and np.allclose(s.renorm.std, IMAGENET_DEFAULT_STD)
    pix = torch.rand(1, 3, 8, 8, generator=torch.Generator().manual_seed(2))
    x = (pix - 0.5) / 0.5  # recipe normalisation (teacher input)
    own = (pix - torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
    assert (s.renorm(x) - own).abs().max().item() < 1e-5
    seen_t, seen_s = [], []
    h = s.net.register_forward_hook(lambda mod, i, o: seen_s.append(i[0].detach().clone()))

    def teacher(t):
        seen_t.append(t.detach().clone())
        return torch.zeros(t.shape[0], 45)
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(3))
    TR.compute_loss(s, teacher, x, torch.tensor([0, 1]), targs(), torch.Generator().manual_seed(5))
    h.remove()
    r = seen_s[1].shape[-1]
    low = F.interpolate(x, size=(r, r), mode="bicubic", align_corners=False, antialias=True)
    assert len(seen_t) == 1 and torch.equal(seen_t[0], x)  # teacher: the raw 224 crop, recipe normalisation
    assert torch.allclose(seen_s[0], s.renorm(x), atol=1e-6) and torch.allclose(seen_s[1], s.renorm(low), atol=1e-6)
    # the deployed graph starts with the same conversion
    dep = deploy(s.eval(), targs(), 160)["module"]
    assert torch.allclose(dep[0](x), s.renorm(x), atol=1e-6)
    print(f"  teacher sees the crop as is; student sees renorm(crop) and renorm(crop resized to {r}); graph same")


# ------------------------------------------------------------------------------------------ deploy copy
@torch.no_grad()
def test_deploy_copy_is_reparameterised_same_checkpoint():
    a = targs()
    m1, m2 = perturbed_mr(1), perturbed_mr(2)
    path = save_ckpt(m1, a, "r4")
    m1b = multires.TimmMR(ARCH, 45, mr_res=(160, 192))
    m1b.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    m1b.eval()
    n_bn_train = len(multires.bn_layers(m1b))
    macs = {}
    for r in (160, 192, 224):
        d1, d2 = deploy(m1b, a, r), deploy(m2, a, r)
        x = torch.randn(2, 3, r, r, generator=torch.Generator().manual_seed(r))
        ref = m1.single(x)
        o1, o2 = d1["module"](x), d2["module"](x)
        rel = ((o1 - ref).abs().max() / ref.abs().max()).item()
        n_bn = len(multires.bn_layers(d1["module"]))
        assert rel < 1e-4 and (o2 - ref).abs().max().item() > 1e-3, (r, rel)
        assert n_bn < n_bn_train and d1["macs"] == d2["macs"] and d1["inputs"] == [(1, 3, r, r)]
        macs[r] = d1["macs"]
        print(f"  r={r}: rel |deploy - checkpoint forward| {rel:.1e}; BN layers {n_bn_train} -> {n_bn}; MACs {d1['macs']:,}")
    if SINGLE_MODELS_EVAL.exists():
        assert macs[224] == json.loads(SINGLE_MODELS_EVAL.read_text(encoding="utf-8"))["macs"]["single"]
    else:
        print("  single_models eval.json not found: 224 MAC comparison skipped")
    # Recalibrated statistics reach the fused weights. The fused weights then differ from the shared ones.
    g = torch.Generator().manual_seed(9)
    batches = [([torch.randn(4, 3, 160, 160, generator=g) * 1.3 + 0.2], torch.zeros(4), torch.arange(4))]
    rc, _ = multires.bn_recalibrate(m1b, batches, None, 160)
    drc, dsh = rc.deploy_copy(), m1b.deploy_copy()
    x = torch.randn(2, 3, 160, 160, generator=torch.Generator().manual_seed(4))
    ref = rc.single(x)
    assert ((drc(x) - ref).abs().max() / ref.abs().max()).item() < 1e-4
    w_rc, w_sh = list(drc.state_dict().values()), list(dsh.state_dict().values())
    assert any(not torch.equal(p, q) for p, q in zip(w_rc, w_sh) if p.is_floating_point())
    print("  recalibrated copy fuses to a graph equal to its own forward; fused weights differ from shared")


# ------------------------------------------------------------------------------------------ evaluation: BN recalibration, thresholds, cost
def _eval_fake(tag="mr"):
    root = fake_root()
    a = TR.parser().parse_args(["--mode", "timm-mr", "--arch", ARCH, "--out", "runs/check_fake", "--synthetic",
                                "0", "--mr-res", "160", "192"])
    ck = save_ckpt(perturbed_mr(5), a, "r5")
    out = OUT / "fake_eval"
    s = ER.main(["--ckpt", str(ck), "--out", str(out), "--tag", tag, "--data-root", str(root), "--workers", "0",
                 "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0", "--val-match", "0",
                 "--bn-recal", "--bn-recal-n", "4", "--bn-recal-seed", "3"])
    return s, a, ck, root, out


@torch.no_grad()
def test_bn_recal_uses_training_content_only():
    s, a, ck, root, out = _eval_fake()
    src = s["bn_recal"]["bn_recal"]["source"]
    assert src["split"] == "train" and src["n"] == 4
    # independent recalibration: the same 4 training images (by list index), whole image resized to r
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    items = TR.read_list(root / "lists" / "train.txt")
    idx = torch.randperm(len(items), generator=torch.Generator().manual_seed(3))[:4].tolist()
    assert idx == src["indices_in_train_list"]
    model = multires.TimmMR(ARCH, 45, mr_res=(160, 192))
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True)
    model.eval()
    worst = 0.0
    for r in (160, 192, 224):
        tf = transforms.Compose([transforms.Resize((r, r), interpolation=InterpolationMode.BICUBIC),
                                 transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
        imgs = []
        for i in idx:
            with Image.open(root / items[i][0]) as im:
                imgs.append(tf(im.convert("RGB")))
        xt = torch.stack(imgs)
        assert abs(xt.mean().item() - (COLOURS["train"] / 255 - 0.5) / 0.5) < 0.02
        rc, _ = multires.bn_recalibrate(model, [([xt], torch.zeros(4), torch.arange(4))], None, r)
        for split in ("val", "test"):
            xs = []
            for rel, _ in TR.read_list(root / "lists" / f"{split}.txt"):
                with Image.open(root / rel) as im:
                    xs.append(tf(im.convert("RGB")))
            mine = rc.single(torch.stack(xs)).numpy()
            saved = np.load(out / "logits" / f"mr_bnrecal_r{r}_{split}.npy").astype(np.float32)
            shared = np.load(out / "logits" / f"mr_r{r}_{split}.npy").astype(np.float32)
            d = float(np.abs(mine - saved).max() / max(1e-6, np.abs(mine).max()))
            worst = max(worst, d)
            assert d < 5e-3, (r, split, d)
            assert np.abs(saved - shared).max() > 1e-2  # recalibration changed something
    print(f"  recalibrated logits reproduced from TRAINING images only: worst rel diff {worst:.1e} (float16 files)")
    # control: recalibrating on the VAL images gives other logits, so the comparison above can fail
    xv = torch.stack([transforms.Compose([transforms.Resize((160, 160), interpolation=InterpolationMode.BICUBIC),
                                          transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])(
        Image.open(root / rel).convert("RGB")) for rel, _ in TR.read_list(root / "lists" / "val.txt")])
    rv, _ = multires.bn_recalibrate(model, [([xv], torch.zeros(4), torch.arange(4))], None, 160)
    saved = np.load(out / "logits" / "mr_bnrecal_r160_val.npy").astype(np.float32)
    assert float(np.abs(rv.single(xv).numpy() - saved).max()) > 1e-2


def test_thresholds_do_not_depend_on_test():
    out = OUT / "r6"
    (out / "logits").mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(0)
    n = 40
    keys = ["r160", "r192", "r224"]
    val = {k: (g.normal(size=(n, 45)) * 4).astype(np.float16) for k in keys}
    lab = {"val": g.integers(0, 45, n), "test": g.integers(0, 45, n)}
    pm = {160: 100, 192: 150, 224: 210}
    chains = [(160, 224), (192, 224), (160, 192, 224)]
    a = Namespace(mode="timm-mr", arch=ARCH)
    res = []
    for seed in (1, 2):
        gt = np.random.default_rng(seed)
        test = {k: (gt.normal(size=(n, 45)) * 4).astype(np.float16) for k in keys}
        e = Namespace(splits=["val", "test"], targets=[2.0, 5.0], val_match=3.0, tag=f"t{seed}", ckpt="c.pt")
        res.append(multires._report(e, a, {"epoch": 1}, f"t{seed}", {"val": val, "test": test}, lab, pm, chains, out,
                              {"bn_stats": "shared"}))
    c1, c2 = res[0]["chosen"], res[1]["chosen"]
    assert len(c1) == len(c2) == 3 * 3
    for p, q in zip(c1, c2):
        assert p["threshold"] == q["threshold"] and p.get("val_top1") == q.get("val_top1")
    assert any(p.get("test_top1") != q.get("test_top1") or p.get("test_exit_counts") != q.get("test_exit_counts")
               for p, q in zip(c1, c2))
    print(f"  thresholds identical under two different TEST sets: {[p['threshold'] for p in c1]}")


def test_cumulative_cost_recomputed_from_saved_logits():
    out = OUT / "fake_eval"
    if not (out / "mr_eval.json").exists():
        _eval_fake()
    for tag in ("mr", "mr_bnrecal"):
        js = json.loads((out / f"{tag}_eval.json").read_text(encoding="utf-8"))
        pa = js["macs"]["pass_alone"]
        for name, cc in js["macs"]["chains"].items():
            rs = [int(v) for v in name.split("/")]
            assert rs[-1] == 224 and cc == list(np.cumsum([pa[f"r{r}"] for r in rs]))
        with open(out / f"{tag}_curve.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert {r["loop"] for r in rows} == {"160/224", "192/224", "160/192/224"}
        checked = 0
        for row in rows:
            th = float(row["threshold"])
            rs = [int(v) for v in row["loop"].split("/")]
            cc = js["macs"]["chains"][row["loop"]]
            for split in ("val", "test"):
                y = np.load(out / "logits" / f"labels_{split}.npy")
                cp = [np_softmax_conf(np.load(out / "logits" / f"{tag}_r{r}_{split}.npy")) for r in rs]
                n = len(y)
                exit_at = np.full(n, len(rs) - 1)
                for i in range(n):
                    for j in range(len(rs) - 1):
                        if cp[j][0][i] >= th:
                            exit_at[i] = j
                            break
                pred = np.array([cp[exit_at[i]][1][i] for i in range(n)])
                cost = np.mean([cc[j] for j in exit_at]) / M.REF
                counts = "/".join(str(int((exit_at == j).sum())) for j in range(len(rs)))
                assert row[f"{split}_exit_counts"] == counts, (tag, row["loop"], th, split)
                assert abs(float(row[f"{split}_mean_rel_macs"]) - round(cost, 5)) < 2e-5
                assert abs(float(row[f"{split}_top1"]) - 100.0 * (pred == y).mean()) < 1e-3
                checked += 1
        print(f"  {tag}: {checked} curve cells recomputed (exit counts, mean cumulative MACs, top-1)")


# ------------------------------------------------------------------------------------------ checkpoint selection
def test_checkpoint_chosen_on_val_224_pass():
    out = OUT / "train"
    r = TR.main(["--mode", "timm-mr", "--arch", ARCH, "--mr-res", "160", "192", "--mr-self-kd", "--out", str(out),
                 "--synthetic", "4", "--batch", "2", "--eval-batch", "2", "--epochs", "2", "--device", "cpu",
                 "--no-amp", "--teacher-arch", TI, "--lr", "1e-3"])
    hist = json.loads((out / "history.json").read_text(encoding="utf-8"))["history"]
    assert len(hist) == 2 and all(len(h["val"]["top1"]) == 3 for h in hist)
    best_ep = max(range(2), key=lambda i: (hist[i]["val"]["top1"][-1], -i)) + 1
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert ck["epoch"] == best_ep and r["best_val"] == hist[best_ep - 1]["val"]["top1"][-1]
    assert ck["args"]["mode"] == "timm-mr" and str(Path.home()) not in str(ck["args"]["out"])
    print(f"  val 224 top-1 per epoch {[h['val']['top1'][-1] for h in hist]}; saved epoch {ck['epoch']}")


# ------------------------------------------------------------------------------------------ export
def test_export_224_json():
    a = TR.parser().parse_args(["--mode", "timm-mr", "--arch", ARCH, "--out", "runs/check_mr", "--synthetic", "2",
                                "--mr-res", "160", "192"])
    ck = save_ckpt(perturbed_mr(7), a, "check_mr")
    info = EX.main(["--ckpt", str(ck), "--out-dir", str(OUT / "onnx"), "--res", "224", "--n-check", "2"])
    js = (OUT / "onnx" / info["file"].replace(".onnx", ".json")).read_text(encoding="utf-8")
    for s in {os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME"), str(Path.home())} - {None, ""}:
        assert s.lower() not in js.lower()
    assert info["file"] == "check_mr_timm-mr_r224.onnx" and info["input_shapes"] == [[1, 3, 224, 224]]
    assert info["timm_mr"]["trained_res"] == [160, 192, 224] and info["check"]["passed"] in (True, None)
    if SINGLE_MODELS_EVAL.exists():
        assert info["macs"] == json.loads(SINGLE_MODELS_EVAL.read_text(encoding="utf-8"))["macs"]["single"]
    print(f"  224 export: {info['file']}, MACs {info['macs']:,}, check {info['check'].get('passed')}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    fails, n = 0, 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        n += 1
        try:
            fn()
            print(f"PASS {name}")
        except Exception as ex:  # noqa
            traceback.print_exc()
            print(f"FAIL {name}: {ex!r}")
            fails += 1
    print(f"{n - fails}/{n} passed, {fails} failed")
    sys.exit(1 if fails else 0)
