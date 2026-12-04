"""CPU tests of --init-ckpt and of the recipe options of train.py. Random weights replace the checkpoints.
No downloads.

Run: python -B tests/test_recipe.py
The first two tests compare with byte copies of train.py and model_shared_loops.py from before these options
were added. The folder is read from the environment variable RECIPE_BEFORE, else tests/_recipe_before. The two
tests are skipped when the copies are not there. Outputs go to tests/_recipe/ and are overwritten per run.
"""
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import evaluate as ER  # noqa: E402
import model_shared_loops as shared_loops  # noqa: E402
import train as TR  # noqa: E402
from model_merge_and_timm import TimmSingle  # noqa: E402
from model_shared_loops import BlockLoop, RecLoop  # noqa: E402
from model_two_pass import create_vit  # noqa: E402

TI = "vit_tiny_patch16_224"
OUT = ROOT / "tests" / "_recipe"
NEW_KEYS = {"init_ckpt": None, "crop_scale_min": 0.5, "rot90": False, "mixup_alpha": 0.0, "cutmix_prob": 0.0,
            "mix_off_frac": 0.1, "ce_weight": 1.0, "grad_clip": 0.0, "ema": 0.0}
MODES = {"recloop": ["--rec-experts", "4", "--rec-attn", "1"],
         "blockloop": ["--bl-tie-epochs", "0.5", "--bl-exit"],
         "mrloop": ["--mr-res", "160", "192"],
         "single": []}


def _common(out, steps=2, epochs=1):
    return ["--arch", TI, "--out", str(out), "--synthetic", "8", "--batch", "4", "--eval-batch", "4",
            "--epochs", str(epochs), "--max-steps", str(steps), "--device", "cpu", "--no-amp", "--teacher-arch", TI]


def _fresh(name):
    out = OUT / name
    shutil.rmtree(out, ignore_errors=True)
    return out


def _ck(out, name="best.pt"):
    return torch.load(out / name, map_location="cpu", weights_only=False)


def _hist(out):
    return json.loads((out / "history.json").read_text(encoding="utf-8"))


def _same_state(a, b):
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def _old_modules():
    """Byte copies from before the change, loaded as old_train and old_model_shared_loops. The old train
    module is bound to the old model module. None if the copies are not there."""
    d = Path(os.environ.get("RECIPE_BEFORE", ROOT / "tests" / "_recipe_before"))
    if not (d / "train.py").exists() or not (d / "model_shared_loops.py").exists():
        return None

    def load(name, fname):
        spec = importlib.util.spec_from_file_location(name, d / fname)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m

    cur = sys.modules["model_shared_loops"]
    try:
        oh7 = load("old_model_shared_loops", "model_shared_loops.py")
        sys.modules["model_shared_loops"] = oh7
        otr = load("old_train", "train.py")
    finally:
        sys.modules["model_shared_loops"] = cur
    return otr, oh7


def _log_lines(out):
    lines = (out / "log.txt").read_text(encoding="utf-8").splitlines()
    return [re.sub(r'"seconds": [0-9.e+-]+', '"seconds": 0', s) for s in lines if not s.startswith("ARGS ")]


def _args_line(out):
    return json.loads(next(s for s in (out / "log.txt").read_text(encoding="utf-8").splitlines()
                           if s.startswith("ARGS "))[5:])


def _strip_seconds(h):
    h = json.loads(json.dumps(h))
    for r in h.get("history", []):
        r.pop("seconds", None)
    return h


# ============================================================================== defaults unchanged
def test_defaults_bit_identical_to_before():
    mods = _old_modules()
    if mods is None:
        print("  SKIP: no byte copies of the old code (set RECIPE_BEFORE)")
        return
    otr, _ = mods
    for mode, extra in MODES.items():
        outs = {}
        for tag, mod in (("old", otr), ("new", TR)):
            out = outs[tag] = _fresh(f"bit_{mode}_{tag}")
            r = mod.main(["--mode", mode, *_common(out, steps=1), *extra])
            assert r["steps"] == 1
        co, cn = _ck(outs["old"]), _ck(outs["new"])
        assert _same_state(co["model"], cn["model"]), f"{mode}: first-step weights differ"
        ho, hn = _hist(outs["old"]), _hist(outs["new"])
        assert _strip_seconds(ho) == _strip_seconds(hn), f"{mode}: history differs"
        assert ho["history"][0]["train_loss"] == hn["history"][0]["train_loss"]
        assert _log_lines(outs["old"]) == _log_lines(outs["new"]), f"{mode}: log differs"
        ao, an = _args_line(outs["old"]), _args_line(outs["new"])
        assert {k: v for k, v in an.items() if k not in NEW_KEYS and k != "out"} == \
               {k: v for k, v in ao.items() if k != "out"}
        assert {k: an[k] for k in NEW_KEYS} == NEW_KEYS and list(an)[:len(ao)] == list(ao)
        assert {k: v for k, v in cn["args"].items() if k not in NEW_KEYS and k != "out"} == \
               {k: v for k, v in co["args"].items() if k != "out"}
        assert not (outs["new"] / "last.pt").exists()
        if mode == "recloop":
            assert (outs["old"] / "select_table.json").read_text(encoding="utf-8") == \
                   (outs["new"] / "select_table.json").read_text(encoding="utf-8")
        print(f"  {mode}: step-1 loss {hn['history'][0]['train_loss']!r} and {len(cn['model'])} tensors "
              f"bit-identical to the old code")


def test_old_loss_functions_bit_identical():
    """Direct loss and gradient comparison on fixed inputs, recloop and blockloop with a feature term and exits."""
    mods = _old_modules()
    if mods is None:
        print("  SKIP: no byte copies of the old code (set RECIPE_BEFORE)")
        return
    otr, oh7 = mods
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(3))
    y = torch.tensor([3, 7])
    torch.manual_seed(5)
    teacher = create_vit(TI, 45, dynamic=False).eval()
    fteacher = create_vit(TI, 45).eval()
    for mode, extra in (("recloop", ["--rec-experts", "4", "--rec-attn", "2"]), ("blockloop", ["--bl-exit"]),
                        ("mrloop", ["--mr-res", "160", "192", "--mr-self-kd"]), ("single", [])):
        a = TR.parser().parse_args(["--mode", mode, "--arch", TI, "--out", "u", "--synthetic", "4", *extra])
        res = {}
        for tag, mod in (("old", otr), ("new", TR)):
            torch.manual_seed(11)
            s = mod.build_student(a).train()
            ctx = {"fteacher": fteacher, "beta": 0.37, "warm": False} if mode in shared_loops.SHARED_LOOP_MODES else None
            gen = torch.Generator().manual_seed(0)
            loss, _ = mod.compute_loss(s, teacher, x, y, a, gen, ctx=ctx)
            loss.backward()
            res[tag] = (loss.detach(), {n: q.grad.clone() for n, q in s.named_parameters() if q.grad is not None})
        assert torch.equal(res["old"][0], res["new"][0]), mode
        assert list(res["old"][1]) == list(res["new"][1])
        assert all(torch.equal(res["old"][1][n], res["new"][1][n]) for n in res["old"][1]), mode
        print(f"  {mode}: loss {res['new'][0].item()!r} and {len(res['new'][1])} gradients bit-identical")


# ============================================================================== --init-ckpt
def test_init_ckpt_round_trip():
    for mode, extra in MODES.items():
        src = _fresh(f"ic_{mode}")
        TR.main(["--mode", mode, *_common(src, steps=2), *extra])
        ck = _ck(src)
        # EVAL0 only (--epochs 0)
        out = _fresh(f"ic_{mode}_eval0")
        r = TR.main(["--mode", mode, *_common(out, steps=1, epochs=0), *extra, "--init-ckpt", str(src / "best.pt")])
        iv = r["initial_val"]
        assert iv["val"] == ck["val"], (mode, iv["val"], ck["val"])
        assert iv["init_ckpt"]["val"] == ck["val"] and iv["init_ckpt"]["epoch"] == ck["epoch"]
        log = (out / "log.txt").read_text(encoding="utf-8")
        assert "INIT-CKPT" in log and "SELECT" not in log and "ANNEAL" not in log
        assert not (out / "select_table.json").exists()
        if mode in shared_loops.SHARED_LOOP_MODES:
            assert iv["init"]["method"] == "init-ckpt"
        # one training step with EMA decay 1: the EMA keeps the loaded weights exactly
        out = _fresh(f"ic_{mode}_cont")
        TR.main(["--mode", mode, *_common(out, steps=1), *extra, "--init-ckpt", str(src / "best.pt"),
                 "--ema", "1.0"])
        last = _ck(out, "last.pt")
        assert _same_state(last["model"], ck["model"]), f"{mode}: loaded weights differ from the checkpoint"
        assert last["val"] == ck["val"] and _hist(out)["initial_val"]["val"] == ck["val"]
        assert last["args"]["init_ckpt"] == str(src / "best.pt").replace(os.path.expanduser("~"), "~")
        print(f"  {mode}: EVAL0 {iv['val']['top1']} == saved val, loaded weights equal ({len(ck['model'])} tensors)")
    # structure flags must match the checkpoint
    for mode, bad in (("blockloop", ["--bl-kv-reuse"]), ("recloop", ["--rec-attn", "2"]),
                      ("mrloop", ["--mr-res", "160"]), ("single", ["--res", "192"])):
        try:
            TR.main(["--mode", mode, *_common(_fresh("ic_bad"), steps=1), *MODES[mode], *bad,
                     "--init-ckpt", str(OUT / f"ic_{mode}" / "best.pt")])
        except SystemExit as ex:
            assert "differ from the checkpoint" in str(ex), ex
        else:
            raise AssertionError(f"{mode} {bad}: mismatch not rejected")
    try:
        TR.main(["--mode", "single", *_common(_fresh("ic_bad"), steps=1), "--init-ckpt",
                 str(OUT / "ic_mrloop" / "best.pt")])
    except SystemExit as ex:
        assert "checkpoint" in str(ex)
    else:
        raise AssertionError("mode mismatch not rejected")
    print("  structure-flag and mode mismatches rejected")


# ============================================================================== mixing
class _MixArgs:
    def __init__(self, alpha, cutmix):
        self.mixup_alpha, self.cutmix_prob = alpha, cutmix


def test_mix_batch_images_and_labels():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 3, 32, 32, generator=g)
    y = torch.tensor([0, 5, 9, 44, 5, 2])
    z = torch.randn(6, 45, generator=g)
    a = TR.parser().parse_args(["--mode", "single", "--out", "u"])
    for kind, prob in (("mixup", 0.0), ("cutmix", 1.0)):
        for seed in range(5):
            xm, t, info = TR.mix_batch(x, y, _MixArgs(0.4, prob), np.random.default_rng(seed))
            assert info["kind"] == kind
            lam, perm = info["lam"], info["perm"]
            assert sorted(perm.tolist()) == list(range(6)) and 0.0 <= lam <= 1.0
            exp_t = lam * F.one_hot(y, 45).float() + (1 - lam) * F.one_hot(y[perm], 45).float()
            assert torch.equal(t, exp_t) and torch.allclose(t.sum(1), torch.ones(6))
            if kind == "mixup":
                assert torch.equal(xm, lam * x + (1 - lam) * x[perm])
            else:
                y1, y2, x1, x2 = info["box"]
                inside = torch.zeros(32, 32, dtype=torch.bool)
                inside[y1:y2, x1:x2] = True
                assert torch.equal(xm[..., inside], x[perm][..., inside])
                assert torch.equal(xm[..., ~inside], x[..., ~inside])
                assert abs(lam - (1 - inside.sum().item() / (32 * 32))) < 1e-12
            # CE on the mixed target = lam CE(y_a) + (1 - lam) CE(y_b), both with label smoothing
            ce = F.cross_entropy(z, t, label_smoothing=0.1)
            ref = lam * F.cross_entropy(z, y, label_smoothing=0.1) + \
                (1 - lam) * F.cross_entropy(z, y[perm], label_smoothing=0.1)
            assert abs(ce.item() - ref.item()) < 1e-5, (ce.item(), ref.item())
            tl = torch.randn(6, 45, generator=g)
            kd = F.kl_div(F.log_softmax(z / 2, 1), F.softmax(tl / 2, 1), reduction="batchmean") * 4
            assert abs(TR.kd_ce(z, tl, t, a).item() - (ref + kd).item()) < 1e-5
        print(f"  {kind}: images, box/lambda and mixed labels as specified (5 draws)")
    x0 = x.clone()
    TR.mix_batch(x, y, _MixArgs(0.4, 1.0), np.random.default_rng(0))
    assert torch.equal(x, x0)  # input batch not modified


def test_teacher_and_student_see_the_same_mixed_image_and_mix_off():
    orig_cl, orig_mix = TR.compute_loss, TR.mix_batch
    for mode, extra in MODES.items():
        calls, mixes = [], []

        def mix_rec(x, y, args, rng, num_classes=45):
            xo, t, info = orig_mix(x, y, args, rng, num_classes)
            mixes.append((xo.clone(), t.clone(), info["kind"]))
            return xo, t, info

        def cl_rec(student, teacher, x, y, args, gen=None, ctx=None):
            seen = {"t": [], "s": [], "f": []}
            hooks = [teacher.patch_embed.register_forward_pre_hook(lambda m, i: seen["t"].append(i[0].clone())),
                     student.vit.patch_embed.register_forward_pre_hook(lambda m, i: seen["s"].append(i[0].clone()))]
            if ctx is not None:
                hooks.append(ctx["fteacher"].patch_embed.register_forward_pre_hook(
                    lambda m, i: seen["f"].append(i[0].clone())))
            try:
                return orig_cl(student, teacher, x, y, args, gen, ctx)
            finally:
                for h in hooks:
                    h.remove()
                calls.append((x.detach().clone(), y.clone(), seen))

        out = _fresh(f"mix_{mode}")
        TR.compute_loss, TR.mix_batch = cl_rec, mix_rec
        try:
            TR.main(["--mode", mode, *_common(out, steps=4, epochs=2), *extra, "--mixup-alpha", "0.4",
                     "--cutmix-prob", "0.5", "--mix-off-frac", "0.5"])
        finally:
            TR.compute_loss, TR.mix_batch = orig_cl, orig_mix
        assert len(calls) == 4 and len(mixes) == 2, (len(calls), len(mixes))
        for i, (x, y, seen) in enumerate(calls):
            mixed = i < 2  # epoch 1 of 2 mixes, epoch 2 (last half) does not
            assert (y.ndim == 2) == mixed
            if mixed:
                assert torch.equal(x, mixes[i][0]) and torch.equal(y, mixes[i][1])
            assert seen["t"] and all(torch.equal(t, x) for t in seen["t"])
            assert seen["s"] and any(torch.equal(s, x) for s in seen["s"])
            assert all(torch.equal(s, TR.resize(x, s.shape[-1])) for s in seen["s"])
            if mode in shared_loops.SHARED_LOOP_MODES:
                assert seen["f"] and all(torch.equal(f, x) for f in seen["f"])
        h = _hist(out)
        assert [r["mixing"] for r in h["history"]] == [True, False]
        kinds = [k for _, _, k in mixes]
        print(f"  {mode}: teacher{' + feature teacher' if mode in shared_loops.SHARED_LOOP_MODES else ''} and student "
              f"inputs equal the mixed batch ({kinds}); no mixing in epoch 2 (--mix-off-frac 0.5)")


# ============================================================================== CE / KD weights
def test_ce_kd_weights_in_shared_loop_modes():
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(1))
    y = torch.tensor([1, 4])
    torch.manual_seed(2)
    teacher = create_vit(TI, 45, dynamic=False).eval()
    tl = teacher(x).detach()
    for mode, extra in (("recloop", ["--rec-experts", "4", "--rec-attn", "1", "--exit-recs", "2", "4"]),
                        ("blockloop", ["--bl-exit"])):
        torch.manual_seed(3)
        a0 = TR.parser().parse_args(["--mode", mode, "--arch", TI, "--out", "u", *extra])
        s = TR.build_student(a0).eval()
        with torch.no_grad():
            for h in getattr(s, "exit_heads", {}).values():  # non-zero exit heads so every output counts
                h[1].weight.normal_(0, 0.05)
            outs = s.exits(x)
        T = 2.0
        ce = [F.cross_entropy(z, y, label_smoothing=0.1).item() for z in outs]
        kd = [(F.kl_div(F.log_softmax(z / T, 1), F.softmax(tl / T, 1), reduction="batchmean") * T * T).item()
              for z in outs]
        sk = [(shared_loops.self_kd(z, outs[-1], T)).item() for z in outs[:-1]]
        vals = {}
        for cw, kw in ((1.0, 1.0), (0.2, 1.8), (0.0, 2.0), (2.0, 0.0)):
            a = TR.parser().parse_args(["--mode", mode, "--arch", TI, "--out", "u", *extra, "--ce-weight", str(cw),
                                        "--kd-weight", str(kw), "--feat-beta", "0"])
            with torch.no_grad():
                loss, _ = shared_loops.compute_loss(s, lambda _x: tl, x, y, a, {"fteacher": None, "beta": 0.0})
            if mode == "recloop":
                w = shared_loops.exit_weights(len(outs))
                ref = sum(wj * (0.5 * cw * c + 0.5 * kw * k) for wj, c, k in zip(w, ce, kd))
            else:
                ref = sum(0.5 * cw * c + 0.5 * kw * k for c, k in zip(ce, kd)) + 0.5 * sum(sk)
            assert abs(loss.item() - ref) < 1e-4 * max(1.0, abs(ref)), (mode, cw, kw, loss.item(), ref)
            vals[(cw, kw)] = loss.item()
        assert len(set(round(v, 6) for v in vals.values())) == 4
        print(f"  {mode}: loss = sum 0.5 ce_w CE + 0.5 kd_w KD over {len(outs)} outputs; "
              + ", ".join(f"(ce {c}, kd {k}) {v:.4f}" for (c, k), v in vals.items()))
    # through main: --kd-weight changes the recloop training loss (it was ignored before)
    tl_ = {}
    for kw in ("1.0", "0.0"):
        out = _fresh(f"kdw_{kw}")
        TR.main(["--mode", "recloop", *_common(out, steps=1), *MODES["recloop"], "--kd-weight", kw,
                 "--feat-beta", "0", "--rec-init", "mean"])
        tl_[kw] = _hist(out)["history"][0]["train_loss"]
    assert tl_["1.0"] != tl_["0.0"]
    print(f"  recloop main: train loss kd 1.0 {tl_['1.0']:.5f}, kd 0.0 {tl_['0.0']:.5f}")


# ============================================================================== EMA
def test_ema_update_params_and_bn_buffers():
    torch.manual_seed(0)
    m = TimmSingle("fastvit_t8", 45).train()
    ema = TR.ModelEMA(m, 0.75)
    p0 = {n: q.detach().clone() for n, q in ema.model.named_parameters()}
    with torch.no_grad():
        m.single(torch.randn(2, 3, 64, 64))  # train-mode forward: BN running statistics change
        for q in m.parameters():
            q.add_(0.01)
    ema.update(m)
    P = dict(m.named_parameters())
    err = max((q - (0.75 * p0[n] + 0.25 * P[n])).abs().max().item() for n, q in ema.model.named_parameters())
    bufs = dict(m.named_buffers())
    bn = [n for n in bufs if n.endswith("running_mean")]
    assert err < 1e-6 and bn
    assert all(torch.equal(b, bufs[n]) for n, b in ema.model.named_buffers())
    assert all(not q.requires_grad for q in ema.model.parameters())
    print(f"  fastvit_t8: EMA params max err {err:.1e}, {len(bn)} BN running means copied")


def test_ema_validation_best_and_last_load_in_eval():
    for mode, extra in (("single", []), ("blockloop", MODES["blockloop"]), ("recloop", MODES["recloop"])):
        out = _fresh(f"ema_{mode}")
        TR.main(["--mode", mode, *_common(out, steps=4, epochs=2), *extra, "--ema", "0.5"])
        h = _hist(out)
        last, best = _ck(out, "last.pt"), _ck(out, "best.pt")
        assert all(r["weights"] == "ema" for r in h["history"])
        assert last["epoch"] == 2 and last["val"] == h["history"][-1]["val"]
        assert best["val"]["top1"][-1] == max(r["val"]["top1"][-1] for r in h["history"])
        assert set(last["model"]) == set(best["model"]) and not any(k.startswith("own.") for k in last["model"])
        raw = _fresh(f"ema_{mode}_raw")  # same run without EMA: other weights, no last.pt
        TR.main(["--mode", mode, *_common(raw, steps=4, epochs=2), *extra])
        assert not (raw / "last.pt").exists() and "weights" not in _hist(raw)["history"][-1]
        assert not _same_state(_ck(raw)["model"], last["model"]) or _ck(raw)["epoch"] != 2
        s = ER.main(["--ckpt", str(out / "last.pt"), "--out", str(out / "eval"), "--tag", "last", "--synthetic", "6",
                     "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0"])
        assert s["ckpt_epoch"] == 2 and s["train_args"]["ema"] == 0.5
        print(f"  {mode}: EMA val per epoch {[r['val']['top1'][-1] for r in h['history']]}, last.pt epoch 2 "
              f"loads in evaluate.py ({len(s['per_pass'])} outputs)")


# ============================================================================== gradient clipping
def test_grad_clip():
    orig = torch.nn.utils.clip_grad_norm_
    rec = []

    def clip_rec(params, max_norm, *a, **k):
        params = list(params)
        pre = orig(params, max_norm, *a, **k)
        post = torch.norm(torch.stack([q.grad.norm() for q in params if q.grad is not None]))
        rec.append((float(pre), float(post), max_norm))
        return pre

    torch.nn.utils.clip_grad_norm_ = clip_rec
    try:
        out = _fresh("clip")
        TR.main(["--mode", "single", *_common(out, steps=2), "--grad-clip", "0.001"])
        n_clip = len(rec)
        TR.main(["--mode", "single", *_common(_fresh("noclip"), steps=2)])
    finally:
        torch.nn.utils.clip_grad_norm_ = orig
    assert n_clip == 2 and len(rec) == 2
    for pre, post, mx in rec:
        assert mx == 0.001 and pre > mx and abs(post - mx) < 1e-6 * 10, (pre, post)
    w1, w0 = _ck(OUT / "clip")["model"], _ck(OUT / "noclip")["model"]
    assert not _same_state(w1, w0)
    print(f"  grad norms before/after clipping: {[(round(p, 4), round(q, 6)) for p, q, _ in rec]}")


# ============================================================================== crop scale and rot90
def _tiny_data():
    from PIL import Image
    root = OUT / "data"
    shutil.rmtree(root, ignore_errors=True)
    (root / "lists").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 8), ("val", 4)):
        lines = []
        for i in range(n):
            rel = f"img/{split}_{i}.png"
            (root / "img").mkdir(exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (80, 96, 3), dtype=np.uint8)).save(root / rel)
            lines.append(f"{rel}\t{i % 45}")
        (root / "lists" / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_crop_scale_and_rot90():
    root = _tiny_data()
    new = TR.TrainDS(root)
    mods = _old_modules()
    if mods is not None:
        old = mods[0].TrainDS(root)
        assert repr(old.tf) == repr(new.tf)
        for s in range(3):
            torch.manual_seed(s); a = old[s][0]
            torch.manual_seed(s); b = new[s][0]
            assert torch.equal(a, b)
    assert "scale=(0.5, 1.0)" in repr(new.tf) and "Rot90" not in repr(new.tf)
    rot = TR.TrainDS(root, 0.35, True)
    norot = TR.TrainDS(root, 0.35, False)
    names = [type(t).__name__ for t in rot.tf.transforms]
    assert names == ["RandomResizedCrop", "RandomHorizontalFlip", "RandomVerticalFlip", "ToTensor", "RandomRot90",
                     "Normalize"]
    assert rot.tf.transforms[0].scale == (0.35, 1.0)
    ks = set()
    for s in range(12):
        torch.manual_seed(s); a = rot[s % 8][0]
        torch.manual_seed(s); b = norot[s % 8][0]
        k = int(torch.randint(4, (1,)))
        ks.add(k)
        assert torch.equal(a, torch.rot90(b, k, dims=(-2, -1))), s
    assert ks == {0, 1, 2, 3}
    out = _fresh("rot_data")
    TR.main(["--mode", "single", "--arch", TI, "--out", str(out), "--data-root", str(root), "--batch", "4",
             "--eval-batch", "4", "--epochs", "1", "--device", "cpu", "--no-amp", "--teacher-arch", TI,
             "--workers", "0", "--crop-scale-min", "0.35", "--rot90", "--init", str(_teacher_file()),
             "--teacher", str(_teacher_file())])  # a plain ViT-Ti file serves as init and teacher
    assert _ck(out)["args"]["rot90"] is True and _ck(out)["args"]["crop_scale_min"] == 0.35
    print(f"  defaults unchanged{' (old TrainDS identical)' if mods else ''}; scale (0.35, 1); rot90 after the "
          f"flips, k in {sorted(ks)}; real-data run with both")


def _teacher_file():
    p = OUT / "teacher_ti.pt"
    if not p.exists():
        torch.manual_seed(0)
        torch.save({"model": create_vit(TI, 45, dynamic=False).state_dict()}, p)
    return p


# ============================================================================== old checkpoints
def test_eval_load_args_without_new_keys():
    ck = _ck(OUT / "ic_mrloop")
    for k in NEW_KEYS:
        ck["args"].pop(k, None)
    a = ER.load_args(ck)
    assert all(getattr(a, k) == v for k, v in NEW_KEYS.items())
    p = OUT / "ic_mrloop" / "old_args.pt"
    torch.save(ck, p)
    s = ER.main(["--ckpt", str(p), "--out", str(OUT / "ic_mrloop" / "eval_old"), "--tag", "old", "--synthetic", "6",
                 "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0"])
    assert s["train_args"]["ema"] == 0.0
    print("  checkpoint args without the new keys load with the defaults. evaluate.py runs")


# ============================================================================== continuation beta, mix-off rounding
def test_init_ckpt_keeps_beta_and_mix_off_rounding():
    # continuation without --feat-beta uses the original run's automatic beta, not a new measurement
    extra = MODES["recloop"]
    src = _fresh("beta_src")
    TR.main(["--mode", "recloop", *_common(src, steps=2), *extra])
    beta0 = _hist(src)["beta_info"]["beta"]
    out = _fresh("beta_cont")
    TR.main(["--mode", "recloop", *_common(out, steps=1), *extra, "--init-ckpt", str(src / "best.pt")])
    bi = _hist(out)["beta_info"]
    assert bi["beta"] == beta0 and bi["source"] == "init-ckpt history.json", (bi, beta0)
    out = _fresh("beta_given")
    TR.main(["--mode", "recloop", *_common(out, steps=1), *extra, "--init-ckpt", str(src / "best.pt"),
             "--feat-beta", "0.25"])
    assert _hist(out)["beta_info"] == {"beta": 0.25, "source": "--feat-beta"}
    (src / "history.json").unlink()
    try:
        TR.main(["--mode", "recloop", *_common(_fresh("beta_none"), steps=1), *extra, "--init-ckpt",
                 str(src / "best.pt")])
    except SystemExit as ex:
        assert "--feat-beta" in str(ex), ex
    else:
        raise AssertionError("missing history.json not rejected")
    print(f"  continuation keeps beta {beta0:.4f} from history.json; --feat-beta overrides; missing file rejected")
    # 5 epochs, --mix-off-frac 0.1: 0.5 rounds up to 1 epoch without mixing (round() gave 0)
    out = _fresh("mix_off5")
    TR.main(["--mode", "single", *_common(out, steps=10, epochs=5), "--mixup-alpha", "0.4"])
    assert [r["mixing"] for r in _hist(out)["history"]] == [True, True, True, True, False]
    print("  5 epochs at --mix-off-frac 0.1: last epoch without mixing")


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
