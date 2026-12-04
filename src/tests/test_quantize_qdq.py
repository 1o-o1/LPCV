"""Tests of quantize_qdq.py: CPU, random weights, random images, no downloads.
Run: python -B tests/test_quantize_qdq.py   (or python -m pytest tests/test_quantize_qdq.py).
Needs torch, timm, onnx, onnxruntime and PIL. Outputs go to tests/_qdq/ (overwritten per run).

Models: a tiny timm ViT (32x32 input, patch 8, width 32, 2 blocks, 2 heads, 5 classes, explicit attention)
and timm fastvit_t8 after reparameterisation at 64x64, both exported like export_onnx.py (opset 17,
TorchScript exporter, constant folding), with an export JSON that has the same preprocessing block.
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent / "_qdq"
REAL_ONNX = ROOT.parent / "results" / "onnx"
BOARD = ROOT.parent / "jetson"
N_CLASSES, N_TRAIN, N_VAL, N_TEST = 5, 8, 4, 2
# tiny ViT: 32x32 input, patch 8 -> 16 patches + class token = 17 tokens, width 32, MLP 128, 2 heads of 16
TOK, D, MLP, HEADS, HD, PATCHES = 17, 32, 128, 2, 16, 16
MACS = {"conv": PATCHES * D * 3 * 8 * 8, "qkv": TOK * D * 3 * D, "attn": HEADS * TOK * TOK * HD,
        "proj": TOK * D * D, "fc": TOK * D * MLP, "head": D * N_CLASSES}
BLOCK_MACS = MACS["qkv"] + 2 * MACS["attn"] + MACS["proj"] + 2 * MACS["fc"]
TOTAL_MACS = MACS["conv"] + 2 * BLOCK_MACS + MACS["head"]
LINEAR_MACS = TOTAL_MACS - 4 * MACS["attn"]

_STATE = {}


def deps_available():
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        import timm  # noqa: F401
        import torch  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


def preprocessing_block(r):
    return {"color": "RGB", "layout": "NCHW", "resize": f"whole image to {r}x{r}, bicubic",
            "scale": "pixel / 255", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
            "formula": "(pixel / 255 - mean) / std"}


def export(model, r, stem, arch):
    import torch
    od = OUT / "onnx"
    od.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (torch.randn(1, 3, r, r),), str(od / f"{stem}.onnx"), opset_version=17,
                          input_names=["input"], output_names=["logits"], do_constant_folding=True, dynamo=False)
    info = {"file": f"{stem}.onnx", "mode": "single", "architecture": arch, "resolution": r,
            "input_shapes": [[1, 3, r, r]], "input_names": ["input"], "output_names": ["logits"], "batch": 1,
            "dtype": "float32", "depth": None, "params": int(sum(p.numel() for p in model.parameters())),
            "macs": TOTAL_MACS if arch == "tiny_vit" else 0, "description": f"test {arch}",
            "preprocessing": preprocessing_block(r), "source_run": "test", "source_epoch": 0}
    (od / f"{stem}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return od / f"{stem}.onnx"


def setup():
    """Fake data root (train/val/test lists of random PNGs) and the two exported models, once per run."""
    if _STATE:
        return _STATE
    import timm
    import torch
    from PIL import Image
    from timm.utils.model import reparameterize_model
    if OUT.exists():
        shutil.rmtree(OUT)
    data = OUT / "data"
    rng = np.random.default_rng(0)
    lists = {}
    for split, n in (("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST)):
        rows = []
        for c in range(N_CLASSES):
            d = data / split / f"c{c}"
            d.mkdir(parents=True, exist_ok=True)
            for k in range(n):
                h, w = int(rng.integers(36, 60)), int(rng.integers(36, 60))
                base = rng.integers(0, 255, size=3)
                img = np.clip(base + rng.normal(0, 40, size=(h, w, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(img).save(d / f"img_{k}.png")
                rows.append(f"{split}/c{c}/img_{k}.png\t{c}")
        (data / "lists").mkdir(exist_ok=True)
        (data / "lists" / f"{split}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        lists[split] = rows
    torch.manual_seed(0)
    vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=32, patch_size=8, embed_dim=D,
                            depth=2, num_heads=HEADS, num_classes=N_CLASSES).eval()
    for b in vit.blocks:
        b.attn.fused_attn = False          # explicit q @ k^T, softmax, @ v (as export_onnx.py)
    fv = reparameterize_model(timm.create_model("fastvit_t8", pretrained=False, num_classes=N_CLASSES).eval())
    _STATE.update(data=data, lists=lists, vit=export(vit, 32, "tiny_vit_r32", "tiny_vit"),
                  fastvit=export(fv, 64, "fastvit_t8_r64", "fastvit_t8"))
    return _STATE


def run(src, out_name, *extra):
    import quantize_qdq as Q
    s = setup()
    argv = ["--onnx", str(src), "--data-root", str(s["data"]), "--out-dir", str(OUT / "q"), "--name", out_name,
            "--n-calib", "10", "--provider", "cpu", "--threads", "2"] + list(extra)
    info = Q.main(argv)
    assert isinstance(info, dict), info
    import onnx
    return info, onnx.load(str(OUT / "q" / f"{out_name}.onnx"))


# ---------------- graph checks ----------------

def producers(model):
    return {o: n for n in model.graph.node for o in n.output}


def from_dq(model, tensor):
    p = producers(model).get(tensor)
    return p is not None and p.op_type == "DequantizeLinear"


def gemm_nodes(model):
    return [n for n in model.graph.node if n.op_type in ("Conv", "MatMul", "Gemm")]


def is_attn_matmul(node):
    return node.op_type == "MatMul" and "/attn/MatMul" in node.name


def check_qdq_structure(model, quantized_names):
    """Every DequantizeLinear output feeds only planned GEMM nodes, through their first two inputs; every
    planned GEMM reads both inputs through a DQ; nothing else (LayerNorm, Softmax, Erf, Add, Mul) reads a DQ."""
    import quantize_qdq as Q
    dq_out = {n.output[0]: n for n in model.graph.node if n.op_type == "DequantizeLinear"}
    consts = Q.const_values(model.graph)
    for n in model.graph.node:
        for k, t in enumerate(n.input):
            if t in dq_out:
                assert n.name in quantized_names and k < 2, (n.op_type, n.name, k)
    for n in gemm_nodes(model):
        q = n.name in quantized_names
        assert all(from_dq(model, t) for t in n.input[:2]) == q, n.name
        assert not any(from_dq(model, t) for t in n.input[:2]) or q, n.name
        if n.op_type in ("Conv", "Gemm") and len(n.input) > 2:
            assert not from_dq(model, n.input[2]), f"bias of {n.name} must stay float"
    # each DQ has exactly one consumer (dedicated pairs) and each Q feeds exactly one DQ
    consumers = {}
    for n in model.graph.node:
        for t in n.input:
            consumers.setdefault(t, []).append(n)
    for t, dq in dq_out.items():
        assert len(consumers.get(t, [])) == 1, t
        q = producers(model)[dq.input[0]]
        assert q.op_type == "QuantizeLinear" and len(consumers[dq.input[0]]) == 1
        zp = consts[dq.input[2]]
        assert zp.dtype == np.int8 and not zp.any(), "zero point must be int8 0"
        scale = consts[dq.input[1]]
        assert scale.dtype == np.float32 and (scale > 0).all()
        axis = Q.attr(dq, "axis", None)
        src = q.input[0]
        if src in consts:                                    # weight: per-channel symmetric
            w = consts[src].astype(np.float32)
            assert axis is not None and scale.ndim == 1 and scale.shape[0] == w.shape[axis], (src, axis)
            other = tuple(d for d in range(w.ndim) if d != axis)
            np.testing.assert_allclose(scale, np.abs(w).max(axis=other) / 127.0, rtol=1e-6)
            wq = Q.quantize_weight(w, scale, axis)
            assert wq.min() >= -127 and wq.max() <= 127
        else:                                                # activation: per tensor
            assert scale.ndim == 0 and axis is None, src
    return len(dq_out)


def logits_pair(src, qmodel, n=10):
    import onnxruntime as ort
    import quantize_qdq as Q
    s = setup()
    meta = json.loads(Path(str(src)[:-5] + ".json").read_text(encoding="utf-8"))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    fp = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    qs = ort.InferenceSession(qmodel.SerializeToString(), so, providers=["CPUExecutionProvider"])
    out = []
    for row in s["lists"]["val"][:n]:
        x = Q.preprocess(str(s["data"] / row.split("\t")[0]), meta)
        out.append((fp.run(None, {"input": x})[0], qs.run(None, {"input": x})[0]))
    return out


# ---------------- tests ----------------

def test_calibration_selection_and_thresholds():
    import quantize_qdq as Q
    items = [(f"a/{i}.png", i % 7) for i in range(70)]
    sel = Q.select_calibration(items, 23, 0)
    counts = np.bincount([lab for _, lab in sel], minlength=7)
    assert len(sel) == 23 and list(counts) == [4, 4, 3, 3, 3, 3, 3], counts      # 23 = 7 * 3 + 2
    assert sel == Q.select_calibration(items, 23, 0) and sel != Q.select_calibration(items, 23, 1)
    assert [items.index(x) for x in sel] == sorted(items.index(x) for x in sel)  # list order kept
    assert Q.calib_tag("percentile", 99.99) == "p9999" and Q.calib_tag("minmax", 99.99) == "mm"
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=200000))
    edges = np.linspace(0, x.max(), 2049)
    h = np.histogram(x, bins=2048, range=(0, x.max()))[0]
    thr = Q.entropy_threshold(h, edges)
    assert 1.5 < thr < x.max(), (thr, x.max())               # clips the Gaussian tail, keeps the bulk
    print(f"  class-balanced 23 of 7 classes {[int(c) for c in counts]}; entropy threshold {thr:.2f} of max {x.max():.2f}")


def test_vit_linear_preset():
    s = setup()
    info, qm = run(s["vit"], "vit_lin_mm", "--preset", "linear", "--calib-method", "minmax")
    qnames = {n.name for n in gemm_nodes(qm) if not is_attn_matmul(n)}
    attn = [n for n in gemm_nodes(qm) if is_attn_matmul(n)]
    assert len(attn) == 4 and len(qnames) == 10, (len(attn), sorted(qnames))
    n_dq = check_qdq_structure(qm, qnames)
    assert n_dq == 20                                         # 10 nodes x (activation + weight)
    for n in attn:
        assert not any(from_dq(qm, t) for t in n.input), n.name
    q = info["quantization"]
    cov = q["coverage"]
    assert (cov["gemm_nodes"], cov["int8_nodes"], cov["float_nodes"]) == (14, 10, 4), cov
    assert cov["gemm_macs"] == TOTAL_MACS and cov["int8_macs"] == LINEAR_MACS, (cov["gemm_macs"], cov["int8_macs"])
    assert abs(cov["int8_share_count"] - 10 / 14) < 1e-12
    assert cov["by_kind"]["act_matmul"] == {"nodes": 4, "int8": 0, "macs": 4 * MACS["attn"], "int8_macs": 0}
    assert cov["by_kind"]["conv"]["int8_macs"] == MACS["conv"]
    assert cov["by_kind"]["weight_gemm"]["int8_macs"] == MACS["head"]
    for op in ("LayerNormalization", "Softmax", "Erf"):
        assert q["float_op_types"].get(op, 0) > 0, op
    assert q["float_op_types"].get("MatMul") == 4 and "Conv" not in q["float_op_types"], q["float_op_types"]
    # JSON: preprocessing and shapes as the source, the board loader accepts it
    src = json.loads((s["vit"].with_suffix(".json")).read_text(encoding="utf-8"))
    assert info["preprocessing"] == src["preprocessing"] and info["input_shapes"] == src["input_shapes"]
    assert info["resolution"] == 32 and info["file"] == "vit_lin_mm.onnx"
    sys.path.insert(0, str(BOARD))
    try:
        import resloop
        meta = resloop.load_meta(str(OUT / "q"), str(OUT / "q" / "vit_lin_mm.engine"))
        assert meta["preprocessing"] == src["preprocessing"]
    finally:
        sys.path.remove(str(BOARD))
    # calibration: TRAIN only, 2 per class, hash of the written list
    cal = q["calibration"]
    txt = (OUT / "q" / "vit_lin_mm.calib.txt").read_text(encoding="utf-8")
    lines = txt.splitlines()
    assert len(lines) == 10 and all(l.startswith("train/") for l in lines)
    assert set(s["lists"]["train"]) >= set(lines)
    import hashlib
    assert cal["calib_list_sha256"] == hashlib.sha256(txt.encode()).hexdigest()
    assert cal["per_class"] == {str(c): 2 for c in range(N_CLASSES)} and cal["split"] == "train"
    # validation: both top-1 values, agreement, per-image file
    v = q["validation"]
    assert v["n_images"] == N_CLASSES * N_VAL and 0 <= v["agreement"] <= 1
    assert 0 <= v["top1_fp32"] <= 100 and 0 <= v["top1_qdq"] <= 100 and v["list"] == "lists/val.txt"
    assert 0 <= v["macro_f1_fp32"] <= 100 and 0 <= v["macro_f1_qdq"] <= 100
    assert len((OUT / "q" / "vit_lin_mm.val.csv").read_text().splitlines()) == 1 + N_CLASSES * N_VAL
    # numerics: the Q/DQ model runs and stays close to FP32
    worst, ref = 0.0, 0.0
    for f, g in logits_pair(s["vit"], qm):
        worst, ref = max(worst, float(np.abs(f - g).max())), max(ref, float(np.abs(f).max()))
    assert worst <= 0.1 * ref + 0.02, (worst, ref)
    print(f"  linear: INT8 nodes 10/14, MACs {LINEAR_MACS}/{TOTAL_MACS}; max |logit diff| {worst:.4f} "
          f"(max |logit| {ref:.3f}); val top-1 fp32 {v['top1_fp32']:.1f} qdq {v['top1_qdq']:.1f} "
          f"agreement {v['agreement']:.2f}")


def test_vit_linear_attn_preset():
    s = setup()
    info, qm = run(s["vit"], "vit_linattn_p9999", "--preset", "linear+attn", "--calib-method", "percentile",
                   "--percentile", "99.99")
    qnames = {n.name for n in gemm_nodes(qm)}
    assert check_qdq_structure(qm, qnames) == 28              # 10 x 2 + 4 attention MatMuls x 2 activations
    cov = info["quantization"]["coverage"]
    assert (cov["gemm_nodes"], cov["int8_nodes"], cov["int8_macs"]) == (14, 14, TOTAL_MACS), cov
    fo = info["quantization"]["float_op_types"]
    assert not any(op in fo for op in ("Conv", "MatMul", "Gemm")), fo   # every GEMM is INT8
    sc = info["quantization"]["activation_scales"]
    assert all(v["threshold"] <= v["amax"] + 1e-9 for v in sc.values())
    assert any(v["threshold"] < v["amax"] for v in sc.values())  # the percentile clips some tensors
    soft = [t for t in sc if "Softmax" in t]
    assert soft and all(sc[t]["amax"] <= 1.0 + 1e-6 for t in soft)
    worst, ref = 0.0, 0.0
    for f, g in logits_pair(s["vit"], qm):
        worst, ref = max(worst, float(np.abs(f - g).max())), max(ref, float(np.abs(f).max()))
    assert worst <= 0.15 * ref + 0.02, (worst, ref)
    print(f"  linear+attn: INT8 nodes 14/14, {len(sc)} activation scales; max |logit diff| {worst:.4f}")


def test_entropy_and_int8_weight_form():
    import quantize_qdq as Q
    s = setup()
    info, qm = run(s["vit"], "vit_lin_ent_w8", "--preset", "linear", "--calib-method", "entropy",
                   "--weight-form", "int8", "--val-n", "6")
    consts = Q.const_values(qm.graph)
    dq_w = [n for n in qm.graph.node if n.op_type == "DequantizeLinear" and n.input[0] in consts]
    assert len(dq_w) == 10 and all(consts[n.input[0]].dtype == np.int8 for n in dq_w)
    names = {t.name for t in qm.graph.initializer}
    for n in dq_w:                   # the INT8 copy replaces the FP32 weight, which is no longer stored
        assert n.input[0].endswith("_int8") and n.input[0][:-len("_int8")] not in names, n.input[0]
        assert consts[n.input[1]].ndim == 1 and not consts[n.input[2]].any()
    assert info["quantization"]["validation"]["n_images"] == 6
    assert info["quantization"]["calibration"]["method"] == "entropy"
    worst, ref = 0.0, 0.0
    for f, g in logits_pair(s["vit"], qm, 5):
        worst, ref = max(worst, float(np.abs(f - g).max())), max(ref, float(np.abs(f).max()))
    assert worst <= 0.1 * ref + 0.02, (worst, ref)
    print(f"  entropy, INT8 weights with DQ only: max |logit diff| {worst:.4f}")


def test_fastvit_convolutions():
    import quantize_qdq as Q
    s = setup()
    info, qm = run(s["fastvit"], "fv_lin_mm", "--preset", "linear", "--calib-method", "minmax")
    g = gemm_nodes(qm)
    assert not any(n.op_type == "MatMul" for n in g)
    qnames = {n.name for n in g}
    check_qdq_structure(qm, qnames)
    cov = info["quantization"]["coverage"]
    assert cov["int8_nodes"] == cov["gemm_nodes"] == len(g) and cov["int8_share_macs"] == 1.0, cov
    assert "act_matmul" not in cov["by_kind"]
    consts = Q.const_values(qm.graph)
    dw = [n for n in g if n.op_type == "Conv" and Q.attr(n, "group", 1) > 1]
    assert dw, "expected depthwise convolutions in fastvit_t8"
    for n in dw:                     # per output channel on axis 0, one scale per channel
        dq = producers(qm)[n.input[1]]
        w = consts[producers(qm)[dq.input[0]].input[0]]
        assert Q.attr(dq, "axis") == 0 and consts[dq.input[1]].shape == (w.shape[0],)
    # MACs agree with a direct count from the weight and output shapes
    shapes = Q.tensor_shapes(qm)
    direct = 0
    for n in g:
        out, w = shapes[n.output[0]], consts[producers(qm)[producers(qm)[n.input[1]].input[0]].input[0]].shape
        direct += int(np.prod(out)) * (int(np.prod(w[1:])) if n.op_type == "Conv" else w[1])
    assert cov["gemm_macs"] == direct, (cov["gemm_macs"], direct)
    # linear+attn gives the same graph on a model without attention MatMuls
    info2, qm2 = run(s["fastvit"], "fv_linattn_mm", "--preset", "linear+attn", "--calib-method", "minmax",
                     "--skip-eval")
    assert info2["quantization"]["coverage"]["int8_nodes"] == cov["int8_nodes"]
    assert info2["quantization"]["validation"] is None
    print(f"  fastvit_t8: {len(g)} GEMM nodes ({len(dw)} grouped convolutions) all INT8, "
          f"{cov['gemm_macs']} MACs at 64x64")


def test_exclude_nodes():
    s = setup()
    info, qm = run(s["vit"], "vit_lin_mm_nofc2", "--preset", "linear", "--calib-method", "minmax",
                   "--exclude-nodes", r"/mlp/fc2/", "--skip-eval")
    qnames = {n.name for n in gemm_nodes(qm) if not is_attn_matmul(n) and "/mlp/fc2/" not in n.name}
    assert len(qnames) == 8
    check_qdq_structure(qm, qnames)
    q = info["quantization"]
    assert len(q["exclude_nodes"]["nodes"]) == 2 and q["exclude_nodes"]["regex"] == "/mlp/fc2/"
    cov = q["coverage"]
    assert (cov["int8_nodes"], cov["int8_macs"]) == (8, LINEAR_MACS - 2 * MACS["fc"]), cov
    print(f"  --exclude-nodes /mlp/fc2/: INT8 nodes 8/14, the two fc2 MatMuls stay float")


def test_refusals():
    import quantize_qdq as Q
    s = setup()
    argv = ["--onnx", str(s["vit"]), "--data-root", str(s["data"]), "--out-dir", str(OUT / "q"),
            "--name", "vit_lin_mm", "--n-calib", "10", "--provider", "cpu", "--skip-eval"]
    assert Q.main(argv) == 3                                   # never overwrites
    bad = OUT / "data" / "lists" / "train_bad.txt"            # a list that contains validation images
    bad.write_text("\n".join(s["lists"]["val"]) + "\n", encoding="utf-8")
    try:
        Q.main(["--onnx", str(s["vit"]), "--data-root", str(s["data"]), "--out-dir", str(OUT / "q"),
                "--name", "bad", "--train-list", str(bad), "--n-calib", "5", "--provider", "cpu", "--skip-eval"])
        raise AssertionError("calibration on validation images was accepted")
    except SystemExit as e:
        assert "calibration images are also in the validation list" in str(e)
    bad_test = OUT / "data" / "lists" / "train_bad_test.txt"   # test images, found by folder (test.txt unread)
    bad_test.write_text("\n".join(s["lists"]["test"]) + "\n", encoding="utf-8")
    (OUT / "data" / "lists" / "test.txt").rename(OUT / "data" / "lists" / "test.txt.hidden")
    try:
        Q.main(["--onnx", str(s["vit"]), "--data-root", str(s["data"]), "--out-dir", str(OUT / "q"),
                "--name", "bad_test", "--train-list", str(bad_test), "--n-calib", "5", "--provider", "cpu",
                "--skip-eval"])
        raise AssertionError("calibration on test images was accepted")
    except SystemExit as e:
        assert "under a val/ or test/ folder" in str(e)
    finally:
        (OUT / "data" / "lists" / "test.txt.hidden").rename(OUT / "data" / "lists" / "test.txt")
    print("  refuses to overwrite, refuses calibration images from the validation list or a test folder")


def test_real_exports_counts():
    """The exported board models in results/onnx, analysis only (no data needed). Skipped if absent."""
    import onnx
    import quantize_qdq as Q
    cases = {"vit_tiny_r224_seed0_single_r224": (74, 50, 48), "vit_tiny_r176_seed0_single_r176": (74, 50, 48),
             "fastvit_t8_r224_lr2e4_seed0_timm-single_r224": (53, 53, 0)}
    done = 0
    for stem, (n_all, n_lin, n_wmm) in cases.items():
        p = REAL_ONNX / f"{stem}.onnx"
        if not p.exists():
            print(f"  skip {stem}: not in results/onnx")
            continue
        m = onnx.load(str(p))
        rows = Q.analyse(m, "linear", "cpu", 2)
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        macs = sum(r["macs"] for r in rows)
        assert len(rows) == n_all and sum(r["planned"] for r in rows) == n_lin, (stem, len(rows))
        assert sum(r["kind"] == "weight_matmul" for r in rows) == n_wmm
        assert all(r["macs"] is not None for r in rows)
        ratio = macs / meta["macs"]
        assert 0.97 < ratio < 1.01, (stem, macs, meta["macs"])
        lin = sum(r["macs"] for r in rows if r["planned"]) / macs
        print(f"  {stem}: {len(rows)} GEMM nodes, linear preset {n_lin} ({100 * n_lin / n_all:.1f} % by count, "
              f"{100 * lin:.1f} % by MACs); GEMM MACs / export JSON MACs = {ratio:.4f}")
        done += 1
    return done


ALL = [test_calibration_selection_and_thresholds, test_vit_linear_preset, test_vit_linear_attn_preset,
       test_entropy_and_int8_weight_form, test_fastvit_convolutions, test_exclude_nodes, test_refusals,
       test_real_exports_counts]

if __name__ == "__main__":
    if not deps_available():
        print("SKIP: torch, timm, onnx, onnxruntime or PIL is not importable")
        raise SystemExit(0)
    fails = 0
    for fn in ALL:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"FAIL {fn.__name__}: {ex}")
            fails += 1
    print(f"{len(ALL) - fails}/{len(ALL)} passed")
    raise SystemExit(1 if fails else 0)
