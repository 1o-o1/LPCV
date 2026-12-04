"""Explicit INT8 quantisation of a fixed-shape FP32 ONNX file from export_onnx.py: insert QuantizeLinear /
DequantizeLinear (Q/DQ) pairs for TensorRT, calibrate on TRAIN images, and compare FP32 and Q/DQ top-1 on
VALIDATION images with onnxruntime.

    python quantize_qdq.py --onnx onnx/vit_tiny_r224_seed0_single_r224.onnx --preset linear+attn \
        --calib-method percentile --percentile 99.99 --out-dir onnx_int8

Presets (what gets Q/DQ):
  linear       every weighted GEMM: each Conv with a constant weight (the ViT patch embedding, every FastViT
               convolution), each MatMul with a constant right-hand weight (qkv, attention projection, the two
               MLP layers) and each Gemm with a constant weight (the head). Q/DQ on the activation input
               (per tensor) and on the weight (per output channel). LayerNorm, Softmax, GELU, the two attention
               matrix products (activation times activation), residual adds and biases stay floating point.
  linear+attn  linear, plus Q/DQ on both inputs of every activation-times-activation MatMul (q @ k^T and
               softmax @ v), per tensor. A graph without such MatMuls (FastViT-T8) gives the same graph.
  --exclude-nodes REGEX keeps the matching Conv/MatMul/Gemm nodes in floating point (decide on validation).

Quantisation scheme (the TensorRT rules, TensorRT 10.x "Explicit Quantization"):
  - INT8, symmetric, zero point 0. Activations per tensor, scale = threshold / 127, Q saturates to
    [-128, 127]. Weights per output channel (Conv and Gemm with transB=1: axis 0; MatMul [K, N] and Gemm
    with transB=0: the last axis), scale = max |w| / 127, values in [-127, 127].
  - Only the inputs of the weighted operation are quantised, never its output. Bias stays FP32.
  - One dedicated Q/DQ pair per consumer input (TensorRT cannot share a pair between two consumers).
  - Weights: by default the FP32 weight is kept and gets its own Q/DQ pair (--weight-form qdq, the form of
    the onnxruntime option AddQDQPairToWeight=True, recommended for TensorRT). --weight-form int8 stores the
    INT8 weight with a DequantizeLinear only.
  These are the settings of onnxruntime quantize_static(quant_format=QDQ, per_channel=True,
  activation_type=weight_type=QInt8, extra_options={ActivationSymmetric, WeightSymmetric: True,
  AddQDQPairToWeight: True, DedicatedQDQPair: True, QuantizeBias: False,
  QDQOpTypePerChannelSupportToAxis: {MatMul: 1}}) with nodes_to_quantize = the preset's nodes. The Q/DQ
  insertion is written here instead of calling quantize_static because its histogram calibrators keep the
  outputs of every calibration image in memory until the end (about 18 GB for ViT-Ti and about 100 GB
  for ViT-B at 512 images) and because it calibrates every MatMul tensor even when a node is excluded.

Calibration (--calib-method), on --n-calib TRAIN images (default 512), class balanced, seeded:
  minmax      threshold = max |x| over all calibration images.
  percentile  histogram of |x| with --num-bins bins on [0, max |x|] (a second pass); threshold = upper edge
              of the bin where the cumulative share reaches --percentile (default 99.99).
  entropy     the same histogram; threshold that minimises the KL divergence between the clipped
              histogram and its 128-level quantised copy (the TensorRT entropy calibrator rule).

Evaluation: the FP32 ONNX and the Q/DQ ONNX on the VALIDATION list (all images, or a seeded subset with
--val-n), batch 1, preprocessing from the export JSON (as on the board). Writes top-1 of both, the
agreement of the predicted classes, and per-image predictions. FP32 predictions are cached per source
ONNX and image selection. The Q/DQ session runs with graph optimisation disabled by default, so every Q/DQ
pair runs as quantise then dequantise in FP32 (simulated INT8, no onnxruntime integer kernels).

Outputs in --out-dir (never overwritten): <name>.onnx, <name>.json (the export JSON's preprocessing block
and shapes, so the board scripts read it unchanged, plus a "quantization" block: settings, calibration list
hash, Q/DQ coverage by count and by MACs counted from the written graph, activation scales and validation
results), <name>.calib.txt (the calibration list) and <name>.val.csv. Default name:
<source stem>_qdq_<lin|linattn>_<mm|p9999|ent>. No absolute paths, host names or user names are written.
The last line printed starts with RESULT.
"""
import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DEFAULT_DATA = os.environ.get("LPCV_DATA", "data/resisc45")  # folder with the RESISC45 images and lists/
PRESETS = {"linear": {"conv", "weight_matmul", "weight_gemm"},
           "linear+attn": {"conv", "weight_matmul", "weight_gemm", "act_matmul"}}
PRESET_TAG = {"linear": "lin", "linear+attn": "linattn"}
GEMM_OPS = ("Conv", "MatMul", "Gemm")
A_QMAX = 127.0      # activation scale = threshold / 127 (Q saturates to [-128, 127])
W_QMAX = 127        # weight values in [-127, 127]


# ---------------- small helpers ----------------

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_list(path):
    """'relative/path<TAB>label' per line (train.read_list)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rel, lab = line.rsplit("\t", 1)
            out.append((rel.strip(), int(lab)))
    if not out:
        raise ValueError(f"{Path(path).name}: empty list")
    return out


def list_text(items):
    return "".join(f"{rel}\t{lab}\n" for rel, lab in items)


def calib_tag(method, percentile):
    if method == "minmax":
        return "mm"
    if method == "entropy":
        return "ent"
    return "p" + f"{percentile:g}".replace(".", "")


def short_path(path, root):
    """Path relative to the data root when inside it, else the file name (no absolute paths in outputs)."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).name


# ---------------- data ----------------

def check_meta(meta):
    """The export JSON must describe the board preprocessing (as jetson/resloop.load_meta)."""
    pp = meta.get("preprocessing", {})
    for key in ("mean", "std"):
        if len(pp.get(key, [])) != 3:
            raise ValueError(f"preprocessing.{key} must have 3 values")
    if pp.get("scale") != "pixel / 255" or pp.get("color") != "RGB" or pp.get("layout") != "NCHW":
        raise ValueError(f"unexpected preprocessing {pp}")
    if not str(pp.get("resize", "")).startswith("whole image to") or "bicubic" not in str(pp.get("resize")):
        raise ValueError(f"unexpected resize rule {pp.get('resize')!r}")
    r = int(meta["resolution"])
    if list(meta["input_shapes"][0]) != [1, 3, r, r] or len(meta["input_shapes"]) != 1:
        raise ValueError(f"input shapes {meta['input_shapes']} do not match resolution {r}")


def preprocess(path, meta):
    """1x3xRxR float32 array: whole image resized to RxR (PIL bicubic), pixel / 255, (x - mean) / std.
    The same arithmetic as jetson/resloop.preprocess_pil."""
    from PIL import Image
    r = int(meta["resolution"])
    pp = meta["preprocessing"]
    with Image.open(path) as img:
        im = img.convert("RGB").resize((r, r), Image.BICUBIC)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - np.asarray(pp["mean"], dtype=np.float32)) / np.asarray(pp["std"], dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))[None].astype(np.float32)


def select_calibration(items, n, seed):
    """n entries, class balanced: n // C per class, one more for the first n % C classes (label order).
    Seeded shuffle within each class; the result is kept in list order."""
    by_class = defaultdict(list)
    for i, (_, lab) in enumerate(items):
        by_class[lab].append(i)
    labels = sorted(by_class)
    base, extra = divmod(n, len(labels))
    rng = random.Random(seed)
    chosen = []
    for k, lab in enumerate(labels):
        idx = list(by_class[lab])
        rng.shuffle(idx)
        want = base + (1 if k < extra else 0)
        if want > len(idx):
            raise ValueError(f"class {lab} has {len(idx)} images, {want} requested")
        chosen += idx[:want]
    return [items[i] for i in sorted(chosen)]


def select_subset(items, n, seed):
    if not n or n >= len(items):
        return list(items)
    return [items[i] for i in sorted(random.Random(seed).sample(range(len(items)), n))]


# ---------------- graph analysis ----------------

def const_values(graph):
    """name -> array for initializers, Constant outputs and Identity copies of them."""
    vals = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for n in graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    vals[n.output[0]] = numpy_helper.to_array(a.t)
        elif n.op_type == "Identity" and n.input[0] in vals:
            vals[n.output[0]] = vals[n.input[0]]
    return vals


def static_tensors(graph, consts):
    """Tensors that depend on no graph input (computed from constants only). Nodes are topologically sorted."""
    static = set(consts)
    for n in graph.node:
        if all(i == "" or i in static for i in n.input):
            static.update(n.output)
    return static


def attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def classify(node, consts, static):
    """(kind, activation input indices, weight input index or None, weight channel axis or None).
    Kinds: conv, weight_matmul, weight_gemm, act_matmul (quantisable by a preset), and other_* (never)."""
    ins = list(node.input)
    if node.op_type == "Conv":
        if ins[1] in consts and ins[0] not in static:
            return "conv", [0], 1, 0
        return "other_conv", [], None, None
    if node.op_type == "Gemm":
        if ins[1] in consts and ins[0] not in static and not attr(node, "transA", 0):
            return "weight_gemm", [0], 1, 0 if attr(node, "transB", 0) else 1
        return "other_gemm", [], None, None
    if node.op_type == "MatMul":
        a, b = ins
        if b in consts and a not in static:
            return "weight_matmul", [0], 1, consts[b].ndim - 1
        if a not in static and b not in static:
            return "act_matmul", [0, 1], None, None
        return "other_matmul", [], None, None
    return None, [], None, None


def tensor_shapes(model):
    """name -> list of ints for every tensor whose static shape is known after ONNX shape inference."""
    try:
        inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)
    except Exception:  # noqa: BLE001  (a model the checker accepts may still trip shape inference)
        inferred = model
    g = inferred.graph
    shapes = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        dims = vi.type.tensor_type.shape.dim
        if vi.type.tensor_type.HasField("shape") and all(d.HasField("dim_value") for d in dims):
            shapes[vi.name] = [int(d.dim_value) for d in dims]
    for t in g.initializer:
        shapes[t.name] = [int(d) for d in t.dims]
    return shapes


def shapes_by_running(model, names, provider="cpu", threads=4):
    """Shapes of tensors that shape inference left unknown: one onnxruntime run on a zero input."""
    sess = make_session(augmented(model, names).SerializeToString(), provider, threads, "all")
    feeds = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
             for i in sess.get_inputs()}
    outs = sess.run(list(names), feeds)
    return {n: list(o.shape) for n, o in zip(names, outs)}


def gemm_macs(node, shapes):
    """Multiply-accumulates of one Conv / MatMul / Gemm from its static shapes (None when unknown)."""
    out = shapes.get(node.output[0])
    if out is None:
        return None
    if node.op_type == "Conv":
        w = shapes.get(node.input[1])
        return None if w is None else int(np.prod(out)) * int(np.prod(w[1:]))
    a = shapes.get(node.input[0])
    if a is None:
        return None
    if node.op_type == "MatMul":
        return int(np.prod(out)) * int(a[-1])
    k = a[0] if attr(node, "transA", 0) else a[-1]
    return int(np.prod(out)) * int(k)


def analyse(model, preset, provider="cpu", threads=4, exclude=None):
    """One row per Conv / MatMul / Gemm (graph order): index, name, op, kind, MACs, planned inputs.
    exclude: regular expression; nodes whose name matches stay floating point (nodes_to_exclude)."""
    import re
    pattern = re.compile(exclude) if exclude else None
    g = model.graph
    consts = const_values(g)
    static = static_tensors(g, consts)
    rows = []
    for idx, node in enumerate(g.node):
        if node.op_type not in GEMM_OPS:
            continue
        kind, acts, w_idx, axis = classify(node, consts, static)
        name = node.name or f"{node.op_type}_{idx}"
        excluded = bool(pattern and pattern.search(name))
        rows.append({"index": idx, "name": name, "op": node.op_type,
                     "kind": kind, "group": attr(node, "group", 1) if node.op_type == "Conv" else None,
                     "act_inputs": acts, "weight_input": w_idx, "weight_axis": axis,
                     "excluded": excluded, "planned": kind in PRESETS[preset] and not excluded})
    shapes = tensor_shapes(model)
    missing = sorted({t for r in rows for t in [g.node[r["index"]].output[0], g.node[r["index"]].input[0]]
                      if t not in shapes})
    if missing:
        shapes.update(shapes_by_running(model, missing, provider, threads))
    for r in rows:
        r["macs"] = gemm_macs(g.node[r["index"]], shapes)
    return rows


# ---------------- calibration ----------------

def make_session(model_bytes, provider, threads, opt="all"):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3
    so.graph_optimization_level = {"disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                                   "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                                   "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}[opt]
    providers = ["CPUExecutionProvider"]
    if provider == "cuda" or (provider == "auto" and "CUDAExecutionProvider" in ort.get_available_providers()):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(model_bytes, so, providers=providers)


def augmented(model, tensors):
    """Copy of the model with the given intermediate tensors added as graph outputs."""
    m = copy.deepcopy(model)
    have = {o.name for o in m.graph.output}
    for t in tensors:
        if t not in have:
            m.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
    return m


def entropy_threshold(hist, edges, n_quant=128):
    """TensorRT entropy calibration on a histogram of |x|: the clip bin i (>= n_quant) that minimises
    KL(P_i || Q_i), P_i = first i bins with the clipped tail added to bin i-1, Q_i = P_i merged into n_quant
    levels and spread back over the non-empty bins. Returns the upper edge of bin i-1."""
    hist = np.asarray(hist, dtype=np.float64)
    n = len(hist)
    if n <= n_quant:
        return float(edges[-1])
    best_kl, best_i = np.inf, n
    for i in range(n_quant, n + 1):
        p = hist[:i].copy()
        p[-1] += hist[i:].sum()
        src = hist[:i]
        nz = src > 0
        group = (np.arange(i) * n_quant) // i
        sums = np.bincount(group, weights=src, minlength=n_quant)
        cnts = np.bincount(group, weights=nz.astype(np.float64), minlength=n_quant)
        q = np.where(nz, sums[group] / np.maximum(cnts[group], 1.0), 0.0)
        if p.sum() <= 0 or q.sum() <= 0:
            continue
        p /= p.sum()
        q /= q.sum()
        m = p > 0
        q_m = np.where(q[m] > 0, q[m], 1e-12)        # P mass where Q is empty is a large finite penalty
        kl = float(np.sum(p[m] * np.log(p[m] / q_m)))
        if kl < best_kl:
            best_kl, best_i = kl, i
    return float(edges[best_i])


def calibrate(model, act_tensors, images, meta, method, percentile=99.99, num_bins=2048, provider="cpu",
              threads=4, log=print):
    """Per-tensor statistics on the calibration images. Returns {tensor: {"amax", "threshold"}}.
    Streams one image at a time (memory does not grow with the number of images)."""
    g = model.graph
    in_name = g.input[0].name
    inner = [t for t in act_tensors if t != in_name]
    sess = make_session(augmented(model, inner).SerializeToString(), provider, threads, "all")

    def tensors_of(x):
        outs = sess.run(inner, {in_name: x}) if inner else []
        d = dict(zip(inner, outs))
        if in_name in act_tensors:
            d[in_name] = x
        return d

    amax = {t: 0.0 for t in act_tensors}
    t0 = time.time()
    for k, path in enumerate(images):
        for t, v in tensors_of(preprocess(path, meta)).items():
            amax[t] = max(amax[t], float(np.abs(v).max()))
        if (k + 1) % 128 == 0:
            log(f"  calibration pass 1: {k + 1}/{len(images)} images, {time.time() - t0:.0f} s")
    stats = {t: {"amax": a, "threshold": a} for t, a in amax.items()}
    if method == "minmax":
        return stats
    hists = {t: np.zeros(num_bins, dtype=np.int64) for t in act_tensors}
    for k, path in enumerate(images):
        for t, v in tensors_of(preprocess(path, meta)).items():
            if amax[t] > 0:
                hists[t] += np.histogram(np.abs(v), bins=num_bins, range=(0.0, amax[t]))[0]
        if (k + 1) % 128 == 0:
            log(f"  calibration pass 2: {k + 1}/{len(images)} images, {time.time() - t0:.0f} s")
    for t in act_tensors:
        if amax[t] <= 0:
            continue
        edges = np.linspace(0.0, amax[t], num_bins + 1)
        h = hists[t]
        if method == "percentile":
            cdf = np.cumsum(h) / max(h.sum(), 1)
            i = int(np.searchsorted(cdf, percentile / 100.0))
            thr = float(edges[min(i + 1, num_bins)])
        else:
            thr = entropy_threshold(h, edges)
        stats[t]["threshold"] = min(thr, amax[t])
    return stats


# ---------------- Q/DQ insertion ----------------

def weight_scales(w, axis):
    """Per-channel symmetric scales along axis: max |w| / 127 (1.0 for an all-zero channel)."""
    other = tuple(d for d in range(w.ndim) if d != axis)
    amax = np.abs(w).max(axis=other) if other else np.abs(w)
    return np.where(amax > 0, amax / W_QMAX, 1.0).astype(np.float32)


def quantize_weight(w, scale, axis):
    shape = [1] * w.ndim
    shape[axis] = -1
    return np.clip(np.rint(w / scale.reshape(shape)), -W_QMAX, W_QMAX).astype(np.int8)


def insert_qdq(model, rows, act_scales, weight_form="qdq"):
    """New model with dedicated Q/DQ pairs on the planned inputs of the planned rows."""
    m = copy.deepcopy(model)
    g = m.graph
    consts = const_values(g)
    nodes = list(g.node)
    plan = {r["index"]: r for r in rows if r["planned"]}
    new_nodes, new_inits, made = [], [], set()
    used = Counter()

    def init_once(name, array):
        if name not in made:
            new_inits.append(numpy_helper.from_array(array, name))
            made.add(name)
        return name

    def pair(src, scale, zp, axis, base):
        used[base] += 1
        tag = f"{base}_{used[base]}"
        q_out, dq_out = f"{tag}_q", f"{tag}_dq"
        kw = {} if axis is None else {"axis": int(axis)}
        new_nodes.append(helper.make_node("QuantizeLinear", [src, scale, zp], [q_out], name=f"{tag}_QuantizeLinear", **kw))
        new_nodes.append(helper.make_node("DequantizeLinear", [q_out, scale, zp], [dq_out],
                                          name=f"{tag}_DequantizeLinear", **kw))
        return dq_out

    for idx, node in enumerate(nodes):
        r = plan.get(idx)
        if r is not None:
            for k in r["act_inputs"]:
                t = node.input[k]
                s = init_once(f"{t}_act_scale", np.array(act_scales[t], dtype=np.float32))
                z = init_once(f"{t}_act_zero_point", np.array(0, dtype=np.int8))
                node.input[k] = pair(t, s, z, None, t)
            if r["weight_input"] is not None:
                k, axis = r["weight_input"], r["weight_axis"]
                t = node.input[k]
                w = consts[t].astype(np.float32)
                scale = weight_scales(w, axis)
                s = init_once(f"{t}_w_scale", scale)
                z = init_once(f"{t}_w_zero_point", np.zeros(scale.shape, dtype=np.int8))
                if weight_form == "qdq":
                    node.input[k] = pair(t, s, z, axis, t)
                else:
                    wq = init_once(f"{t}_int8", quantize_weight(w, scale, axis))
                    used[t] += 1
                    out = f"{t}_{used[t]}_dq"
                    new_nodes.append(helper.make_node("DequantizeLinear", [wq, s, z], [out],
                                                      name=f"{t}_{used[t]}_DequantizeLinear", axis=int(axis)))
                    node.input[k] = out
        new_nodes.append(node)
    g.ClearField("node")
    g.node.extend(new_nodes)
    g.initializer.extend(new_inits)
    if weight_form == "int8":   # drop FP32 weights that no node reads any more
        read = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        keep = [t for t in g.initializer if t.name in read]
        g.ClearField("initializer")
        g.initializer.extend(keep)
    return m


# ---------------- coverage from the written graph ----------------

def qdq_coverage(model, rows):
    """Which Conv / MatMul / Gemm nodes read every non-bias input through a DequantizeLinear, counted on the
    written graph. Returns (per-node list, summary)."""
    g = model.graph
    dq_out = {n.output[0] for n in g.node if n.op_type == "DequantizeLinear"}
    by_name = {n.name: n for n in g.node}
    nodes, summary = [], {"count": Counter(), "macs": Counter()}
    for r in rows:
        node = by_name[r["name"]] if r["name"] in by_name else None
        main_inputs = list(node.input[:2]) if node is not None else []
        q = bool(main_inputs) and all(i in dq_out for i in main_inputs)
        partial = any(i in dq_out for i in main_inputs) and not q
        nodes.append({"name": r["name"], "op": r["op"], "kind": r["kind"], "group": r["group"],
                      "macs": r["macs"], "int8": q, "partial": partial})
        key = "int8" if q else "float"
        summary["count"][key] += 1
        summary["macs"][key] += r["macs"] or 0
    n_all = sum(summary["count"].values())
    m_all = sum(summary["macs"].values())
    by_kind = defaultdict(lambda: {"nodes": 0, "int8": 0, "macs": 0, "int8_macs": 0})
    for n in nodes:
        b = by_kind[n["kind"]]
        b["nodes"] += 1
        b["int8"] += int(n["int8"])
        b["macs"] += n["macs"] or 0
        b["int8_macs"] += (n["macs"] or 0) if n["int8"] else 0
    out = {"gemm_nodes": n_all, "int8_nodes": summary["count"]["int8"], "float_nodes": summary["count"]["float"],
           "int8_share_count": summary["count"]["int8"] / n_all if n_all else None,
           "gemm_macs": m_all, "int8_macs": summary["macs"]["int8"], "float_macs": summary["macs"]["float"],
           "int8_share_macs": summary["macs"]["int8"] / m_all if m_all else None,
           "macs_unknown_nodes": sum(n["macs"] is None for n in nodes),
           "partial_nodes": sum(n["partial"] for n in nodes),
           "by_kind": dict(by_kind),
           "definition": "a Conv/MatMul/Gemm counts as INT8 when its data input and its weight (or second "
                         "activation) input both come from a DequantizeLinear; MACs from static ONNX shapes"}
    return nodes, out


def float_op_counts(model):
    """Op types that stay floating point: every node except Q/DQ, Constant, Identity and the INT8 GEMM nodes
    (a Conv/MatMul/Gemm whose two main inputs both come from a DequantizeLinear, the rule of qdq_coverage)."""
    dq_out = {n.output[0] for n in model.graph.node if n.op_type == "DequantizeLinear"}
    return dict(Counter(n.op_type for n in model.graph.node
                        if n.op_type not in ("QuantizeLinear", "DequantizeLinear", "Constant", "Identity")
                        and not (n.op_type in GEMM_OPS and len(n.input) >= 2
                                 and all(i in dq_out for i in n.input[:2]))))


# ---------------- evaluation ----------------

def evaluate(model_bytes, items, root, meta, provider, threads, opt, log=print, what=""):
    sess = make_session(model_bytes, provider, threads, opt)
    in_name = sess.get_inputs()[0].name
    preds, t0 = [], time.time()
    for k, (rel, _) in enumerate(items):
        logits = sess.run(None, {in_name: preprocess(os.path.join(root, rel), meta)})[0]
        preds.append(int(np.argmax(logits.reshape(-1))))
        if (k + 1) % 1000 == 0:
            log(f"  {what} {k + 1}/{len(items)} images, {time.time() - t0:.0f} s")
    return preds


def top1(preds, items):
    return 100.0 * sum(int(p == lab) for p, (_, lab) in zip(preds, items)) / len(items)


def macro_f1(preds, items):
    """Unweighted mean over the classes present in the labels of the per-class F-score (harmonic mean of
    precision and recall), in percent."""
    labels = [lab for _, lab in items]
    f1s = []
    for c in sorted(set(labels)):
        tp = sum(int(p == c and y == c) for p, y in zip(preds, labels))
        fp = sum(int(p == c and y != c) for p, y in zip(preds, labels))
        fn = sum(int(p != c and y == c) for p, y in zip(preds, labels))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return 100.0 * sum(f1s) / len(f1s)


# ---------------- main ----------------

def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True, help="FP32 ONNX from export_onnx.py")
    p.add_argument("--json", help="its export JSON (default: same stem, .json)")
    p.add_argument("--data-root", default=DEFAULT_DATA)
    p.add_argument("--train-list", help="calibration source (default <data-root>/lists/train.txt)")
    p.add_argument("--val-list", help="evaluation list (default <data-root>/lists/val.txt)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="linear")
    p.add_argument("--calib-method", choices=["minmax", "percentile", "entropy"], default="minmax")
    p.add_argument("--percentile", type=float, default=99.99)
    p.add_argument("--num-bins", type=int, default=2048)
    p.add_argument("--n-calib", type=int, default=512)
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--weight-form", choices=["qdq", "int8"], default="qdq",
                   help="qdq: FP32 weight with a Q/DQ pair (default); int8: INT8 weight with a DequantizeLinear")
    p.add_argument("--val-n", type=int, default=0, help="0 = every validation image; else a seeded subset")
    p.add_argument("--val-seed", type=int, default=0)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--provider", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--qdq-ort-opt", choices=["disable", "basic", "all"], default="disable",
                   help="onnxruntime graph optimisation for the Q/DQ model (disable = simulated INT8)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--exclude-nodes", help="regular expression: Conv/MatMul/Gemm nodes whose ONNX name matches "
                                           "stay floating point (a validation decision); adds _x<hash> to the name")
    p.add_argument("--name", help="output stem (default <source>_qdq_<preset tag>_<calibration tag>)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t_start = time.time()
    src = Path(os.path.expanduser(a.onnx))
    jpath = Path(os.path.expanduser(a.json)) if a.json else src.with_suffix(".json")
    root = Path(os.path.expanduser(a.data_root))
    train_list = Path(os.path.expanduser(a.train_list)) if a.train_list else root / "lists" / "train.txt"
    val_list = Path(os.path.expanduser(a.val_list)) if a.val_list else root / "lists" / "val.txt"
    out_dir = Path(os.path.expanduser(a.out_dir))
    name = a.name or f"{src.stem}_qdq_{PRESET_TAG[a.preset]}_{calib_tag(a.calib_method, a.percentile)}"
    if a.exclude_nodes and not a.name:
        name += "_x" + sha256_bytes(a.exclude_nodes.encode("utf-8"))[:6]
    out_onnx, out_json = out_dir / f"{name}.onnx", out_dir / f"{name}.json"
    if out_onnx.exists() or out_json.exists():
        print(f"ERROR: {name}.onnx or {name}.json already exists in the output folder", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(jpath.read_text(encoding="utf-8"))
    check_meta(meta)
    model = onnx.load(str(src))
    opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=0)
    if opset < 13:
        raise SystemExit(f"ERROR: opset {opset}; per-channel DequantizeLinear needs opset 13 or later")
    if len(model.graph.input) != 1:
        raise SystemExit("ERROR: expected exactly one graph input")
    seen = set()
    for idx, node in enumerate(model.graph.node):    # every GEMM node needs a unique name to be found again
        if node.op_type in GEMM_OPS and (not node.name or node.name in seen):
            node.name = f"{node.name or node.op_type}_{idx}"
        seen.add(node.name)

    # calibration images: TRAIN only. The test list is never opened: a calibration image must not be in the
    # validation list and must not lie under a validation or test folder (the lists use train/, val/, test/).
    train = read_list(train_list)
    val_all = read_list(val_list)
    calib = select_calibration(train, a.n_calib, a.calib_seed)
    held_out = {rel for rel, _ in val_all}
    held_out_dirs = {"val", "valid", "validation", "test"}
    clash = [rel for rel, _ in calib
             if rel in held_out or Path(rel).parts[0].lower() in held_out_dirs]
    if clash:
        raise SystemExit(f"ERROR: {len(clash)} calibration images are also in the validation list or lie "
                         "under a val/ or test/ folder")
    calib_txt = list_text(calib)
    calib_sha = sha256_bytes(calib_txt.encode("utf-8"))
    print(f"source {src.name}  preset {a.preset}  calibration {a.calib_method} "
          f"({len(calib)} train images, sha256 {calib_sha[:16]})", flush=True)

    rows = analyse(model, a.preset, a.provider, a.threads, a.exclude_nodes)
    g = model.graph
    act_tensors = sorted({g.node[r["index"]].input[k] for r in rows if r["planned"] for k in r["act_inputs"]})
    print(f"  {len(rows)} Conv/MatMul/Gemm nodes, {sum(r['planned'] for r in rows)} planned for INT8, "
          f"{len(act_tensors)} activation tensors to calibrate", flush=True)
    t0 = time.time()
    stats = calibrate(model, act_tensors, [str(root / rel) for rel, _ in calib], meta, a.calib_method,
                      a.percentile, a.num_bins, a.provider, a.threads)
    calib_s = time.time() - t0
    for t, s in stats.items():
        thr = s["threshold"]
        if thr <= 0:
            print(f"  WARNING: tensor {t} is zero on every calibration image; scale set to 1/127")
            thr = 1.0
        s["scale"] = thr / A_QMAX
    qmodel = insert_qdq(model, rows, {t: s["scale"] for t, s in stats.items()}, a.weight_form)
    onnx.checker.check_model(qmodel)
    qbytes = qmodel.SerializeToString()
    nodes, coverage = qdq_coverage(qmodel, rows)
    print(f"  INT8 GEMM nodes {coverage['int8_nodes']}/{coverage['gemm_nodes']} "
          f"({100 * coverage['int8_share_count']:.1f} % by count, "
          f"{100 * (coverage['int8_share_macs'] or 0):.1f} % by MACs); calibration {calib_s:.0f} s", flush=True)

    val_result = None
    if not a.skip_eval:
        val = select_subset(val_all, a.val_n, a.val_seed)
        val_sha = sha256_bytes(list_text(val).encode("utf-8"))
        src_sha = sha256_file(src)
        cache = out_dir / f"{src.stem}.fp32val_{val_sha[:12]}.json"
        fp_preds = None
        if cache.exists():
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("onnx_sha256") == src_sha and c.get("val_sha256") == val_sha:
                fp_preds = c["preds"]
                print(f"  FP32 validation predictions from cache {cache.name}")
        if fp_preds is None:
            fp_preds = evaluate(model.SerializeToString(), val, root, meta, a.provider, a.threads, "all",
                                what="FP32 validation")
            cache.write_text(json.dumps({"onnx": src.name, "onnx_sha256": src_sha, "val_sha256": val_sha,
                                         "n": len(val), "preds": fp_preds}), encoding="utf-8")
        q_preds = evaluate(qbytes, val, root, meta, a.provider, a.threads, a.qdq_ort_opt, what="Q/DQ validation")
        agree = sum(int(x == y) for x, y in zip(fp_preds, q_preds)) / len(val)
        val_result = {"list": short_path(val_list, root), "list_sha256": sha256_file(val_list),
                      "selection_sha256": val_sha, "n_images": len(val), "n_list": len(val_all),
                      "subset_seed": a.val_seed if a.val_n and a.val_n < len(val_all) else None,
                      "top1_fp32": top1(fp_preds, val), "top1_qdq": top1(q_preds, val),
                      "top1_delta": top1(q_preds, val) - top1(fp_preds, val), "agreement": agree,
                      "macro_f1_fp32": macro_f1(fp_preds, val), "macro_f1_qdq": macro_f1(q_preds, val),
                      "qdq_session": {"provider": a.provider, "graph_optimization": a.qdq_ort_opt}}
        with open(out_dir / f"{name}.val.csv", "w", encoding="utf-8", newline="\n") as f:
            f.write("index\tpath\tlabel\tpred_fp32\tpred_qdq\n")
            for i, ((rel, lab), p1, p2) in enumerate(zip(val, fp_preds, q_preds)):
                f.write(f"{i}\t{rel}\t{lab}\t{p1}\t{p2}\n")

    import onnxruntime as ort
    keep = ("mode", "architecture", "resolution", "input_shapes", "input_names", "output_names", "batch",
            "dtype", "depth", "params", "macs", "rel_macs_vs_vit_b_224", "ref_macs_vit_b_224", "preprocessing",
            "source_run", "source_epoch")
    info = {"file": out_onnx.name}
    info.update({k: meta[k] for k in keep if k in meta})
    info["description"] = (f"{meta.get('description', src.stem)}; INT8 Q/DQ ({a.preset}, "
                           f"{a.calib_method} calibration)")
    info["check"] = {"onnx_checker": "passed", "opset": opset}
    info["source_onnx"] = {"file": src.name, "sha256": sha256_file(src), "json": jpath.name,
                           "json_sha256": sha256_file(jpath), "export_check": meta.get("check")}
    counts_cal = Counter(lab for _, lab in calib)
    info["quantization"] = {
        "format": "QDQ", "tool": "src/quantize_qdq.py", "preset": a.preset,
        "preset_kinds": sorted(PRESETS[a.preset]),
        "exclude_nodes": {"regex": a.exclude_nodes, "nodes": [r["name"] for r in rows if r["excluded"]]},
        "calibration": {"method": a.calib_method,
                        "percentile": a.percentile if a.calib_method == "percentile" else None,
                        "num_bins": a.num_bins if a.calib_method != "minmax" else None,
                        "split": "train", "list": short_path(train_list, root),
                        "list_sha256": sha256_file(train_list), "n_images": len(calib), "seed": a.calib_seed,
                        "selection": "class balanced, seeded shuffle within each class",
                        "per_class": {str(k): v for k, v in sorted(counts_cal.items())},
                        "calib_list_file": f"{name}.calib.txt", "calib_list_sha256": calib_sha,
                        "seconds": round(calib_s, 1)},
        "activations": {"dtype": "int8", "granularity": "per tensor", "symmetric": True, "zero_point": 0,
                        "scale": "threshold / 127", "quantize_range": [-128, 127]},
        "weights": {"dtype": "int8", "granularity": "per output channel", "symmetric": True, "zero_point": 0,
                    "scale": "max |w| / 127", "range": [-W_QMAX, W_QMAX],
                    "axis": "Conv 0; Gemm transB=1 0, transB=0 1; MatMul last axis of the [K, N] weight",
                    "form": "FP32 weight with Q/DQ pair" if a.weight_form == "qdq" else "INT8 weight with DQ"},
        "bias": "float32, not quantised", "outputs_of_weighted_ops": "not quantised",
        "qdq_pairs": "one dedicated pair per consumer input",
        "high_precision_type": "float32 in the ONNX; build_engines.py sets the TensorRT FP16 flag, so the "
                               "layers without Q/DQ may run in FP16",
        "float_op_types": float_op_counts(qmodel),
        "coverage": coverage, "nodes": nodes,
        "activation_scales": {t: {"amax": s["amax"], "threshold": s["threshold"], "scale": s["scale"]}
                              for t, s in sorted(stats.items())},
        "source_json_macs": meta.get("macs"),
        "validation": val_result,
        "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__},
        "seconds_total": None}
    (out_dir / f"{name}.calib.txt").write_text(calib_txt, encoding="utf-8", newline="\n")
    tmp = out_dir / f"{name}.onnx.tmp"
    tmp.write_bytes(qbytes)
    os.replace(tmp, out_onnx)
    info["quantization"]["onnx_sha256"] = sha256_file(out_onnx)
    info["quantization"]["seconds_total"] = round(time.time() - t_start, 1)
    out_json.write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    v = val_result or {}
    fmt = (lambda x: f"{x:.3f}" if isinstance(x, float) else "n/a")
    print(f"wrote {out_onnx.name}, {out_json.name}, {name}.calib.txt"
          + (f", {name}.val.csv" if val_result else ""))
    print(f"RESULT {name} preset {a.preset} calib {calib_tag(a.calib_method, a.percentile)} "
          f"val_n {v.get('n_images', 0)} top1_fp32 {fmt(v.get('top1_fp32'))} top1_qdq {fmt(v.get('top1_qdq'))} "
          f"delta {fmt(v.get('top1_delta'))} agree {fmt(v.get('agreement'))} "
          f"int8_count {coverage['int8_nodes']}/{coverage['gemm_nodes']} "
          f"int8_macs_share {fmt(coverage['int8_share_macs'])}", flush=True)
    return info


if __name__ == "__main__":
    out = main()
    raise SystemExit(out if isinstance(out, int) else 0)
