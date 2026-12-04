"""Build one FP16 TensorRT engine per ONNX file and record size, hashes and per-layer precision.

    python3 build_engines.py --onnx-dir onnx --out-dir engines

The builder settings follow the course helper lab1_trt.py: explicit-batch network, ONNX parser, 1 GiB
workspace, DETAILED profiling verbosity for the engine inspector, FP16 flag. precision_of imports lab1_trt.
The helper folder is LAB1_HELPER_DIR. Every input and output must have a static shape.

For each engine the script writes <out-dir>/<stem>.engine and <out-dir>/<stem>.layers.csv and appends one
row to <out-dir>/engines.csv. It never overwrites an engine or a layers file.

Q/DQ (explicit INT8) ONNX files come from src/quantize_qdq.py. A stem that contains "_qdq_" (or ends in
"_qdq") is built as Q/DQ, and with --qdq every stem is. The network must contain Quantize and Dequantize
layers. The builder sets the INT8 and FP16 flags (weakly typed network, as the FP16 build). The Q/DQ layers
fix where INT8 is used and their scales. Every other layer may run in FP16 (or FP32 where TensorRT finds
that faster), the same freedom as in the FP16 engine of the same model. Other stems build as before.
For a Q/DQ engine the report is written as follows:
  - engines.csv: same columns. Layers are counted by output precision, which is the precision of the FIRST
    output tensor that the course classifier recognises. When it recognises none, it is read from the
    format string itself (Int8, Half, Float). So layers_int8 counts layers that emit an INT8 tensor first
    (for example a LayerNorm with a fused Quantize), not INT8 GEMMs, which have FP16 outputs.
  - <stem>.layers.csv has extra columns: input precisions, tactic, whether the layer is a fused Myelin
    layer, and the precisions of all output tensors. A Myelin layer (name with "__myl" or "_myl<n>_") runs
    a fused subgraph, and the inspector lists only the formats of its inputs and outputs, not the precision
    of the operations inside it.
  - <stem>.precision.json: builder flags, Q/DQ layer counts of the network, counts by output precision,
    the GEMM/convolution layers with their input precisions (all inputs INT8, or some), and the Myelin
    layers. The INT8 share by count and by MACs is the ONNX count in the Q/DQ JSON. This file is a check.
"""
import argparse
import datetime
import json
import os
import re
import sys

import jcommon

ENGINE_COLUMNS = ["timestamp_utc", "engine", "onnx", "onnx_sha256", "engine_bytes", "engine_mib",
                  "engine_sha256", "inputs_json", "outputs_json", "n_layers", "n_reformat",
                  "layers_fp16", "layers_fp32", "layers_int8", "layers_other", "layers_unknown", "tensorrt"]
LAYER_COLUMNS = ["layer_index", "name", "type", "is_reformat", "output_precision", "outputs_json"]
LAYER_COLUMNS_QDQ = LAYER_COLUMNS + ["input_precision", "myelin", "tactic", "inputs_json", "output_precisions"]
MYELIN = re.compile(r"(^__myl|_myl\d*_)")
# Name hints of GEMM-like layers. "__myl_Fc" is the Myelin "fusion" layer that holds a ViT fc1 MatMul with its
# GELU (TensorRT 10.11 on the board, layer type "fusion").
GEMM_HINT = re.compile(r"(?i)(matmul|gemm|conv|mha|^__myl_fc)")
GEMM_TYPES = ("gemm", "caskgemm", "caskgemmconvolution", "caskconvolution", "convolution", "matrixmultiply",
              "fullyconnected")
# Layer types that are never GEMMs although their name may contain "conv" (for example a FastViT
# "/final_conv/se/ReduceMean" pooling layer or a GELU "PointWiseV2" layer of a conv block).
NOT_GEMM_TYPES = ("pool", "pointwise", "reduce", "scale", "shuffle", "softmax", "elementwise", "activation")


def precision_of(value):
    """Output datatype of an inspector record, classified by the course helper lab1_trt."""
    if jcommon.HELPER_DIR not in sys.path:
        sys.path.insert(0, jcommon.HELPER_DIR)
    import lab1_trt
    return lab1_trt._precision_from_formats(value)


def is_qdq_stem(stem):
    """Q/DQ ONNX files from src/quantize_qdq.py are named <source>_qdq_<preset>_<calibration>."""
    return "_qdq_" in stem or stem.endswith("_qdq")


def format_precision(fmt):
    """Precision named in one inspector "Format/Datatype" string (e.g. "Int8", "Half",
    "Channel major INT8 format where channel % 32 == 0", "Row major linear FP32")."""
    s = str(fmt).lower()
    for key, name in (("int8", "INT8"), ("fp8", "FP8"), ("bf16", "BF16"), ("bfloat", "BF16"), ("fp16", "FP16"),
                      ("half", "FP16"), ("int32", "INT32"), ("int64", "INT64"), ("bool", "BOOL"),
                      ("fp32", "FP32"), ("float", "FP32")):
        if key in s:
            return name
    return "UNKNOWN"


def tensors_precision(tensors):
    """One precision for a list of inspector tensors, "A+B" when they differ, "" when there are none."""
    if not isinstance(tensors, list):
        return "UNKNOWN"
    found = sorted({format_precision(t.get("Format/Datatype", "")) if isinstance(t, dict) else "UNKNOWN"
                    for t in tensors})
    return "+".join(found)


def qdq_layer_fields(row):
    """Extra fields of a Q/DQ engine layer: input precisions, Myelin flag, tactic, inputs, and the precisions
    of ALL output tensors (output_precision holds only the first recognised one, as the course classifier)."""
    info = row["info"]
    inputs = info.get("Inputs", info.get("inputs", []))
    return {"input_precision": tensors_precision(inputs),
            "myelin": bool(MYELIN.search(row["name"])),
            "tactic": str(info.get("TacticName", info.get("Tactic", ""))),
            "inputs_json": json.dumps(inputs, sort_keys=True),
            "output_precisions": tensors_precision(info.get("Outputs", info.get("outputs", [])))}


def qdq_report(stem, layers, flags, network_qdq):
    """Summary of a Q/DQ engine for <stem>.precision.json (rows already carry the extra fields)."""
    real = [r for r in layers if not r["is_reformat"]]
    by_out, by_all_out = {}, {}
    for r in real:
        by_out[r["output_precision"]] = by_out.get(r["output_precision"], 0) + 1
        by_all_out[r["output_precisions"]] = by_all_out.get(r["output_precisions"], 0) + 1
    compute = [r for r in real if r["type"].lower() in GEMM_TYPES
               or (GEMM_HINT.search(r["name"]) and "Quantize" not in r["name"]
                   and not any(k in r["type"].lower() for k in NOT_GEMM_TYPES))]
    myelin = [r for r in real if r["myelin"]]
    all_int8 = lambda r: r["input_precision"] == "INT8"                     # every input tensor is INT8
    some_int8 = lambda r: "INT8" in r["input_precision"].split("+")         # at least one input is INT8
    return {
        "engine": stem, "builder_flags": flags, "network_typing": "weak (precision flags)",
        "network_quantize_layers": network_qdq[0], "network_dequantize_layers": network_qdq[1],
        "n_layers": len(layers), "n_reformat": len(layers) - len(real),
        "layers_by_output_precision": by_out,
        "layers_by_all_output_precisions": by_all_out,
        "layers_with_int8_input": sum(some_int8(r) for r in real),
        "gemm_like_layers": [{"name": r["name"], "type": r["type"], "input_precision": r["input_precision"],
                              "output_precision": r["output_precision"],
                              "output_precisions": r["output_precisions"], "myelin": r["myelin"],
                              "tactic": r["tactic"]} for r in compute],
        "gemm_like_with_int8_input": sum(all_int8(r) for r in compute),
        "gemm_like_with_some_int8_input": sum(some_int8(r) for r in compute),
        "myelin_layers": len(myelin),
        "myelin_note": "Myelin layers run a fused subgraph; the inspector lists only the formats of their input "
                       "and output tensors, so the precision of the operations inside them is not listed. Count "
                       "INT8 coverage from the Q/DQ ONNX (quantize_qdq.py JSON) and use this report as a check.",
        "gemm_like_note": "engine layers, not ONNX GEMMs: one '_gemm_mha_v2' layer holds both attention matrix "
                          "products of a block and one '__myl_Fc' fusion layer holds an fc1 MatMul with its "
                          "GELU, so the count differs from the ONNX count. gemm_like_with_int8_input counts "
                          "layers whose input tensors are all INT8; gemm_like_with_some_int8_input counts layers "
                          "with at least one INT8 input",
        "counting_rule": "layers_by_output_precision (and engines.csv layers_*) uses the precision of the FIRST "
                         "output tensor the course classifier recognises (or the format string when it "
                         "recognises none), so it counts layers that emit an INT8 tensor first, for example a "
                         "LayerNorm with a fused Quantize; INT8 GEMMs with FP16 outputs count as FP16. "
                         "layers_by_all_output_precisions lists every output precision ('FP16+INT8'). Reformat "
                         "layers excluded"}


def io_table(engine, trt):
    """[(name, mode, shape, dtype)] of every I/O tensor. mode is INPUT or OUTPUT."""
    rows = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = "INPUT" if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else "OUTPUT"
        rows.append((name, mode, [int(d) for d in engine.get_tensor_shape(name)],
                     str(engine.get_tensor_dtype(name)).split(".")[-1]))
    return rows


def inspect_layers(engine, trt):
    """Per-layer name, type and output precision from the engine inspector."""
    inspector = engine.create_engine_inspector()
    context = engine.create_execution_context()   # this object must stay alive while the inspector is used
    inspector.execution_context = context
    rows = []
    for i in range(engine.num_layers):
        raw = inspector.get_layer_information(i, trt.LayerInformationFormat.JSON)
        try:
            info = json.loads(raw)
        except Exception:
            info = {"raw": raw}
        name = str(info.get("Name", info.get("name", f"layer_{i}")))
        ltype = str(info.get("LayerType", info.get("Type", info.get("type", "UNKNOWN"))))
        outputs = info.get("Outputs", info.get("outputs", []))
        rows.append({"layer_index": i, "name": name, "type": ltype,
                     "is_reformat": "REFORMAT" in name.upper() or "REFORMAT" in ltype.upper(),
                     "output_precision": precision_of(outputs),
                     "outputs_json": json.dumps(outputs, sort_keys=True), "info": info})
    return rows


def network_qdq_layers(network, trt):
    """(number of Quantize layers, number of Dequantize layers) of a parsed network."""
    kinds = [network.get_layer(i).type for i in range(network.num_layers)]
    return (sum(k == trt.LayerType.QUANTIZE for k in kinds), sum(k == trt.LayerType.DEQUANTIZE for k in kinds))


def build_one(trt, logger, onnx_path, engine_path, qdq=False):
    """Build and write one engine. Returns {"flags": [...], "network_qdq": (n_quantize, n_dequantize)}."""
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT failed to parse {onnx_path}:\n{errors}")
    tensors = [network.get_input(i) for i in range(network.num_inputs)] + \
              [network.get_output(i) for i in range(network.num_outputs)]
    for t in tensors:
        if any(int(d) < 0 for d in t.shape):
            raise ValueError(f"{onnx_path}: tensor {t.name} has a dynamic shape {tuple(t.shape)}")
    n_qdq = network_qdq_layers(network, trt)
    if qdq and min(n_qdq) == 0:
        raise ValueError(f"{onnx_path}: built as Q/DQ but the network has {n_qdq[0]} Quantize and {n_qdq[1]} "
                         "Dequantize layers")
    if not qdq and sum(n_qdq):
        print(f"  WARNING: {onnx_path} has {n_qdq[0]} Quantize / {n_qdq[1]} Dequantize layers but is built "
              "without the INT8 flag; name it *_qdq_* or pass --qdq", file=sys.stderr)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.FP16)
    flags = ["FP16"]
    if qdq:
        config.set_flag(trt.BuilderFlag.INT8)   # explicit quantisation: scales come from the Q/DQ layers
        flags.append("INT8")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"build_serialized_network returned None for {onnx_path}")
    tmp = engine_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(bytes(serialized))
    os.replace(tmp, engine_path)
    return {"flags": flags, "network_qdq": n_qdq}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx-dir", required=True, help="folder with the <stem>.onnx files")
    p.add_argument("--out-dir", required=True, help="folder for the engines, the layer files and engines.csv")
    p.add_argument("--only", nargs="*", help="ONNX stems to build (default: every *.onnx)")
    p.add_argument("--qdq", action="store_true",
                   help="build every selected file as a Q/DQ (explicit INT8) network. Without it only stems "
                        "with _qdq_ in the name are")
    args = p.parse_args(argv)
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")   # standard plugins. The token-merge model needs ScatterElements.
    print(f"TensorRT {trt.__version__}")
    stems = sorted(f[:-5] for f in os.listdir(args.onnx_dir) if f.endswith(".onnx"))
    if args.only:
        stems = [s for s in stems if s in set(args.only)]
    if not stems:
        raise SystemExit(f"no ONNX files to build in {args.onnx_dir}")
    os.makedirs(args.out_dir, exist_ok=True)
    qdq_of = {s: args.qdq or is_qdq_stem(s) for s in stems}
    clash = [s for s in stems for ext in (".engine", ".layers.csv") + ((".precision.json",) if qdq_of[s] else ())
             if os.path.exists(os.path.join(args.out_dir, s + ext))]
    if clash:
        raise SystemExit(f"ERROR: refusing to overwrite existing engines/layer files for {sorted(set(clash))}")
    for stem in stems:
        onnx_path = os.path.join(args.onnx_dir, stem + ".onnx")
        engine_path = os.path.join(args.out_dir, stem + ".engine")
        qdq = qdq_of[stem]
        print(f"building {onnx_path} -> {engine_path}" + ("  [Q/DQ: INT8 + FP16 flags]" if qdq else ""),
              flush=True)
        built = build_one(trt, logger, onnx_path, engine_path, qdq=qdq)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        io = io_table(engine, trt)
        layers = inspect_layers(engine, trt)
        if qdq:
            for r in layers:
                if r["output_precision"] not in ("FP16", "FP32", "INT8"):   # classifier did not recognise it
                    parsed = tensors_precision(r["info"].get("Outputs", r["info"].get("outputs", [])))
                    r["output_precision"] = parsed if parsed else r["output_precision"]
                r.update(qdq_layer_fields(r))
            jcommon.write_new_csv(os.path.join(args.out_dir, stem + ".layers.csv"), LAYER_COLUMNS_QDQ,
                                  [[r[c] for c in LAYER_COLUMNS_QDQ] for r in layers])
        else:
            jcommon.write_new_csv(os.path.join(args.out_dir, stem + ".layers.csv"), LAYER_COLUMNS,
                                  [[r[c] for c in LAYER_COLUMNS] for r in layers])
        real = [r for r in layers if not r["is_reformat"]]
        count = {k: sum(r["output_precision"] == k for r in real) for k in ("FP16", "FP32", "INT8", "UNKNOWN")}
        size = os.path.getsize(engine_path)
        row = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "engine": stem, "onnx": onnx_path, "onnx_sha256": jcommon.sha256_of(onnx_path),
               "engine_bytes": size, "engine_mib": round(size / 2**20, 4),
               "engine_sha256": jcommon.sha256_of(engine_path),
               "inputs_json": json.dumps([r[:1] + r[2:] for r in io if r[1] == "INPUT"]),
               "outputs_json": json.dumps([r[:1] + r[2:] for r in io if r[1] == "OUTPUT"]),
               "n_layers": len(layers), "n_reformat": len(layers) - len(real),
               "layers_fp16": count["FP16"], "layers_fp32": count["FP32"], "layers_int8": count["INT8"],
               "layers_other": len(real) - sum(count.values()), "layers_unknown": count["UNKNOWN"],
               "tensorrt": trt.__version__}
        jcommon.append_csv_row(os.path.join(args.out_dir, "engines.csv"), ENGINE_COLUMNS, row)
        for name, mode, shape, dtype in io:
            print(f"  {mode:6s} {name}: {shape} {dtype}")
        print(f"  {size / 2**20:.3f} MiB sha256 {row['engine_sha256']}  layers {len(layers)} "
              f"(reformat {row['n_reformat']}) FP16 {count['FP16']} FP32 {count['FP32']} "
              f"unknown {count['UNKNOWN']}", flush=True)
        if count["UNKNOWN"]:
            print("  WARNING: some layer precisions could not be parsed. Inspect the layers CSV.", file=sys.stderr)
        if qdq:
            rep = qdq_report(stem, layers, built["flags"], built["network_qdq"])
            rep.update({"onnx": os.path.basename(onnx_path), "onnx_sha256": row["onnx_sha256"],
                        "engine_sha256": row["engine_sha256"], "tensorrt": trt.__version__})
            with open(os.path.join(args.out_dir, stem + ".precision.json"), "x", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
            g = rep["gemm_like_layers"]
            print(f"  Q/DQ: network Q {rep['network_quantize_layers']} DQ {rep['network_dequantize_layers']}; "
                  f"layers with an INT8 first output {count['INT8']}; layers with INT8 input "
                  f"{rep['layers_with_int8_input']}; engine GEMM/conv layers with all inputs INT8 "
                  f"{rep['gemm_like_with_int8_input']}/{len(g)} (some input INT8 "
                  f"{rep['gemm_like_with_some_int8_input']}); Myelin layers {rep['myelin_layers']} (internal "
                  "precision not listed). The INT8 share is the ONNX count in the Q/DQ JSON.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
