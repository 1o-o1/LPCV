"""Build one FP16 TensorRT engine from each ONNX file in a folder, and record what was built.

    python3 build_engines.py --onnx-dir ../exports --out-dir engines

Builder settings are those of the course lab1_trt.py `build --precision fp16`: explicit-batch network, ONNX
parser, 1 GiB workspace, DETAILED profiling verbosity (for the engine inspector), FP16 flag. The fixed
(1,3,224,224) -> (1,10) checks of lab1_trt.py are replaced by a check that every input and output is static.

Per engine it writes <out-dir>/<stem>.engine and <stem>.layers.csv, and appends one row to
<out-dir>/engines.csv. It never overwrites an engine or a layers file.
"""
import argparse
import datetime
import json
import os
import sys

import jcommon

ENGINE_COLUMNS = ["timestamp_utc", "engine", "onnx", "onnx_sha256", "engine_bytes", "engine_mib",
                  "engine_sha256", "inputs_json", "outputs_json", "n_layers", "n_reformat",
                  "layers_fp16", "layers_fp32", "layers_int8", "layers_other", "layers_unknown", "tensorrt"]
LAYER_COLUMNS = ["layer_index", "name", "type", "is_reformat", "output_precision", "outputs_json"]


def precision_of(value):
    """Output datatype of an inspector record. Uses the unchanged course classifier when it is importable."""
    if jcommon.HELPER_DIR not in sys.path:
        sys.path.insert(0, jcommon.HELPER_DIR)
    import lab1_trt
    return lab1_trt._precision_from_formats(value)


def io_table(engine, trt):
    """[(name, mode, shape, dtype)] of every I/O tensor; mode is INPUT or OUTPUT."""
    rows = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = "INPUT" if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else "OUTPUT"
        rows.append((name, mode, [int(d) for d in engine.get_tensor_shape(name)],
                     str(engine.get_tensor_dtype(name)).split(".")[-1]))
    return rows


def inspect_layers(engine, trt):
    """Per-layer name, type and output precision from the engine inspector (as lab1_trt.py `layers`)."""
    inspector = engine.create_engine_inspector()
    context = engine.create_execution_context()   # kept alive during the loop (see lab1_trt.py)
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
                     "outputs_json": json.dumps(outputs, sort_keys=True)})
    return rows


def build_one(trt, logger, onnx_path, engine_path):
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
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"build_serialized_network returned None for {onnx_path}")
    tmp = engine_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(bytes(serialized))
    os.replace(tmp, engine_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--only", nargs="*", help="ONNX stems to build (default: every *.onnx)")
    args = p.parse_args(argv)
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")   # standard plugins (ScatterElements in the token-merge model)
    print(f"TensorRT {trt.__version__}")
    stems = sorted(f[:-5] for f in os.listdir(args.onnx_dir) if f.endswith(".onnx"))
    if args.only:
        stems = [s for s in stems if s in set(args.only)]
    if not stems:
        raise SystemExit(f"no ONNX files to build in {args.onnx_dir}")
    os.makedirs(args.out_dir, exist_ok=True)
    clash = [s for s in stems for ext in (".engine", ".layers.csv")
             if os.path.exists(os.path.join(args.out_dir, s + ext))]
    if clash:
        raise SystemExit(f"ERROR: refusing to overwrite existing engines/layer files for {sorted(set(clash))}")
    for stem in stems:
        onnx_path = os.path.join(args.onnx_dir, stem + ".onnx")
        engine_path = os.path.join(args.out_dir, stem + ".engine")
        print(f"building {onnx_path} -> {engine_path}", flush=True)
        build_one(trt, logger, onnx_path, engine_path)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        io = io_table(engine, trt)
        layers = inspect_layers(engine, trt)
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
            print("  WARNING: some layer precisions could not be parsed; inspect the layers CSV", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
