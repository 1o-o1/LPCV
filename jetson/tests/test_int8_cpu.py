"""CPU tests of the Q/DQ (INT8) path of build_engines.py and of run_session_int8.sh, with a fake tensorrt module and a
fake course classifier (lab1_trt). No GPU, no TensorRT.

    python -m unittest tests.test_int8_cpu -v      (from jetson/)

The fake parser reads a small JSON "ONNX" file that lists the network's layers; the fake engine inspector
returns layer records shaped like TensorRT 10 DETAILED records (Name, LayerType, Inputs, Outputs, TacticName).
"""
import csv
import json
import os
import re
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import build_engines  # noqa: E402

BUILDS = []   # (onnx path, sorted flag names) per build_serialized_network call


def fake_tensorrt():
    trt = types.ModuleType("tensorrt")
    trt.__version__ = "10.11.0"     # four-part versions look like addresses to the file scan
    trt.LayerType = types.SimpleNamespace(QUANTIZE="QUANTIZE", DEQUANTIZE="DEQUANTIZE")
    trt.BuilderFlag = types.SimpleNamespace(FP16="FP16", INT8="INT8")
    trt.NetworkDefinitionCreationFlag = types.SimpleNamespace(EXPLICIT_BATCH=0)
    trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE="WORKSPACE")
    trt.ProfilingVerbosity = types.SimpleNamespace(DETAILED="DETAILED")
    trt.TensorIOMode = types.SimpleNamespace(INPUT="INPUT", OUTPUT="OUTPUT")
    trt.LayerInformationFormat = types.SimpleNamespace(JSON="JSON")

    class Logger:
        WARNING = 2

        def __init__(self, level):
            pass
    trt.Logger = Logger
    trt.init_libnvinfer_plugins = lambda logger, ns: True

    class Tensor:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    class Layer:
        def __init__(self, kind):
            self.type = kind

    class Network:
        def __init__(self):
            self.layers, self.spec, self.num_inputs, self.num_outputs = [], {}, 1, 1

        @property
        def num_layers(self):
            return len(self.layers)

        def get_layer(self, i):
            return self.layers[i]

        def get_input(self, i):
            return Tensor("input", self.spec["input"])

        def get_output(self, i):
            return Tensor("logits", [1, 45])

    class Parser:
        def __init__(self, network, logger):
            self.network = network
            self.num_errors = 0

        def parse(self, data):
            spec = json.loads(data.decode())
            self.network.spec = spec
            self.network.layers = [Layer(k) for k in spec["network_layers"]]
            return True

    class Config:
        def __init__(self):
            self.flags = set()
            self.profiling_verbosity = None

        def set_memory_pool_limit(self, pool, size):
            pass

        def set_flag(self, flag):
            self.flags.add(flag)

    class Builder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            return Network()

        def create_builder_config(self):
            return Config()

        def build_serialized_network(self, network, config):
            BUILDS.append((network.spec["name"], sorted(config.flags)))
            return json.dumps(network.spec).encode()

    class Inspector:
        def __init__(self, records):
            self.records, self.execution_context = records, None

        def get_layer_information(self, i, fmt):
            return json.dumps(self.records[i])

    class Engine:
        def __init__(self, spec):
            self.spec = spec
            self.num_io_tensors = 2
            self.num_layers = len(spec["engine_layers"])

        def get_tensor_name(self, i):
            return ["input", "logits"][i]

        def get_tensor_mode(self, name):
            return "INPUT" if name == "input" else "OUTPUT"

        def get_tensor_shape(self, name):
            return self.spec["input"] if name == "input" else [1, 45]

        def get_tensor_dtype(self, name):
            return "DataType.FLOAT"

        def create_engine_inspector(self):
            return Inspector(self.spec["engine_layers"])

        def create_execution_context(self):
            return object()

    class Runtime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, data):
            return Engine(json.loads(data.decode()))

    trt.Builder, trt.OnnxParser, trt.Runtime = Builder, Parser, Runtime
    return trt


def fake_classifier():
    """A course classifier that knows FP16 and FP32 only (the pessimistic case for INT8 formats). Like the
    course lab1_trt._precision_from_formats it returns the FIRST output precision it recognises."""
    lab1 = types.ModuleType("lab1_trt")

    def _precision_from_formats(outputs):
        for t in outputs:
            s = str(t.get("Format/Datatype", ""))
            found = ("FP16" if ("Half" in s or "FP16" in s) else "FP32" if ("Float" in s or "FP32" in s)
                     else "UNKNOWN")
            if found != "UNKNOWN":
                return found
        return "UNKNOWN"
    lab1._precision_from_formats = _precision_from_formats
    return lab1


def tensor(fmt, name="t"):
    return {"Name": name, "Dimensions": [1, 197, 192], "Format/Datatype": fmt, "Location": "Device"}


FP16_LAYERS = [
    {"Name": "Reformatting CopyNode for Input Tensor 0 to /patch_embed/proj/Conv", "LayerType": "Reformat",
     "Inputs": [tensor("Row major linear FP32")], "Outputs": [tensor("Channel major FP16 format where channel % 4 == 0")]},
    {"Name": "/patch_embed/proj/Conv", "LayerType": "CaskConvolution", "Inputs": [tensor("Half")],
     "Outputs": [tensor("Half")], "TacticName": "sm80_xmma_fprop_f16"},
    {"Name": "__myl_TranReshAddLayerNorm_myl2_0", "LayerType": "kgen", "Inputs": [tensor("Half")],
     "Outputs": [tensor("Half")]},
    {"Name": "/blocks_0/attn/proj/MatMul_myl2_3", "LayerType": "gemm", "Inputs": [tensor("Half")],
     "Outputs": [tensor("Half")]},
    {"Name": "/head/Gemm", "LayerType": "gemm", "Inputs": [tensor("Half")], "Outputs": [tensor("Float")]},
]
QDQ_LAYERS = [
    {"Name": "input_1_QuantizeLinear", "LayerType": "Scale", "Inputs": [tensor("Row major linear FP32")],
     "Outputs": [tensor("Channel major INT8 format where channel % 32 == 0")]},
    {"Name": "/patch_embed/proj/Conv", "LayerType": "CaskConvolution",
     "Inputs": [tensor("Channel major INT8 format where channel % 32 == 0")],
     "Outputs": [tensor("Channel major FP16 format where channel % 8 == 0")], "TacticName": "sm80_xmma_fprop_i8f16"},
    {"Name": "__myl_QuanTranReshAddLayerNorm_myl2_0", "LayerType": "kgen", "Inputs": [tensor("Half")],
     "Outputs": [tensor("Int8")]},
    {"Name": "/blocks_0/attn/proj/MatMul_myl2_3", "LayerType": "gemm", "Inputs": [tensor("Int8"), tensor("Int8")],
     "Outputs": [tensor("Half")]},
    {"Name": "_gemm_mha_v2_myl2_2", "LayerType": "kgen", "Inputs": [tensor("Int8")], "Outputs": [tensor("Int8")]},
    # residual add + LayerNorm with two outputs: the residual (Half) first, the fused Quantize (Int8) second
    {"Name": "__myl_AddCastMeanSubMulMeanAddSqrtDivMulCastMulAdd_myl2_4", "LayerType": "kgen",
     "Inputs": [tensor("Half"), tensor("Half")], "Outputs": [tensor("Half"), tensor("Int8")]},
    # fc1 MatMul + GELU, a Myelin "fusion" layer as in the board's TensorRT 10.11 report
    {"Name": "__myl_Fc_myl2_5", "LayerType": "fusion", "Inputs": [tensor("Int8")], "Outputs": [tensor("Half")]},
    # a GEMM with one INT8 and one FP16 input: INT8 for "some input", not for "all inputs"
    {"Name": "/blocks_0/mlp/fc2/MatMul_myl2_6", "LayerType": "gemm", "Inputs": [tensor("Int8"), tensor("Half")],
     "Outputs": [tensor("Half")]},
    {"Name": "/head/Gemm", "LayerType": "gemm", "Inputs": [tensor("Int8")], "Outputs": [tensor("Float")]},
]


def write_fake_onnx(folder, stem, network_layers, engine_layers):
    spec = {"name": stem, "input": [1, 3, 224, 224], "network_layers": network_layers, "engine_layers": engine_layers}
    with open(os.path.join(folder, stem + ".onnx"), "w") as f:
        json.dump(spec, f)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class TestBuildEnginesQdq(unittest.TestCase):
    def setUp(self):
        self.saved = {k: sys.modules.get(k) for k in ("tensorrt", "lab1_trt")}
        sys.modules["tensorrt"] = fake_tensorrt()
        sys.modules["lab1_trt"] = fake_classifier()
        BUILDS.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.onnx = os.path.join(self.tmp.name, "onnx")
        self.eng = os.path.join(self.tmp.name, "engines")
        os.makedirs(self.onnx)
        write_fake_onnx(self.onnx, "vit_tiny_r224_seed0_single_r224", ["CONV", "MATMUL"], FP16_LAYERS)
        write_fake_onnx(self.onnx, "vit_tiny_r224_seed0_single_r224_qdq_linattn_p9999",
                        ["QUANTIZE", "DEQUANTIZE", "CONV", "QUANTIZE", "DEQUANTIZE", "MATMUL"], QDQ_LAYERS)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        self.tmp.cleanup()

    def test_fp16_build_unchanged_and_qdq_build_flags(self):
        self.assertEqual(build_engines.main(["--onnx-dir", self.onnx, "--out-dir", self.eng]), 0)
        self.assertEqual(dict(BUILDS), {"vit_tiny_r224_seed0_single_r224": ["FP16"],
                                        "vit_tiny_r224_seed0_single_r224_qdq_linattn_p9999": ["FP16", "INT8"]})
        rows = {r["engine"]: r for r in read_csv(os.path.join(self.eng, "engines.csv"))}
        with open(os.path.join(self.eng, "engines.csv"), newline="") as f:
            self.assertEqual(next(csv.reader(f)), build_engines.ENGINE_COLUMNS)
        fp = rows["vit_tiny_r224_seed0_single_r224"]
        self.assertEqual((fp["n_layers"], fp["n_reformat"], fp["layers_fp16"], fp["layers_fp32"], fp["layers_int8"],
                          fp["layers_unknown"]), ("5", "1", "3", "1", "0", "0"))
        with open(os.path.join(self.eng, "vit_tiny_r224_seed0_single_r224.layers.csv"), newline="") as f:
            self.assertEqual(next(csv.reader(f)), build_engines.LAYER_COLUMNS)    # FP16 layer file as before
        self.assertFalse(os.path.exists(os.path.join(self.eng, "vit_tiny_r224_seed0_single_r224.precision.json")))
        # Q/DQ engine: INT8 outputs are counted although the course classifier does not know "Int8"
        q = rows["vit_tiny_r224_seed0_single_r224_qdq_linattn_p9999"]
        self.assertEqual((q["layers_int8"], q["layers_fp16"], q["layers_fp32"], q["layers_unknown"]),
                         ("3", "5", "1", "0"))
        lay = read_csv(os.path.join(self.eng, "vit_tiny_r224_seed0_single_r224_qdq_linattn_p9999.layers.csv"))
        self.assertEqual(list(lay[0].keys()), build_engines.LAYER_COLUMNS_QDQ)
        by = {r["name"]: r for r in lay}
        self.assertEqual(by["/blocks_0/attn/proj/MatMul_myl2_3"]["input_precision"], "INT8")
        self.assertEqual(by["/blocks_0/attn/proj/MatMul_myl2_3"]["myelin"], "True")
        self.assertEqual(by["/patch_embed/proj/Conv"]["myelin"], "False")
        self.assertEqual(by["/patch_embed/proj/Conv"]["tactic"], "sm80_xmma_fprop_i8f16")
        with open(os.path.join(self.eng, "vit_tiny_r224_seed0_single_r224_qdq_linattn_p9999.precision.json")) as f:
            rep = json.load(f)
        self.assertEqual(rep["builder_flags"], ["FP16", "INT8"])
        self.assertEqual((rep["network_quantize_layers"], rep["network_dequantize_layers"]), (2, 2))
        self.assertEqual(rep["layers_by_output_precision"], {"INT8": 3, "FP16": 5, "FP32": 1})
        self.assertEqual(rep["layers_by_all_output_precisions"], {"INT8": 3, "FP16": 4, "FP16+INT8": 1, "FP32": 1})
        ln = by["__myl_AddCastMeanSubMulMeanAddSqrtDivMulCastMulAdd_myl2_4"]
        self.assertEqual((ln["output_precision"], ln["output_precisions"]), ("FP16", "FP16+INT8"))
        self.assertEqual(rep["myelin_layers"], 6)
        self.assertEqual(rep["layers_with_int8_input"], 6)
        names = [r["name"] for r in rep["gemm_like_layers"]]
        self.assertIn("__myl_Fc_myl2_5", names)                         # the fc1 fusion layer is GEMM-like
        self.assertEqual(len(names), 6)                                 # conv, proj, MHA, fc1, fc2, head
        self.assertEqual(rep["gemm_like_with_int8_input"], 5)           # fc2 has an FP16 input
        self.assertEqual(rep["gemm_like_with_some_int8_input"], 6)
        self.assertIn("not listed", rep["myelin_note"])
        self.assertNotIn(self.tmp.name, json.dumps(rep))               # no absolute paths in the report

    def test_qdq_flag_requires_qdq_layers(self):
        with self.assertRaises(ValueError):
            build_engines.main(["--onnx-dir", self.onnx, "--out-dir", self.eng, "--only", "vit_tiny_r224_seed0_single_r224",
                                "--qdq"])

    def test_refuses_to_overwrite_precision_report(self):
        os.makedirs(self.eng)
        open(os.path.join(self.eng, "vit_tiny_r224_seed0_single_r224_qdq_linattn_p9999.precision.json"), "w").close()
        with self.assertRaises(SystemExit):
            build_engines.main(["--onnx-dir", self.onnx, "--out-dir", self.eng])

    def test_gemm_like_layers_of_real_board_reports(self):
        """The FP16 layer reports from the board: ViT fc1 "fusion" layers count, FastViT pooling does not."""
        expect = {"vit_tiny_r224_seed0_single_r224": 61, "vit_base_teacher_dense_r224": 61, "fastvit_t8_r224_lr2e4_seed0_timm-single_r224": 52}
        for stem, n in expect.items():
            path = os.path.join(HERE, "board_results", "engines", stem + ".layers.csv")
            if not os.path.isfile(path):
                continue
            rows = read_csv(path)
            for r in rows:
                r.update(is_reformat=r["is_reformat"] == "True", input_precision="FP16", tactic="",
                         output_precisions=r["output_precision"], myelin=bool(build_engines.MYELIN.search(r["name"])))
            g = build_engines.qdq_report(stem, rows, ["FP16"], (0, 0))["gemm_like_layers"]
            self.assertEqual(len(g), n, stem)
            if stem != "fastvit_t8_r224_lr2e4_seed0_timm-single_r224":
                self.assertEqual(sum(r["type"] == "fusion" for r in g), 12, stem)   # one fc1 per block

    def test_format_parser(self):
        f = build_engines.format_precision
        self.assertEqual([f("Int8"), f("Channel major INT8 format where channel % 32 == 0"), f("Half"),
                          f("Two wide channel vectorized row major FP16 format"), f("Float"),
                          f("Row major linear FP32"), f("Int32"), f("BFloat16"), f("?")],
                         ["INT8", "INT8", "FP16", "FP16", "FP32", "FP32", "INT32", "BF16", "UNKNOWN"])
        self.assertTrue(build_engines.is_qdq_stem("vit_tiny_r224_seed0_single_r224_qdq_lin_mm"))
        for stem in ("vit_tiny_r224_seed0_single_r224", "vit_base_teacher_dense_r224", "fastvit_t8_r224_lr2e4_seed0_timm-single_r224",
                     "vit_tiny_block_loop_2_4_2_2_exit_seed0_blockloop_r224_d1_h2m4l2t2", "vit_tiny_token_merge_7_seed0_merge_r224_m7s0"):
            self.assertFalse(build_engines.is_qdq_stem(stem), stem)


class TestRunInt8Script(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(HERE, "run_session_int8.sh"), encoding="utf-8", newline="") as f:
            self.text = f.read()

    def test_lf_and_python_files_exist(self):
        self.assertNotIn("\r", self.text)
        course = {"power_window.py", "lab1_trt.py"}
        for py in set(re.findall(r"\b([a-z_0-9]+\.py)\b", self.text)) - course:
            self.assertTrue(os.path.isfile(os.path.join(HERE, py)), py)

    def test_host_launcher(self):
        with open(os.path.join(HERE, "run_all_sessions_int8.sh"), encoding="utf-8", newline="") as f:
            text = f.read()
        self.assertNotIn("\r", text)
        for s in ("RESULTS_DIR=results_int8_s1 bash run_session_int8.sh", "RESULTS_DIR=results_int8_s2 SKIP_EVAL=1",
                  "RESULTS_DIR=results_int8_s3 SKIP_EVAL=1", "setsid nohup bash run_all_sessions_int8.sh"):
            self.assertIn(s, text)

    def test_same_session_conventions(self):
        for s in ('OUT=${RESULTS_DIR:-results_int8}', 'SKIP_EVAL', '--quick', 'echo SESSION_DONE',
                  "printf 'time\\tstep\\trun\\trc\\tseconds\\tnote\\n'", 'LIST=lists/test.txt',
                  'nohost.py bench_chain.py --mode fixed --depth 1', 'eval_resloop.py', '[ $QUICK = 1 ] && return 1'):
            self.assertIn(s, self.text)

    def test_models_and_stems(self):
        stems = dict(re.findall(r"^([A-Z0-9_]+)=([a-z0-9_\-]+_r\d+)\s", self.text, re.M))
        self.assertEqual(stems, {"TEACHER": "vit_base_teacher_dense_r224", "TI224": "vit_tiny_r224_seed0_single_r224",
                                 "TI176": "vit_tiny_r176_seed0_single_r176", "FASTVIT": "fastvit_t8_r224_lr2e4_seed0_timm-single_r224",
                                 "MR176": "vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r176", "MR224": "vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r224"})
        onnx_dir = os.path.join(os.path.dirname(HERE), "results", "onnx")
        for s in stems.values():                       # the FP16 sources exist among the exported files
            if os.path.isdir(onnx_dir):
                self.assertTrue(os.path.isfile(os.path.join(onnx_dir, s + ".onnx")), s)
        models = re.findall(r'^add_model (\S+) "\$(\w+)" "\$(\w+)"$', self.text, re.M)
        self.assertEqual(models, [("vit_base_teacher", "TEACHER", "TEACHER_INT8"), ("vit_tiny_r224", "TI224", "TI224_INT8"),
                                  ("vit_tiny_r176", "TI176", "TI176_INT8"), ("fastvit_t8", "FASTVIT", "FASTVIT_INT8"),
                                  ("vit_tiny_resolution_loop_r176_seed0", "MR176", "MR176_INT8"), ("vit_tiny_resolution_loop_r224_seed0", "MR224", "MR224_INT8")])
        for _, fp, var in models:                      # variants chosen on validation and written in by hand
            if var in ("FASTVIT_INT8", "TI176_INT8"):                  # PTQ of FastViT-T8 collapses on validation: stays empty
                self.assertIn(f"\n{var}=${{{var}:-}}\n", self.text)
            else:
                self.assertIn(f"\n{var}=${{{var}:-${{{fp}}}_qdq_", self.text)
        self.assertNotIn("INT8_CAL", self.text)


if __name__ == "__main__":
    unittest.main()
