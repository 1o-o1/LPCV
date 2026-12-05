"""CPU tests of the two-resolution exit chain scripts and of the session script text, with a fake engine. No
TensorRT and no GPU are needed.

Run from jetson/:

    python -m unittest discover -s tests -v
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # hide the GPU from torch
os.environ["JETSON_TEST_ALLOW_CPU"] = "1"        # read by bench_chain at import
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import bench_chain  # noqa: E402
import bench_resloop  # noqa: E402
import eval_resloop  # noqa: E402
import jcommon  # noqa: E402
import resloop  # noqa: E402
import session_state  # noqa: E402
import trt_chain  # noqa: E402

bench_chain.SETTLE_S = 0.0
TINY = {"idle_s": 0.05, "warmup_s": 0.05, "timed_runs": 20, "busy_s": 0.1}
PROJECT = os.path.dirname(HERE)
ONNX_DIR = os.path.join(PROJECT, "results", "onnx")
LOOP_CSV = os.path.join(PROJECT, "results", "vit_tiny_resolution_exit", "vit_tiny_resolution_exit_chains.csv")
CALLS = []                                       # (role, image id, input shape, input tensor)
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def write_meta(d, stem, res, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    meta = {"file": stem + ".onnx", "resolution": res, "input_shapes": [[1, 3, res, res]],
            "input_names": ["input"], "output_names": ["logits"],
            "preprocessing": {"color": "RGB", "layout": "NCHW", "resize": f"whole image to {res}x{res}, bicubic",
                              "scale": "pixel / 255", "mean": list(mean), "std": list(std),
                              "formula": "(pixel / 255 - mean) / std"}}
    with open(os.path.join(d, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return meta


def image_id(x, meta):
    """Image i is a solid colour with red = 10 i. Returns i by inverting the JSON normalisation of the red channel."""
    m, s = meta["preprocessing"]["mean"][0], meta["preprocessing"]["std"][0]
    return int(round((float(x[0, 0, 0, 0]) * s + m) * 255 / 10))


class FakeEngine:
    """Input 1x3xRxR (R from the export JSON), output logits 1x3. The low engine is confident (class id % 3)
    for ids in confident_low and uniform otherwise. The high engine is always confident."""
    confident_low = set()

    def __init__(self, path, onnx_dir):
        self.path, self.meta = path, resloop.load_meta(onnx_dir, path)
        r = self.meta["resolution"]
        self.role = "low" if r < 224 else "high"
        self.inputs = [("input", (1, 3, r, r), torch.float32)]
        self.outputs = [("logits", (1, 3), torch.float32)]

    def __call__(self, feeds):
        x = feeds["input"]
        if tuple(x.shape) != self.inputs[0][1] or x.dtype != torch.float32:      # as TrtEngine
            raise ValueError(f"{self.path}: got {tuple(x.shape)} {x.dtype}")
        img = image_id(x, self.meta)
        CALLS.append((self.role, img, tuple(x.shape), x.clone()))
        logits = torch.zeros(1, 3)
        if self.role == "high" or img in FakeEngine.confident_low:
            logits[0, img % 3] = 10.0
        return {"logits": logits}


class FakePowerWindow:
    next_mw = []

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.duration_s = time.perf_counter() - self.t0
        self.mean_mw = FakePowerWindow.next_mw.pop(0)
        self.n_samples = 5
        self.samples = ["GR3D_FREQ 0% VDD_IN 5000mW"] * 5
        return False

    def append_to(self, path, label):
        with open(path, "a") as f:
            f.write(f"# {label}\n")


class Base(unittest.TestCase):
    N = 10

    def setUp(self):
        CALLS.clear()
        FakeEngine.confident_low = set()
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.onnx = os.path.join(self.d, "onnx")
        os.makedirs(self.onnx)
        # Low pass: mean and std 0.5 at 192. The 224 pass has a different mean and std, so the tests detect
        # a tensor that was made with the JSON of the other engine.
        self.meta_low = write_meta(self.onnx, "m_r192", 192)
        self.meta_high = write_meta(self.onnx, "m_r224", 224, *IMAGENET)
        self.low = self.engine_file("m_r192")
        self.high = self.engine_file("m_r224")
        self.root = os.path.join(self.d, "data")
        os.makedirs(os.path.join(self.root, "test", "c"))
        self.list = os.path.join(self.d, "list.txt")
        with open(self.list, "w") as f:
            for i in range(self.N):
                rel = f"test/c/img{i}.png"
                Image.new("RGB", (256, 256), (10 * i, 40, 200)).save(os.path.join(self.root, rel))
                f.write(f"{rel}\t{i % 3}\n")
        self.log = os.path.join(self.d, "power.log")
        with open(self.log, "w") as f:
            f.write("GR3D_FREQ 0% VDD_IN 5000mW\n")
        os.environ["LPCV_POWER_MODE"] = "15W"

    def tearDown(self):
        self.tmp.cleanup()

    def engine_file(self, stem):
        path = os.path.join(self.d, stem + ".engine")
        with open(path, "w") as f:
            f.write(f"fake engine {stem}")
        return path

    def factory(self, path):
        return FakeEngine(path, self.onnx)

    def bench_fixed(self, engine, name, mw):
        FakePowerWindow.next_mw = list(mw)
        load = lambda paths, carry="tokens", logits="logits": trt_chain.Chain(  # noqa: E731
            [self.factory(p) for p in paths], carry, logits)
        return bench_chain.main(["--mode", "fixed", "--depth", "1", "--name", name, "--engines", engine,
                                 "--out-dir", self.d], load=load, power=(FakePowerWindow, self.log, "fake"),
                                durations=TINY)

    def bench_loop(self, threshold, mw, name="rl"):
        FakePowerWindow.next_mw = list(mw)
        return bench_resloop.main(["--name", name, "--threshold", str(threshold), "--low", self.low,
                                   "--high", self.high, "--list", self.list, "--root", self.root,
                                   "--onnx-dir", self.onnx, "--n-images", str(self.N), "--out-dir", self.d],
                                  engine_factory=self.factory, power=(FakePowerWindow, self.log, "fake"),
                                  durations=TINY)

    def rows(self):
        with open(os.path.join(self.d, "efficiency_chain.csv")) as f:
            return {r["run_id"]: r for r in csv.DictReader(f)}


class TestExitRule(Base):
    def test_inclusive_at_threshold(self):
        class Half(FakeEngine):
            def __call__(self, feeds):
                CALLS.append((self.role, -1, tuple(feeds["input"].shape), None))
                return {"logits": torch.tensor([[0.0, 0.0, -1e9]])}   # max softmax exactly 0.5
        loop = resloop.ResLoop([Half(self.low, self.onnx), Half(self.high, self.onnx)],
                               [self.meta_low, self.meta_high])
        xs = (torch.zeros(1, 3, 192, 192), torch.zeros(1, 3, 224, 224))
        self.assertEqual(resloop.max_softmax(torch.tensor([[0.0, 0.0, -1e9]])), 0.5)
        self.assertEqual(loop.run_adaptive(xs, 0.5)[1], 1)                 # == threshold -> exits
        self.assertEqual([c[0] for c in CALLS], ["low"])
        CALLS.clear()
        self.assertEqual(loop.run_adaptive(xs, 0.5000001)[1], 2)           # slightly above -> 224 pass
        self.assertEqual([c[0] for c in CALLS], ["low", "high"])

    def test_validation(self):
        a, b = self.factory(self.low), self.factory(self.high)
        with self.assertRaises(ValueError):                                # same object twice
            resloop.ResLoop([a, a], [self.meta_low, self.meta_low])
        with self.assertRaises(ValueError):                                # engine shape != JSON resolution
            resloop.ResLoop([a, b], [self.meta_high, self.meta_high])
        with self.assertRaises(ValueError):                                # high resolution first
            resloop.ResLoop([b, a], [self.meta_high, self.meta_low])
        b2 = self.factory(self.high)
        with self.assertRaises(ValueError):                                # same resolution, no depths
            resloop.ResLoop([b, b2], [self.meta_high, self.meta_high])
        shallow, deep = dict(self.meta_high, depth=6), dict(self.meta_high, depth=12)
        resloop.ResLoop([b, b2], [shallow, deep])                          # depth cascade: fewer blocks first
        with self.assertRaises(ValueError):                                # deeper engine first
            resloop.ResLoop([b, b2], [deep, shallow])
        write_meta(self.onnx, "bad", 160)
        e = self.engine_file("bad")
        rc = bench_resloop.main(["--name", "x", "--threshold", "0.5", "--low", self.low, "--high", e, "--list",
                                 self.list, "--onnx-dir", self.onnx], engine_factory=self.factory)
        self.assertEqual(rc, 2)                                            # --high must be the 224 engine


class TestEvalLoop(Base):
    def test_224_engine_only_for_non_exited_and_gets_its_own_tensor(self):
        FakeEngine.confident_low = {0, 2, 5, 7}
        out = os.path.join(self.d, "eval")
        rc = eval_resloop.main(["--name", "rl", "--threshold", "0.39", "--engines", self.low, self.high,
                                "--list", self.list, "--root", self.root, "--onnx-dir", self.onnx,
                                "--out", out], engine_factory=self.factory)
        self.assertEqual(rc, 0)
        low = [c for c in CALLS if c[0] == "low"]
        high = [c for c in CALLS if c[0] == "high"]
        self.assertEqual([c[1] for c in low], list(range(self.N)))         # every image once, in order
        self.assertEqual([c[1] for c in high], [i for i in range(self.N) if i not in FakeEngine.confident_low])
        self.assertTrue(all(c[2] == (1, 3, 192, 192) for c in low))
        self.assertTrue(all(c[2] == (1, 3, 224, 224) for c in high))
        for role, img, _, x in high:                                       # the 224 tensor of the same image
            with Image.open(os.path.join(self.root, f"test/c/img{img}.png")) as im:
                want = resloop.preprocess_pil(im, self.meta_high)
            self.assertTrue(torch.equal(x, want))
        with open(os.path.join(out, "rl_t0.39.json")) as f:
            s = json.load(f)
        self.assertEqual(s["n_images"], self.N)
        self.assertEqual(s["exit_counts"], [4, 6])
        self.assertEqual(s["correct"], self.N)                             # low-confident and 224 both right
        self.assertEqual(s["resolutions"], [192, 224])
        with open(os.path.join(out, "rl_t0.39.csv")) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["path"] for r in rows}), self.N)
        self.assertEqual(rc, 0)
        self.assertEqual(eval_resloop.main(["--name", "rl", "--threshold", "0.39", "--engines", self.low,
                                            self.high, "--list", self.list, "--root", self.root, "--onnx-dir",
                                            self.onnx, "--out", out], engine_factory=self.factory), 3)

    def test_single_engine(self):
        out = os.path.join(self.d, "eval")
        rc = eval_resloop.main(["--name", "ti", "--threshold", "1", "--engines", self.high, "--list", self.list,
                                "--root", self.root, "--onnx-dir", self.onnx, "--out", out],
                               engine_factory=self.factory)
        self.assertEqual(rc, 0)
        with open(os.path.join(out, "ti_t1.json")) as f:
            s = json.load(f)
        self.assertEqual((s["exit_counts"], s["correct"]), ([self.N], self.N))
        self.assertEqual({c[2] for c in CALLS}, {(1, 3, 224, 224)})


class TestPreprocess(Base):
    def test_matches_torchvision_and_json(self):
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
        for meta in (self.meta_low, self.meta_high):
            r, pp = meta["resolution"], meta["preprocessing"]
            tv = transforms.Compose([transforms.Resize((r, r), interpolation=InterpolationMode.BICUBIC),
                                     transforms.ToTensor(), transforms.Normalize(pp["mean"], pp["std"])])
            want = tv(img).unsqueeze(0)
            got = resloop.preprocess_pil(img, meta)
            self.assertEqual(tuple(got.shape), (1, 3, r, r))
            self.assertLess(float((got - want).abs().max()), 1e-5)
        red = Image.new("RGB", (256, 256), (255, 0, 0))
        x_low = resloop.preprocess_pil(red, self.meta_low)
        x_high = resloop.preprocess_pil(red, self.meta_high)
        self.assertAlmostEqual(float(x_low[0, 0].mean()), 1.0, places=5)              # (1 - 0.5) / 0.5
        self.assertAlmostEqual(float(x_high[0, 0].mean()), (1 - 0.485) / 0.229, places=4)
        self.assertAlmostEqual(float(x_high[0, 1].mean()), (0 - 0.456) / 0.224, places=4)

    def test_real_export_jsons_load(self):
        stems = [f[:-5] for f in os.listdir(ONNX_DIR) if f.endswith(".json") and
                 os.path.exists(os.path.join(ONNX_DIR, f[:-5] + ".onnx"))]
        self.assertGreaterEqual(len(stems), 12)
        for s in stems:
            m = resloop.load_meta(ONNX_DIR, s + ".engine")
            self.assertEqual(m["preprocessing"]["mean"], [0.5, 0.5, 0.5], s)


class TestBenchLoop(Base):
    def test_stream_each_image_once_and_expected_energy(self):
        FakeEngine.confident_low = {0, 2, 5, 7, 9}
        self.assertEqual(self.bench_fixed(self.low, "m_r192", [1000.0, 1200.0]), 0)
        self.assertEqual(self.bench_fixed(self.high, "m_r224", [1000.0, 1300.0]), 0)
        CALLS.clear()
        self.assertEqual(self.bench_loop(0.39, [1000.0, 1250.0]), 0)
        with open(os.path.join(self.d, "latency_raw", "rl_stream-t0.39_final.csv")) as f:
            raw = list(csv.DictReader(f))
        self.assertEqual(len(raw), self.N)
        self.assertEqual(sorted(r["path"] for r in raw), sorted(f"test/c/img{i}.png" for i in range(self.N)))
        self.assertEqual([int(r["exit_depth"]) for r in raw],
                         [1 if i in FakeEngine.confident_low else 2 for i in range(self.N)])
        rows = self.rows()
        s = rows["rl_stream-t0.39_final"]
        p = json.loads(s["exit_fractions"])
        self.assertEqual(p, [0.5, 0.5])
        self.assertEqual(int(s["correct"]), self.N)
        self.assertEqual(int(s["n_engines"]), 2)
        e_low = float(rows["m_r192_fixed-d1_final"]["energy_mj"])
        e_high = float(rows["m_r224_fixed-d1_final"]["energy_mj"])
        self.assertEqual(json.loads(s["fixed_energies_mj"]), [e_low, e_low + e_high])
        self.assertAlmostEqual(float(s["expected_energy_mj"]), e_low + 0.5 * e_high, places=5)
        self.assertEqual(set(json.loads(s["lat_by_depth"])), {"1", "2"})
        # resume and refusal
        self.assertEqual(session_state.run_id("stream", "rl", "0.39", "final"), "rl_stream-t0.39_final")
        self.assertEqual(session_state.run_id("fixed", "m_r192", "final"), "m_r192_fixed-d1_final")
        self.assertEqual(session_state.has_run(self.d, "rl_stream-t0.39_final"), 0)
        self.assertEqual(session_state.has_run(self.d, "m_r192_fixed-d1_final"), 0)
        self.assertEqual(session_state.has_run(self.d, "rl_stream-t0.58_final"), 1)
        self.assertEqual(self.bench_loop(0.39, [1.0, 2.0]), 3)

    def test_expected_energy_formula(self):
        # p1 = 0.75: 0.75 * 2 + 0.25 * (2 + 3) = 2.75 = 2 + 0.25 * 3
        self.assertAlmostEqual(resloop.expected_energy(0.75, 2.0, 3.0), 2.75)
        self.assertEqual(resloop.path_energies(2.0, None), [2.0, None])
        self.assertAlmostEqual(resloop.expected_energy(1.0, 2.0, None), 2.0)    # no image needs E_high
        with self.assertRaises(ValueError):
            resloop.expected_energy(0.5, 2.0, None)

    def test_missing_fixed_row_gives_no_expected(self):
        FakeEngine.confident_low = {0}
        self.assertEqual(self.bench_fixed(self.low, "m_r192", [1000.0, 1200.0]), 0)
        self.assertEqual(self.bench_loop(0.39, [1000.0, 1250.0]), 0)
        s = self.rows()["rl_stream-t0.39_final"]
        self.assertEqual(s["expected_energy_mj"], "")

    def test_interrupted_run_detected(self):
        os.makedirs(os.path.join(self.d, "latency_raw"))
        open(os.path.join(self.d, "latency_raw", "x_fixed-d1_final.csv"), "w").close()
        self.assertEqual(session_state.has_run(self.d, "x_fixed-d1_final"), 2)

    def test_refusals_unchanged(self):
        with open(self.log, "w") as f:
            f.write("GR3D_FREQ 30% VDD_IN 5000mW\n")
        self.assertEqual(self.bench_loop(0.39, [1.0, 2.0]), 4)
        os.environ["LPCV_POWER_MODE"] = "7W"
        self.assertEqual(self.bench_loop(0.39, [1.0, 2.0]), 2)


class TestSessionScript(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(HERE, "run_session.sh"), encoding="utf-8", newline="") as f:
            self.text = f.read()

    def test_lf_and_python_files_exist(self):
        self.assertNotIn("\r", self.text)
        course = {"power_window.py", "lab1_trt.py"}                       # course helpers, on the board only
        for py in set(re.findall(r"\b([a-z_0-9]+\.py)\b", self.text)) - course:
            self.assertTrue(os.path.isfile(os.path.join(HERE, py)), py)

    def test_stems_have_onnx_and_json(self):
        stems = dict(re.findall(r"^([A-Z0-9_]+)=([a-z0-9_\-]+_r\d+(?:_m\d+s\d+)?)$", self.text, re.M))
        self.assertEqual(len(stems), 12)
        for var, stem in stems.items():
            for ext in (".onnx", ".json"):
                self.assertTrue(os.path.isfile(os.path.join(ONNX_DIR, stem + ext)), stem + ext)
        used = set(re.findall(r"\$(TI_LOOP_\d+|TEACHER|TI224(?:_E20)?|TI176|FASTVIT|S224|EFFV2|MERGE)\b", self.text))
        self.assertEqual(used - set(stems), set())
        all_stems = re.search(r'^ALL_STEMS="([^"]+)"', self.text, re.M).group(1).split()
        self.assertEqual(sorted(a.lstrip("$") for a in all_stems), sorted(stems))   # every ONNX is built

    def test_lists_exist(self):
        for lst in set(re.findall(r"\b(lists/[a-z_]+\.txt)\b", self.text)):
            self.assertTrue(os.path.isfile(os.path.join(HERE, lst)), lst)
        self.assertEqual(len(jcommon.read_list(os.path.join(HERE, "lists", "test.txt"))), 6300)

    def test_run_order_and_thresholds(self):
        fixed = re.findall(r"^bench_fixed (\w+)\s+\$(\w+)$", self.text, re.M)
        self.assertEqual([n for n, _ in fixed], ["vit_base_teacher", "vit_tiny_r224", "vit_tiny_160_176_192_224_r192", "vit_tiny_160_176_192_224_r224", "vit_tiny_r176",
                                                 "fastvit_t8_r224", "vit_small_r224", "vit_tiny_160_176_192_224_r160", "vit_tiny_160_176_192_224_r176", "efficientformerv2_s1_r224",
                                                 "vit_tiny_token_merge_7"])
        self.assertRegex(self.text, r"bench_fixed vit_base_teacher \$TEACHER drift\n")
        with open(LOOP_CSV, newline="") as f:
            seed0 = {r["chain"]: r["threshold"] for r in csv.DictReader(f) if r["seed"] == "0"}
        self.assertEqual(re.search(r"^TH_192=(\S+)$", self.text, re.M).group(1), seed0["192/224"])
        self.assertEqual(re.search(r"^TH_176=(\S+)$", self.text, re.M).group(1), seed0["176/224"])
        steps = [self.text.index(s) for s in ("##### step 1", "##### step 2", "##### step 3", "##### step 4",
                                              "##### step 5")]
        self.assertEqual(steps, sorted(steps))

    def test_no_hosts_or_addresses(self):
        for name in os.listdir(HERE):
            p = os.path.join(HERE, name)
            if os.path.isfile(p) and name.endswith((".py", ".sh", ".md", ".txt", ".json")) and name != "test.txt":
                with open(p, encoding="utf-8") as f:
                    t = f.read()
                self.assertIsNone(re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", t), name)
                self.assertIsNone(re.search(r"[\w.]+@[\w-]+\.\w+", t), name)

    def test_bash_syntax(self):
        bash = shutil.which("bash") if os.name != "nt" else r"C:\Program Files\Git\bin\bash.exe"
        if not bash or not os.path.isfile(bash):
            self.skipTest("no bash")
        r = subprocess.run([bash, "-n", os.path.join(HERE, "run_session.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
