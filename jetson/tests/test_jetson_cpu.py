"""CPU tests of bench_chain, eval_chain and trt_chain with a fake engine and a fake power window. No TensorRT
and no GPU are needed.

Run from the repository root:

    python -m unittest discover -s jetson/tests -v
"""
import csv
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # hide the GPU from torch
os.environ["JETSON_TEST_ALLOW_CPU"] = "1"        # read by bench_chain at import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

import bench_chain  # noqa: E402
import build_engines  # noqa: E402,F401
import eval_chain  # noqa: E402
import jcommon  # noqa: E402
import trt_chain  # noqa: E402

bench_chain.SETTLE_S = 0.0
TINY = {"idle_s": 0.05, "warmup_s": 0.05, "timed_runs": 20, "busy_s": 0.1}
CALLS = []   # (engine index, image id) of every fake engine call


class FakeEngine:
    """Segment k. The input has shape (1,4) and its first value is the image id. Returns tokens = input and
    logits of shape (1,3). The logits are confident for class id % 3 when k >= exit_at[id]. Otherwise they are
    uniform (max softmax 1/3)."""

    def __init__(self, k, exit_at, last_has_tokens=True):
        self.k, self.exit_at = k, exit_at
        self.inputs = [("images" if k == 1 else "input_tokens", (1, 4), torch.float32)]
        self.outputs = [("logits", (1, 3), torch.float32)]
        if last_has_tokens:
            self.outputs.append(("tokens", (1, 4), torch.float32))

    def __call__(self, feeds):
        (x,) = feeds.values()
        img = int(x[0, 0])
        CALLS.append((self.k, img))
        logits = torch.zeros(1, 3)
        if self.k >= self.exit_at.get(img, 99):
            logits[0, img % 3] = 10.0
        return {"logits": logits, "tokens": x.clone()}


def fake_loader(exit_at, n=3):
    def load(paths, carry="tokens", logits="logits"):
        return trt_chain.Chain([FakeEngine(k, exit_at) for k in range(1, len(paths) + 1)], carry, logits)
    return load


def image(i):
    return torch.full((1, 4), float(i))


class FakePowerWindow:
    """Same interface as the course PowerWindow. The class attribute next_mw holds the mean power of each window."""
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
    def setUp(self):
        CALLS.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.engines = []
        for k in range(1, 4):
            path = os.path.join(self.d, f"S{k}.engine")
            with open(path, "w") as f:
                f.write(f"fake engine {k}")
            self.engines.append(path)
        self.log = os.path.join(self.d, "power.log")
        with open(self.log, "w") as f:
            f.write("GR3D_FREQ 0% VDD_IN 5000mW\n")
        os.environ["LPCV_POWER_MODE"] = "15W"

    def tearDown(self):
        self.tmp.cleanup()


class TestImports(unittest.TestCase):
    def test_no_tensorrt_needed(self):
        self.assertIsNone(importlib.util.find_spec("tensorrt"), "this test expects no TensorRT installed")
        self.assertNotIn("tensorrt", sys.modules)
        with self.assertRaises(ImportError):
            trt_chain.TrtEngine("missing.engine")     # TensorRT is imported only here


class TestChain(Base):
    def test_fixed_depth_runs_k_engines(self):
        chain = fake_loader({})(self.engines)
        for k in (1, 2, 3):
            CALLS.clear()
            chain.run(image(7), k)
            self.assertEqual([c[0] for c in CALLS], list(range(1, k + 1)))

    def test_adaptive_runs_until_exit(self):
        exit_at = {0: 1, 1: 2, 2: 3}                   # image 3: never confident, must exit at 3
        chain = fake_loader(exit_at)(self.engines)
        for img, want in ((0, 1), (1, 2), (2, 3), (3, 3)):
            CALLS.clear()
            logits, k = chain.run_adaptive(image(img), 0.9)
            self.assertEqual(k, want)
            self.assertEqual([c[0] for c in CALLS], list(range(1, want + 1)))

    def test_threshold_is_inclusive(self):
        chain = fake_loader({})(self.engines)
        _, k = chain.run_adaptive(image(5), 1 / 3)     # uniform logits: max softmax == 1/3 -> exits at 1
        self.assertEqual(k, 1)

    def test_validation(self):
        e1, e2 = FakeEngine(1, {}), FakeEngine(2, {})
        e2.inputs = [("input_tokens", (1, 5), torch.float32)]
        with self.assertRaises(ValueError):
            trt_chain.Chain([e1, e2])
        with self.assertRaises(ValueError):
            trt_chain.Chain([e1, e1])
        single = FakeEngine(1, {}, last_has_tokens=False)   # dense baseline: no tokens output
        logits, k = trt_chain.Chain([single]).run_adaptive(image(0), 0.5)
        self.assertEqual(k, 1)


class TestArithmetic(unittest.TestCase):
    def test_expected_energy_hand_example(self):
        # p = (0.5, 0.3, 0.2, 0), E = (1, 2, 3, missing): 0.5*1 + 0.3*2 + 0.2*3 = 1.7 mJ
        self.assertAlmostEqual(jcommon.expected_energy([0.5, 0.3, 0.2, 0.0], [1.0, 2.0, 3.0, None]), 1.7)
        with self.assertRaises(ValueError):           # p_3 > 0 but E_3 not measured
            jcommon.expected_energy([0.5, 0.3, 0.2], [1.0, 2.0, None])
        with self.assertRaises(ValueError):           # fractions do not sum to 1
            jcommon.expected_energy([0.5, 0.3], [1.0, 2.0])

    def test_exit_fractions_and_p99(self):
        self.assertEqual(jcommon.exit_fractions([1, 1, 2, 3], 3), [0.5, 0.25, 0.25])
        with self.assertRaises(ValueError):
            jcommon.exit_fractions([0, 1], 3)
        self.assertEqual(jcommon.p99_nearest_rank(list(range(1, 1001))), 990)


class TestBench(Base):
    def run_bench(self, argv, exit_at, mw):
        FakePowerWindow.next_mw = list(mw)
        return bench_chain.main(argv + ["--out-dir", self.d], load=fake_loader(exit_at),
                                power=(FakePowerWindow, self.log, "fake"), durations=TINY,
                                images_fn=lambda items, root, pp, idx, dev: [image(i) for i in idx])

    def write_list(self, n):
        path = os.path.join(self.d, "list.txt")
        with open(path, "w") as f:
            for i in range(n):
                f.write(f"c{i % 3}/img{i}.png\t{i % 3}\n")
        return path

    def test_stream_counts_each_image_once_and_expected_energy(self):
        exit_at = {i: 1 + i % 3 for i in range(10)}    # depths 1,2,3,1,2,3,... over 10 images
        for k in (1, 2, 3):
            rc = self.run_bench(["--mode", "fixed", "--depth", str(k), "--name", "loop",
                                 "--engines", *self.engines], exit_at, [1000.0, 1000.0 + 100 * k])
            self.assertEqual(rc, 0)
        lst = self.write_list(10)
        CALLS.clear()
        rc = self.run_bench(["--mode", "stream", "--threshold", "0.9", "--name", "loop", "--list", lst,
                             "--n-images", "10", "--engines", *self.engines], exit_at, [1000.0, 1250.0])
        self.assertEqual(rc, 0)
        with open(os.path.join(self.d, "latency_raw", "loop_stream-t0.9_final.csv")) as f:
            raw = list(csv.DictReader(f))
        self.assertEqual(len(raw), 10)
        self.assertEqual(sorted(r["path"] for r in raw), sorted(f"c{i % 3}/img{i}.png" for i in range(10)))
        self.assertEqual([int(r["exit_depth"]) for r in raw], [1 + i % 3 for i in range(10)])
        self.assertTrue(all(r["pred"] == r["label"] for r in raw))
        with open(os.path.join(self.d, "efficiency_chain.csv")) as f:
            rows = {r["run_id"]: r for r in csv.DictReader(f)}
        s = rows["loop_stream-t0.9_final"]
        p = json.loads(s["exit_fractions"])
        self.assertEqual(p, [0.4, 0.3, 0.3])
        self.assertEqual(int(s["correct"]), 10)
        e = [float(rows[f"loop_fixed-d{k}_final"]["energy_mj"]) for k in (1, 2, 3)]
        self.assertEqual(json.loads(s["fixed_energies_mj"]), e)
        self.assertAlmostEqual(float(s["expected_energy_mj"]), 0.4 * e[0] + 0.3 * e[1] + 0.3 * e[2], places=5)
        # The same run again is refused before any measurement.
        self.assertEqual(self.run_bench(["--mode", "stream", "--threshold", "0.9", "--name", "loop", "--list",
                                         lst, "--n-images", "10", "--engines", *self.engines],
                                        exit_at, [1.0, 2.0]), 3)

    def test_fixed_energy_needs_matching_engines(self):
        self.run_bench(["--mode", "fixed", "--depth", "1", "--name", "loop", "--engines", *self.engines],
                       {}, [1000.0, 1100.0])
        csv_path = os.path.join(self.d, "efficiency_chain.csv")
        shas = [jcommon.sha256_of(e) for e in self.engines]
        self.assertIsNotNone(bench_chain.fixed_energies(csv_path, "loop", shas, "final")[0])
        self.assertIsNone(bench_chain.fixed_energies(csv_path, "loop", ["x"] + shas[1:], "final")[0])

    def test_refusals(self):
        with open(self.log, "w") as f:
            f.write("GR3D_FREQ 40% VDD_IN 5000mW\n")
        self.assertEqual(self.run_bench(["--mode", "fixed", "--depth", "1", "--name", "a",
                                         "--engines", *self.engines], {}, [1.0, 2.0]), 4)
        os.environ["LPCV_POWER_MODE"] = "7W"
        self.assertEqual(self.run_bench(["--mode", "fixed", "--depth", "1", "--name", "a",
                                         "--engines", *self.engines], {}, [1.0, 2.0]), 2)

    def test_single_engine_baseline(self):
        rc = self.run_bench(["--mode", "fixed", "--depth", "1", "--name", "dense",
                             "--engines", self.engines[0]], {}, [1000.0, 1300.0])
        self.assertEqual(rc, 0)
        self.assertEqual(set(c[0] for c in CALLS), {1})


class TestPreprocess(Base):
    def test_load_images_and_selection(self):
        from PIL import Image
        Image.new("RGB", (300, 200), (255, 0, 0)).save(os.path.join(self.d, "a.png"))
        items = [("a.png", 0)]
        (x,) = bench_chain.load_images(items, self.d, "augreg", [0], torch.device("cpu"))
        self.assertEqual(tuple(x.shape), (1, 3, 224, 224))
        self.assertAlmostEqual(float(x[0, 0].mean()), 1.0, places=4)   # red 255 -> (1 - 0.5) / 0.5
        idx = bench_chain.select_images(list(range(50)), 10)
        self.assertEqual(len(set(idx)), 10)
        self.assertEqual(idx, sorted(idx))
        self.assertEqual(idx, bench_chain.select_images(list(range(50)), 10))   # seeded


class TestEval(Base):
    def test_each_image_once(self):
        lst = os.path.join(self.d, "list.txt")
        with open(lst, "w") as f:
            for i in range(7):
                f.write(f"c/img{i}.png\t{1 if i == 6 else i % 3}\n")
        exit_at = {0: 1, 1: 3, 2: 2, 3: 1, 4: 2, 5: 3}  # image 6 never confident -> depth 3, pred 0
        out = os.path.join(self.d, "eval")
        rc = eval_chain.main(["--name", "loop", "--threshold", "0.9", "--list", lst, "--out", out,
                              "--engines", *self.engines], load=fake_loader(exit_at), image_fn=image)
        self.assertEqual(rc, 0)
        with open(os.path.join(out, "loop_t0.9.csv")) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["index"]) for r in rows], list(range(7)))
        self.assertEqual([int(r["exit_depth"]) for r in rows], [1, 3, 2, 1, 2, 3, 3])
        with open(os.path.join(out, "loop_t0.9.json")) as f:
            s = json.load(f)
        self.assertEqual(s["exit_counts"], [2, 2, 3])
        self.assertEqual(s["correct"], 6)              # image 6: uniform logits -> pred 0, label 1 -> wrong
        self.assertEqual(s["n_images"], 7)
        self.assertEqual(eval_chain.main(["--name", "loop", "--threshold", "0.9", "--list", lst, "--out", out,
                                          "--engines", *self.engines], load=fake_loader(exit_at),
                                         image_fn=image), 3)


if __name__ == "__main__":
    unittest.main()
