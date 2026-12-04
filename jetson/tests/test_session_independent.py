"""CPU checks of the session scripts: real ONNX files through onnxruntime, resume and quick-mode rules,
host-name removal, and the bash functions.

Run with CUDA_VISIBLE_DEVICES=-1 in jetson/:

    python -m unittest discover -s tests -v

What the tests check:
  - Real ONNX files run through onnxruntime behind the TrtEngine interface. eval_resloop on the 90-image
    quick list must give the same prediction and exit path per image as a separate torchvision pipeline
    (the MultiRes validation transform of src/train.py). This is checked for the 192/224 loop, the 176/224
    loop, the fastvit_t8 export and the teacher export. These four tests are skipped when onnxruntime, the
    image data or an ONNX file is missing.
  - bench_resloop passes the protocol to bench_chain.main unchanged: stream mode, no replacement of the
    durations or of the power window.
  - A failed run leaves no file that makes the session skip it on resume.
  - A quick run writes only to smoke_results_chain, with run_type smoke.
  - nohost.py sets the hostname column to "n/a" and keeps the exit code. run_session.sh calls the
    benchmarks through it.
  - The functions of run_session.sh run in a real bash with a stub python: idle wait, gap, status lines of
    run_proc.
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

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JETSON_TEST_ALLOW_CPU"] = "1"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import bench_chain  # noqa: E402
import bench_resloop  # noqa: E402
import eval_resloop  # noqa: E402
import nohost  # noqa: E402
import resloop  # noqa: E402
import session_state  # noqa: E402
import test_session_cpu as T  # noqa: E402   (fake engine, fake power window)

PROJECT = os.path.dirname(HERE)
ONNX_DIR = os.path.join(PROJECT, "results", "onnx")
DATA = os.path.join(PROJECT, "data", "resisc45")
QUICK = os.path.join(HERE, "lists", "test_quick.txt")
SCRIPT = os.path.join(HERE, "run_session.sh")
GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"


def bash_exe():
    if os.name == "nt":
        return GIT_BASH if os.path.isfile(GIT_BASH) else None
    return shutil.which("bash")


def script_text():
    with open(SCRIPT, encoding="utf-8", newline="") as f:
        return f.read()


# ---------------- real ONNX through onnxruntime ----------------

class OrtEngine:
    """TrtEngine interface (inputs, outputs, __call__) around an onnxruntime session, FP32 on the CPU."""

    def __init__(self, engine_path):
        import onnxruntime as ort
        self.path = engine_path
        onnx_path = os.path.join(ONNX_DIR, resloop.engine_stem(engine_path) + ".onnx")
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        i = self.sess.get_inputs()[0]
        self.inputs = [(i.name, tuple(i.shape), torch.float32)]
        self.outputs = [(o.name, tuple(o.shape), torch.float32) for o in self.sess.get_outputs()]

    def __call__(self, feeds):
        name, shape, _ = self.inputs[0]
        x = feeds[name]
        assert tuple(x.shape) == shape and x.dtype == torch.float32 and x.is_contiguous()
        out = self.sess.run(None, {name: x.numpy()})
        return {o[0]: torch.from_numpy(v) for o, v in zip(self.outputs, out)}


def tv_tensor(path, res):
    """The MultiRes validation transform, written without resloop.py."""
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    tf = transforms.Compose([transforms.Resize((res, res), interpolation=InterpolationMode.BICUBIC),
                             transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    with Image.open(path) as im:
        return tf(im.convert("RGB")).unsqueeze(0).contiguous()


def have_real_inputs(*stems):
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return os.path.isdir(DATA) and all(os.path.isfile(os.path.join(ONNX_DIR, s + ".onnx")) for s in stems)


class TestRealOnnx(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with open(QUICK, encoding="utf-8") as f:
            self.items = [(r, int(l)) for r, l in (ln.rstrip("\n").rsplit("\t", 1) for ln in f)]

    def tearDown(self):
        self.tmp.cleanup()

    def run_eval(self, name, th, stems):
        out = os.path.join(self.tmp.name, "eval")
        # Placeholder engine files. OrtEngine reads the ONNX file of the same stem.
        engines = [os.path.join(self.tmp.name, s + ".engine") for s in stems]
        for e in engines:
            with open(e, "w") as f:
                f.write("placeholder")
        rc = eval_resloop.main(["--name", name, "--threshold", str(th), "--engines", *engines, "--list", QUICK,
                                "--root", DATA, "--onnx-dir", ONNX_DIR, "--out", out], engine_factory=OrtEngine)
        self.assertEqual(rc, 0)
        with open(os.path.join(out, f"{name}_t{th:g}.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(out, f"{name}_t{th:g}.json")) as f:
            return rows, json.load(f)

    def independent(self, stems, th):
        """[(pred, path)] from torchvision tensors and onnxruntime, exit rule max softmax >= th."""
        sess = [OrtEngine(s + ".engine") for s in stems]
        res = [json.load(open(os.path.join(ONNX_DIR, s + ".json")))["resolution"] for s in stems]
        out = []
        for rel, _ in self.items:
            p = os.path.join(DATA, rel)
            logits = sess[0]({"input": tv_tensor(p, res[0])})["logits"]
            k = 1
            if len(stems) == 2 and float(torch.softmax(logits.float(), -1).max()) < th:
                logits, k = sess[1]({"input": tv_tensor(p, res[1])})["logits"], 2
            out.append((int(logits.argmax()), k))
        return out

    def check(self, name, th, stems):
        if not have_real_inputs(*stems):
            self.skipTest("onnxruntime, data or ONNX missing")
        rows, s = self.run_eval(name, th, stems)
        self.assertEqual(len(rows), 90)
        self.assertEqual([r["path"] for r in rows], [r for r, _ in self.items])
        self.assertEqual([(int(r["pred"]), int(r["exit_depth"])) for r in rows], self.independent(stems, th))
        print(f"\n  {name} t{th:g} on the quick list (ORT FP32): correct {s['correct']}/90, "
              f"exit counts {s['exit_counts']}")
        self.assertGreaterEqual(s["correct"], 77)            # coarse check. Wrong preprocessing gives far fewer.
        return s

    def test_loop_192_224(self):
        self.check("vit_tiny_resolution_loop_r192_r224", 0.39, ["vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r192", "vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r224"])

    def test_loop_176_224(self):
        self.check("vit_tiny_resolution_loop_r176_r224", 0.58, ["vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r176", "vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r224"])

    def test_fastvit_single(self):
        self.check("fastvit_t8_r224", 1, ["fastvit_t8_r224_lr2e4_seed0_timm-single_r224"])

    def test_teacher_single(self):
        self.check("vit_base_teacher", 1, ["vit_base_teacher_dense_r224"])

    def test_single_model_exports_static_and_named(self):
        try:
            import onnx
        except ImportError:
            self.skipTest("onnx not installed")
        for stem in ("fastvit_t8_r224_lr2e4_seed0_timm-single_r224", "vit_base_teacher_dense_r224"):
            p = os.path.join(ONNX_DIR, stem + ".onnx")
            onnx.checker.check_model(p, full_check=True)
            m = onnx.load(p)
            dims = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]  # noqa: E731
            self.assertEqual([(i.name, dims(i)) for i in m.graph.input], [("input", [1, 3, 224, 224])])
            self.assertEqual([(o.name, dims(o)) for o in m.graph.output], [("logits", [1, 45])])


# ---------------- protocol, resume, quick mode, host names ----------------

class TestProtocol(T.Base):
    def test_bench_resloop_calls_bench_chain_unchanged(self):
        seen = {}

        def fake_main(argv, load=None, power=None, durations=None, images_fn=None):
            seen.update(argv=argv, power=power, durations=durations, fixed=bench_chain.fixed_energies)
            return 0
        saved = bench_chain.main
        bench_chain.main = fake_main
        try:
            rc = bench_resloop.main(["--name", "rl", "--threshold", "0.39", "--low", self.low, "--high", self.high,
                                     "--list", self.list, "--onnx-dir", self.onnx])
        finally:
            bench_chain.main = saved
        self.assertEqual(rc, 0)
        a = bench_chain.parse_args(seen["argv"])
        self.assertEqual((a.mode, a.threshold, a.depth, a.run_type, a.quick), ("stream", 0.39, None, "final", False))
        self.assertEqual(a.engines, [self.low, self.high])
        self.assertEqual(a.out_dir, "results_chain")
        self.assertIsNone(seen["power"])                     # course power_window, imported by bench_chain
        self.assertIsNone(seen["durations"])                 # FULL protocol durations of bench_chain
        self.assertIs(seen["fixed"], bench_resloop.resloop_fixed_energies)
        self.assertIsNot(bench_chain.fixed_energies, bench_resloop.resloop_fixed_energies)   # restored

    def test_quick_goes_to_smoke(self):
        seen = {}
        saved = bench_chain.main
        bench_chain.main = lambda argv, **kw: seen.setdefault("argv", argv) and 0
        try:
            bench_resloop.main(["--name", "rl", "--threshold", "0.39", "--low", self.low, "--high", self.high,
                                "--list", self.list, "--onnx-dir", self.onnx, "--quick"])
        finally:
            bench_chain.main = saved
        a = bench_chain.parse_args(seen["argv"])
        self.assertEqual((a.run_type, a.out_dir), ("smoke", "smoke_results_chain"))

    def test_failed_runs_are_not_skipped_on_resume(self):
        with open(self.log, "w") as f:
            f.write("GR3D_FREQ 40% VDD_IN 5000mW\n")
        self.assertEqual(self.bench_loop(0.39, [1.0, 2.0]), 4)
        self.assertEqual(session_state.has_run(self.d, "rl_stream-t0.39_final"), 1)   # 1 = run it again
        self.assertEqual(self.bench_fixed(self.low, "m_r192", [1.0, 2.0]), 4)
        self.assertEqual(session_state.has_run(self.d, "m_r192_fixed-d1_final"), 1)

        class Boom(T.FakeEngine):
            n = 0

            def __call__(self, feeds):
                Boom.n += 1
                if Boom.n == 5:
                    raise RuntimeError("engine failure in the middle of the list")
                return super().__call__(feeds)
        out = os.path.join(self.d, "eval")
        with self.assertRaises(RuntimeError):
            eval_resloop.main(["--name", "rl", "--threshold", "0.39", "--engines", self.low, self.high, "--list",
                               self.list, "--root", self.root, "--onnx-dir", self.onnx, "--out", out],
                              engine_factory=lambda p: Boom(p, self.onnx))
        self.assertFalse(os.path.exists(os.path.join(out, "rl_t0.39.csv")))   # the script reruns it
        self.assertFalse(os.path.exists(os.path.join(out, "rl_t0.39.json")))

    def test_run_ids_match_bench_chain(self):
        for th in ("0.39", "0.58", "1", "0.5"):
            a = bench_chain.parse_args(["--mode", "stream", "--threshold", th, "--name", "rl", "--engines", "a",
                                        "b", "--list", "l"])
            self.assertEqual(session_state.run_id("stream", "rl", th, "final"),
                             f"rl_stream-t{a.threshold:g}_{a.run_type}")

    def test_nohost_patch(self):
        saved = nohost.socket.gethostname
        try:
            nohost.patch()
            self.assertEqual(self.bench_fixed(self.high, "m_r224", [1000.0, 1300.0]), 0)
        finally:
            nohost.socket.gethostname = saved
        row = self.rows()["m_r224_fixed-d1_final"]
        self.assertEqual(row["hostname"], "n/a")

    def test_nohost_exit_codes(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", LPCV_POWER_MODE="15W")
        env.pop("JETSON_TEST_ALLOW_CPU", None)
        run = lambda *a: subprocess.run([sys.executable, os.path.join(HERE, "nohost.py"), *a], cwd=self.d,  # noqa
                                        env=env, capture_output=True, text=True)
        self.assertEqual(run("other.py").returncode, 64)
        r = run("bench_chain.py", "--mode", "fixed", "--depth", "1", "--name", "x", "--engines", "e.engine")
        self.assertEqual(r.returncode, 2, r.stderr)          # bench_chain's own "CUDA is not available" refusal
        self.assertIn("CUDA is not available", r.stderr)
        self.assertEqual(run("bench_chain.py", "--mode", "fixed").returncode, 2)     # argparse error kept


# ---------------- script text ----------------

class TestScriptText(unittest.TestCase):
    def setUp(self):
        self.t = script_text()

    def test_benches_go_through_nohost_and_quick_flag(self):
        calls = re.findall(r"run_proc[^\n]*?\$PY ((?:[^\n\\]|\\\n)+)", self.t)
        bench = [c for c in calls if "bench_" in c]
        self.assertEqual(len(bench), 2)
        for c in bench:
            self.assertTrue(c.startswith("nohost.py bench_"), c)
            self.assertIn('--out-dir "$OUT"', c)
            self.assertIn("$QF", c)
        ev = [c for c in calls if "eval_resloop.py" in c]
        self.assertEqual(len(ev), 1)
        self.assertIn('--out "$EVAL_OUT"', ev[0])
        self.assertNotIn("socket", self.t)

    def test_quick_and_final_outputs_separate(self):
        q = re.search(r"if \[ \$QUICK = 1 \]; then\n(.*?)\nelse\n(.*?)\nfi", self.t, re.S)
        quick, final = q.group(1), q.group(2)
        self.assertIn("OUT=smoke_results_chain", quick)
        self.assertIn("QF=--quick", quick)
        self.assertIn("EVAL_OUT=$OUT/eval_$SESSION", quick)
        self.assertIn("OUT=${RESULTS_DIR:-results_chain}", final)
        self.assertRegex(final, r"QF=;")
        self.assertIn('[ $QUICK = 1 ] && return 1', self.t)        # a quick run does not read the resume state

    def test_no_dependence_beyond_known_packages(self):
        allowed = {"argparse", "csv", "datetime", "hashlib", "json", "os", "platform", "random", "re", "runpy",
                   "socket", "statistics", "sys", "time", "numpy", "torch", "PIL", "tensorrt", "jcommon",
                   "trt_chain", "bench_chain", "eval_chain", "resloop", "power_window", "lab1_trt", "torchvision"}
        found = {}
        for f in os.listdir(HERE):
            if f.endswith(".py") and f != "make_lists.py":
                for m in re.findall(r"^\s*(?:from|import) ([A-Za-z_][\w]*)", open(os.path.join(HERE, f)).read(),
                                    re.M):
                    found.setdefault(m, set()).add(f)
        self.assertEqual(set(found) - allowed, set(), found)
        # torchvision is imported only in jcommon.eval_transform, which the session scripts never call
        tv_users = {f for f in found.get("torchvision", set())}
        self.assertEqual(tv_users, {"jcommon.py"})

    def test_lf_only(self):
        for f in ("run_session.sh", "nohost.py", "resloop.py", "bench_resloop.py", "eval_resloop.py",
                  "session_state.py"):
            with open(os.path.join(HERE, f), "rb") as fh:
                self.assertNotIn(b"\r", fh.read(), f)

    def test_no_host_user_or_address_strings(self):
        pat = [re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
               re.compile(r"(?i)\b(?:/home/|C:\\Users\\)\w+")]
        for dirpath, _, files in os.walk(HERE):
            if "__pycache__" in dirpath:
                continue
            for f in files:
                if f.endswith((".py", ".sh", ".md", ".json")):
                    t = open(os.path.join(dirpath, f), encoding="utf-8").read()
                    for p in pat:
                        self.assertIsNone(p.search(t), f"{f}: {p.pattern}")


# ---------------- the bash functions with a stub python ----------------

class TestBashFunctions(unittest.TestCase):
    def setUp(self):
        self.bash = bash_exe()
        if not self.bash:
            self.skipTest("no bash")
        t = script_text()
        start = t.index("LAST_END=")
        end = t.index("# ---------------- checks")
        self.funcs = t[start:end]
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def run_bash(self, body, timeout=60):
        prog = ("set -u\nSTATUS=status.tsv\nGAP=2\nENG=eng\nOUT=out\nQUICK=0\nRT=final\nQF=\n"
                + self.funcs + "\n" + body + "\n")
        path = os.path.join(self.tmp.name, "t.sh")
        with open(path, "w", newline="\n") as f:
            f.write(prog)
        t0 = time.time()
        r = subprocess.run([self.bash, "t.sh"], cwd=self.tmp.name, capture_output=True, text=True, timeout=timeout)
        return r, time.time() - t0

    def test_syntax(self):
        r = subprocess.run([self.bash, "-n", SCRIPT], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_unreadable_gr3d_does_not_wait(self):
        r, dt = self.run_bash('fakepy() { echo none; }\nPY=fakepy\nLAST_END=0\nwait_gap_and_idle; echo rc=$?')
        self.assertIn("not readable ('none')", r.stdout)
        self.assertIn("rc=0", r.stdout)
        self.assertLess(dt, 20)

    def test_noise_then_zero(self):
        r, _ = self.run_bash('fakepy() { echo "import noise"; echo 0; }\nPY=fakepy\nLAST_END=0\nwait_gap_and_idle')
        self.assertIn("GR3D_FREQ 0%", r.stdout)

    def test_busy_then_idle_waits_and_gap(self):
        body = ('n=0\nfakepy() { n=$((n+1)); if [ -f busy ]; then rm busy; echo 37; else echo 0; fi; }\n'
                'touch busy\nPY=fakepy\nLAST_END=$(date +%s)\nwait_gap_and_idle')
        r, dt = self.run_bash(body)
        self.assertIn("gap: sleeping", r.stdout)
        self.assertIn("GR3D_FREQ 37% (try 1/24)", r.stdout)
        self.assertIn("GR3D_FREQ 0%", r.stdout)
        self.assertGreaterEqual(dt, 1.0)

    def test_session_start_counts_for_gap(self):
        self.assertRegex(script_text(), r"(?m)^LAST_END=\$\(date \+%s\)")

    def test_run_proc_records_failure_and_continues(self):
        body = ('run_proc 2 r1 sh -c "exit 4"\nrun_proc 2 r2 true\necho after\ncat status.tsv')
        r, _ = self.run_bash(body)
        self.assertIn("=== FAILED r1 rc=4", r.stdout)
        self.assertIn("=== OK r2", r.stdout)
        self.assertIn("after", r.stdout)
        lines = [ln.split("\t") for ln in r.stdout.splitlines() if ln.count("\t") == 5]
        self.assertEqual([(ln[2], ln[3], ln[5]) for ln in lines], [("r1", "4", "FAILED"), ("r2", "0", "ok")])

    def test_already_uses_exit_codes(self):
        for code, word in ((0, "already in"), (2, "INTERRUPTED"), (1, None)):
            body = (f'fakepy() {{ return {code}; }}\nPY=fakepy\n'
                    'if already 2 rid; then echo SKIPPED; else echo RUN; fi')
            r, _ = self.run_bash(body)
            self.assertIn("RUN" if word is None else "SKIPPED", r.stdout)
            if word:
                self.assertIn(word, r.stdout)


if __name__ == "__main__":
    unittest.main()
