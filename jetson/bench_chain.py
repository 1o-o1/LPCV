r"""Measure latency and energy per inference of one TensorRT engine or a chain of engines on the Jetson.

Each call measures one run in a new process.

    # One engine: a model exported as one ONNX file.
    python3 bench_chain.py --mode fixed --depth 1 --name vit_tiny_r224 --engines engines/vit_tiny_r224.engine
    # Fixed mode with a chain of segment engines. Every inference runs engines 1..k and exits at depth k.
    # No script in this repository exports segment engines.
    python3 bench_chain.py --mode fixed --depth 2 --name loop \
        --engines engines/segment1.engine ... engines/segment4.engine
    # Stream mode. Preprocessed images are on the GPU. An image exits when max softmax >= threshold.
    python3 bench_chain.py --mode stream --threshold 0.8 --name loop --engines ... --list test.txt --root DATA

The steps follow the course measurement protocol:
  1. Load the engines and put the inputs on the GPU. Wait 2 s. GR3D_FREQ, the GPU load in the telemetry log,
     must then read 0%.
  2. Record an idle power window of at least 10 s. No inference runs before it.
  3. Warm up for 2 s. Synchronize after each inference.
  4. Time 1,000 inferences with perf_counter. torch.cuda.synchronize runs before and after each one.
  5. Run synchronized inferences for at least 20 s in a second power window.
Energy per inference = (busy mean mW - idle mean mW) * T / N. T is the measured length of the busy window.
N is the number of inferences in it.

Stream mode: the timed pass runs each selected image once and records its exit depth and latency. The
default is 1,000 images, a seeded sample of the list. The busy window cycles through the same images in
order. The script also computes sum_k p_k E_k with the fixed-depth rows of the same chain and prints it next
to the measured stream energy.
"""
import argparse
import datetime
import json
import os
import platform
import random
import socket
import sys
import time

import torch

import jcommon
from trt_chain import load_chain

FULL = {"idle_s": 10.0, "warmup_s": 2.0, "timed_runs": 1000, "busy_s": 20.0}
QUICK = {"idle_s": 3.0, "warmup_s": 1.0, "timed_runs": 100, "busy_s": 5.0}
SETTLE_S = 2.0
ALLOW_CPU = os.environ.get("JETSON_TEST_ALLOW_CPU") == "1"   # For CPU tests only. The data are never valid.

COLUMNS = [
    "timestamp_utc", "run_id", "name", "mode", "depth", "threshold", "run_type", "n_engines", "engines",
    "engine_sha256", "n_latencies", "lat_mean_ms", "lat_p50_ms", "lat_p99_ms", "lat_min_ms", "lat_max_ms",
    "idle_mw", "idle_samples", "idle_duration_s", "inference_mw", "inference_samples", "T_s", "N",
    "net_mw", "energy_mj", "warmup_inferences", "warmup_s",
    "n_images", "exit_fractions", "sustained_exit_fractions", "lat_by_depth", "correct",
    "expected_energy_mj", "fixed_energies_mj",
    "power_mode", "gr3d_before", "idle_gr3d_nonzero", "temp_cpu_before_c", "temp_gpu_before_c",
    "temp_tj_before_c", "temp_cpu_after_c", "temp_gpu_after_c", "temp_tj_after_c",
    "host", "hostname", "python", "torch", "tensorrt", "cuda", "gpu", "device",
]
ENERGY_COLUMNS = ["timestamp_utc", "run_id", "interval", "n_samples", "duration_s", "mean_mw", "N"]


# ---------------- inputs ----------------

def fixed_input(shape, device):
    """One fixed FP32 input from its own generator seeded with 0, as in the course measurement protocol."""
    gen = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=gen, dtype=torch.float32).to(device)


def select_images(items, n, seed=0):
    """Indices of n list entries, a seeded random sample kept in list order (all entries if n >= len)."""
    if n >= len(items):
        return list(range(len(items)))
    return sorted(random.Random(seed).sample(range(len(items)), n))


def load_images(items, root, preset, indices, device):
    """Preprocess the selected images once and keep them on the device: list of 1x3x224x224 FP32 tensors."""
    tf = jcommon.eval_transform(preset)
    return [jcommon.load_image(os.path.join(root, items[i][0]), tf).to(device) for i in indices]


# ---------------- measurement steps ----------------

def run_one(chain, x, mode, depth, threshold):
    """One inference. Returns (logits, exit depth). Fixed mode has no host wait inside. Stream mode waits for
    the GPU once per non-final engine (trt_chain.max_softmax)."""
    if mode == "fixed":
        return chain.run(x, depth), depth
    return chain.run_adaptive(x, threshold)


def warmup(chain, inputs, mode, depth, threshold, device, seconds):
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() < t0 + seconds:
        run_one(chain, inputs[n % len(inputs)], mode, depth, threshold)
        jcommon.synchronize(device)
        n += 1
    return time.perf_counter() - t0, n


def timed_loop(chain, inputs, mode, depth, threshold, device, runs):
    """Time `runs` inferences over inputs in order. In stream mode runs == len(inputs), so each image runs once.
    Returns three lists with one entry per inference: latency in ms, exit depth and predicted class."""
    lat, depths, preds = [], [], []
    for i in range(runs):
        x = inputs[i % len(inputs)]
        jcommon.synchronize(device)          # nothing earlier is still running
        t0 = time.perf_counter()
        logits, k = run_one(chain, x, mode, depth, threshold)
        jcommon.synchronize(device)          # the GPU has finished this inference
        lat.append((time.perf_counter() - t0) * 1e3)
        depths.append(k)
        preds.append(int(logits.argmax()))   # outside the timed interval
    return lat, depths, preds


def sustained_loop(PowerWindow, chain, inputs, mode, depth, threshold, device, seconds):
    """Run synchronized inferences for at least `seconds` inside a PowerWindow. Cycles through inputs in order."""
    n, depths = 0, []
    with PowerWindow() as busy:
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            _, k = run_one(chain, inputs[n % len(inputs)], mode, depth, threshold)
            jcommon.synchronize(device)
            depths.append(k)
            n += 1
    return busy, n, depths


def lat_by_depth(lat, depths, n_exits):
    out = {}
    for k in range(1, n_exits + 1):
        sel = [v for v, d in zip(lat, depths) if d == k]
        if sel:
            s = jcommon.latency_stats(sel)
            out[k] = {"n": len(sel), "mean": round(s["mean"], 4), "p50": round(s["p50"], 4),
                      "p99": round(s["p99"], 4)}
    return out


def fixed_energies(csv_path, name, engine_shas, run_type):
    """E_k for k = 1..n from the fixed-depth rows of this chain (None where missing). A row counts only when
    its engine sha256 list equals that of the current chain (same engine files in the same order)."""
    import csv
    energies = [None] * len(engine_shas)
    if not os.path.exists(csv_path):
        return energies
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["name"] != name or r["mode"] != "fixed" or r["run_type"] != run_type:
                continue
            k = int(r["depth"])
            if 1 <= k <= len(engine_shas) and r["engine_sha256"].split("+") == list(engine_shas):
                energies[k - 1] = float(r["energy_mj"])
    return energies


# ---------------- main ----------------

def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", nargs="+", required=True, help="engine files in chain order")
    p.add_argument("--name", required=True, help="label of the run in run_id, for example vit_tiny_r224")
    p.add_argument("--mode", choices=["fixed", "stream"], required=True,
                   help="fixed: every inference runs --depth engines. stream: images from --list with early exit")
    p.add_argument("--depth", type=int, help="fixed mode: exit depth k (1..number of engines)")
    p.add_argument("--threshold", type=float, help="stream mode: exit when max softmax >= threshold")
    p.add_argument("--list", help="stream mode: image list, 'relative/path<TAB>label' per line")
    p.add_argument("--root", default=".", help="stream mode: directory the list paths are relative to")
    p.add_argument("--preprocess", choices=sorted(jcommon.PRESETS), default="augreg",
                   help="stream mode: mean and std preset of the image preprocessing")
    p.add_argument("--n-images", type=int, default=None, help="stream mode: number of images in the timed pass "
                   "(default: 1,000, with --quick: 100)")
    p.add_argument("--run-type", choices=["final", "drift"], default="final",
                   help="final: a measurement. drift: a repeat of a run measured earlier in the session")
    p.add_argument("--quick", action="store_true",
                   help="short windows. The run type becomes smoke and the output is not a valid measurement")
    p.add_argument("--out-dir", default=None,
                   help="output folder (default: results_chain, with --quick: smoke_results_chain)")
    p.add_argument("--carry", default="tokens", help="name of the output tensor that the next engine takes as input")
    p.add_argument("--logits", default="logits", help="name of the logits output tensor")
    a = p.parse_args(argv)
    if a.quick:
        a.run_type = "smoke"
    a.out_dir = a.out_dir or ("smoke_results_chain" if a.quick else "results_chain")
    n = len(a.engines)
    if a.mode == "fixed":
        if a.depth is None or not 1 <= a.depth <= n or a.threshold is not None:
            p.error(f"fixed mode needs --depth in 1..{n} and no --threshold")
    else:
        if a.threshold is None or a.depth is not None or not a.list:
            p.error("stream mode needs --threshold and --list, and no --depth")
        if n < 2:
            p.error("stream mode needs at least two engines")
    return a


def main(argv=None, load=load_chain, power=None, durations=None, images_fn=None):
    """load, power, durations and images_fn are replaced only by the CPU tests."""
    args = parse_args(argv)
    durations = durations or (QUICK if args.quick else FULL)
    if torch.cuda.is_available() and not ALLOW_CPU:
        device = torch.device("cuda")
    elif ALLOW_CPU:
        device = torch.device("cpu")
        print("TEST MODE: JETSON_TEST_ALLOW_CPU=1. The data are never valid.")
    else:
        print("ERROR: CUDA is not available", file=sys.stderr)
        return 2
    PowerWindow, telemetry_log, helper = power or jcommon.import_power_window()

    tag = f"fixed-d{args.depth}" if args.mode == "fixed" else f"stream-t{args.threshold:g}"
    run_id = f"{args.name}_{tag}_{args.run_type}"
    eff_path = os.path.join(args.out_dir, "efficiency_chain.csv")
    raw_path = os.path.join(args.out_dir, "latency_raw", f"{run_id}.csv")
    if args.run_type != "smoke" and (jcommon.existing_row(eff_path, run_id=run_id) or os.path.exists(raw_path)):
        print(f"ERROR: {run_id} already measured in {args.out_dir}. Start a new session.", file=sys.stderr)
        return 3
    power_mode = os.environ.get("LPCV_POWER_MODE") or "n/a"
    if power_mode != "15W" and args.run_type != "smoke":
        print(f"ERROR: LPCV_POWER_MODE is {power_mode!r}, expected '15W'", file=sys.stderr)
        return 2

    shas = [jcommon.sha256_of(e) for e in args.engines]
    print(f"run {run_id}: {len(args.engines)} engines, power_window from {helper}, telemetry {telemetry_log}")
    for e, s in zip(args.engines, shas):
        print(f"  {e} sha256 {s}")

    # Step 1: engines and inputs on the GPU. No inference runs before the idle window.
    chain = load(args.engines, carry=args.carry, logits=args.logits)
    items, indices, labels = None, None, None
    if args.mode == "fixed":
        inputs = [fixed_input(chain.image_input[1], device)]
        runs = durations["timed_runs"]
    else:
        items = jcommon.read_list(args.list)
        n_img = args.n_images or durations["timed_runs"]
        indices = select_images(items, n_img)
        inputs = (images_fn or load_images)(items, args.root, args.preprocess, indices, device)
        labels = [items[i][1] for i in indices]
        runs = len(inputs)                   # each image exactly once
    jcommon.synchronize(device)

    time.sleep(SETTLE_S)
    temps_before = jcommon.read_temperatures()
    gr3d_before = jcommon.last_gr3d(telemetry_log)
    print(f"GR3D_FREQ before idle window: {gr3d_before}%", flush=True)
    if gr3d_before != 0 and args.run_type != "smoke":
        print(f"ERROR: GR3D_FREQ is {gr3d_before}% before the idle window. The GPU is not idle.", file=sys.stderr)
        return 4
    with PowerWindow() as idle:              # Step 2: idle baseline
        time.sleep(durations["idle_s"])

    mode_args = (args.mode, args.depth, args.threshold)
    warm_s, warm_n = warmup(chain, inputs, *mode_args, device, durations["warmup_s"])        # Step 3
    lat, depths, preds = timed_loop(chain, inputs, *mode_args, device, runs)                # Step 4
    busy, busy_n, busy_depths = sustained_loop(PowerWindow, chain, inputs, *mode_args, device,
                                               durations["busy_s"])                         # Step 5
    temps_after = jcommon.read_temperatures()

    # Statistics and files, after the last measurement.
    n_exits = len(chain)
    stats = jcommon.latency_stats(lat)
    net_mw = busy.mean_mw - idle.mean_mw
    T = busy.duration_s
    energy_mj = net_mw * T / busy_n
    idle_nonzero = jcommon.count_gr3d_nonzero(idle.samples)
    if idle_nonzero:
        print(f"WARNING: {idle_nonzero} idle telemetry samples have GR3D_FREQ above 0%", file=sys.stderr)
    row = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id, "name": args.name, "mode": args.mode, "depth": args.depth or "",
        "threshold": "" if args.threshold is None else args.threshold, "run_type": args.run_type,
        "n_engines": n_exits, "engines": "+".join(os.path.basename(e) for e in args.engines),
        "engine_sha256": "+".join(shas), "n_latencies": len(lat),
        "lat_mean_ms": round(stats["mean"], 4), "lat_p50_ms": round(stats["p50"], 4),
        "lat_p99_ms": round(stats["p99"], 4), "lat_min_ms": round(stats["min"], 4),
        "lat_max_ms": round(stats["max"], 4), "idle_mw": round(idle.mean_mw, 2), "idle_samples": idle.n_samples,
        "idle_duration_s": round(idle.duration_s, 4), "inference_mw": round(busy.mean_mw, 2),
        "inference_samples": busy.n_samples, "T_s": round(T, 4), "N": busy_n, "net_mw": round(net_mw, 2),
        "energy_mj": round(energy_mj, 6), "warmup_inferences": warm_n, "warmup_s": round(warm_s, 4),
        "power_mode": power_mode, "gr3d_before": "" if gr3d_before is None else gr3d_before,
        "idle_gr3d_nonzero": idle_nonzero,
        "temp_cpu_before_c": temps_before["cpu-thermal"], "temp_gpu_before_c": temps_before["gpu-thermal"],
        "temp_tj_before_c": temps_before["tj-thermal"], "temp_cpu_after_c": temps_after["cpu-thermal"],
        "temp_gpu_after_c": temps_after["gpu-thermal"], "temp_tj_after_c": temps_after["tj-thermal"],
        "host": os.environ.get("LPCV_HOST") or "n/a", "hostname": socket.gethostname(),
        "python": platform.python_version(), "torch": torch.__version__, "tensorrt": _trt_version(),
        "cuda": torch.version.cuda, "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    if args.mode == "stream":
        p = jcommon.exit_fractions(depths, n_exits)
        energies = fixed_energies(eff_path, args.name, shas, "smoke" if args.quick else "final")
        try:
            expected = jcommon.expected_energy(p, energies)
        except ValueError as e:
            print(f"expected energy not computed: {e}", file=sys.stderr)
            expected = None
        row.update({"n_images": len(inputs), "exit_fractions": json.dumps([round(v, 6) for v in p]),
                    "sustained_exit_fractions": json.dumps(
                        [round(v, 6) for v in jcommon.exit_fractions(busy_depths, n_exits)]),
                    "lat_by_depth": json.dumps(lat_by_depth(lat, depths, n_exits)),
                    "correct": sum(int(a == b) for a, b in zip(preds, labels)),
                    "expected_energy_mj": "" if expected is None else round(expected, 6),
                    "fixed_energies_mj": json.dumps(energies)})

    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    log_path = os.path.join(args.out_dir, "power.log")
    idle.append_to(log_path, f"{run_id} idle")
    busy.append_to(log_path, f"{run_id} inference")
    if args.mode == "fixed":
        raw_rows = [[i, f"{v:.6f}", d] for i, (v, d) in enumerate(zip(lat, depths))]
        header = ["inference", "latency_ms", "exit_depth"]
    else:
        raw_rows = [[j, items[i][0], labels[j], preds[j], depths[j], f"{lat[j]:.6f}"]
                    for j, i in enumerate(indices)]
        header = ["inference", "path", "label", "pred", "exit_depth", "latency_ms"]
    if args.run_type == "smoke" and os.path.exists(raw_path):
        os.remove(raw_path)                  # Only smoke files are replaced. Final files are refused above.
    jcommon.write_new_csv(raw_path, header, raw_rows)
    win_path = os.path.join(args.out_dir, "energy_windows.csv")
    base = {"timestamp_utc": row["timestamp_utc"], "run_id": run_id}
    jcommon.append_csv_row(win_path, ENERGY_COLUMNS, dict(base, interval="idle", n_samples=idle.n_samples,
                           duration_s=round(idle.duration_s, 4), mean_mw=round(idle.mean_mw, 2), N=""))
    jcommon.append_csv_row(win_path, ENERGY_COLUMNS, dict(base, interval="inference", n_samples=busy.n_samples,
                           duration_s=round(T, 4), mean_mw=round(busy.mean_mw, 2), N=busy_n))
    jcommon.append_csv_row(eff_path, COLUMNS, row)

    print(f"\n=== {run_id} ===")
    print(f"latency ms: mean {stats['mean']:.4f}  P50 {stats['p50']:.4f}  P99 {stats['p99']:.4f}  "
          f"(n={len(lat)})")
    print(f"energy per inference: {energy_mj:.6f} mJ  (net {net_mw:.2f} mW, T {T:.3f} s, N {busy_n})")
    if args.mode == "stream":
        print(f"exit fractions (timed pass, each image once): {row['exit_fractions']}")
        print(f"exit fractions (sustained loop): {row['sustained_exit_fractions']}")
        print(f"latency by depth: {row['lat_by_depth']}")
        print(f"top-1 on the timed pass: {row['correct']}/{len(inputs)}")
        print(f"fixed-depth E_k (mJ): {energies}")
        print(f"ENERGY measured stream {energy_mj:.6f} mJ | expected sum_k p_k E_k "
              f"{'n/a' if expected is None else f'{expected:.6f}'} mJ")
    for path in (log_path, raw_path, win_path, eff_path):
        print(f"wrote {path}")
    return 0


def _trt_version():
    try:
        import tensorrt
        return tensorrt.__version__
    except Exception:
        return "n/a"


if __name__ == "__main__":
    raise SystemExit(main())
