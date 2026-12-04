"""Stream benchmark of the two-resolution exit loop: two independent engines of the same model.

    python3 bench_resloop.py --name rl192_224 --threshold 0.39 \
        --low engines/m3_r3_skd_mrloop_r192.engine --high engines/m3_r3_skd_mrloop_r224.engine \
        --list lists/test.txt --root DATA --onnx-dir onnx

Per image: the low engine runs on the low-resolution tensor, max softmax is computed on the host, and when it
is below the threshold the 224 engine runs on the 224 tensor of the same image.

Protocol, power windows, CSV schema, file names and refusal rules are those of bench_chain.py stream mode:
this script calls bench_chain.main with
  - a loader that returns a resloop.ResLoop (two TrtEngine objects, each checked against its export JSON),
  - an image function that preprocesses each selected image once per engine with that engine's JSON
    (resolution, mean, std) and keeps both tensors on the GPU before the idle window,
  - a fixed-energy lookup that reads the two single-engine fixed rows (bench_chain.py --mode fixed --depth 1)
    of the same engine files from the same efficiency_chain.csv: fixed_energies_mj = [E_low, E_low + E_high]
    (path 1, path 2) and expected_energy_mj = p1 E_low + p2 (E_low + E_high).
Run the two fixed rows first, with the same --out-dir. Everything else (run_id, exit 2/3/4 refusals, --quick,
--run-type drift, latency_raw, energy_windows.csv, power.log) is unchanged bench_chain.py behaviour.
"""
import argparse
import os
import sys

import bench_chain
import resloop


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True, help="engine of the low-resolution pass")
    p.add_argument("--high", required=True, help="engine of the 224 pass (same model)")
    p.add_argument("--threshold", type=float, required=True, help="exit after the low pass when max softmax >= this")
    p.add_argument("--name", required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--root", default=".")
    p.add_argument("--onnx-dir", default="onnx", help="folder with the <stem>.json export files")
    p.add_argument("--n-images", type=int, default=None)
    p.add_argument("--run-type", choices=["final", "drift"], default="final")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def chain_argv(a):
    argv = ["--mode", "stream", "--threshold", repr(a.threshold), "--name", a.name,
            "--engines", a.low, a.high, "--list", a.list, "--root", a.root, "--run-type", a.run_type]
    if a.n_images is not None:
        argv += ["--n-images", str(a.n_images)]
    if a.quick:
        argv.append("--quick")
    if a.out_dir:
        argv += ["--out-dir", a.out_dir]
    return argv


def make_images_fn(metas):
    def images_fn(items, root, preset, indices, device):
        out = []
        for i in indices:
            xs = resloop.load_tensors(os.path.join(root, items[i][0]), metas)
            out.append(tuple(x.to(device) for x in xs))
        return out
    return images_fn


def resloop_fixed_energies(csv_path, name, engine_shas, run_type):
    """Replaces bench_chain.fixed_energies for this run: [E_low, E_low + E_high] from single-engine rows."""
    e_low = resloop.single_engine_energy(csv_path, engine_shas[0], run_type)
    e_high = resloop.single_engine_energy(csv_path, engine_shas[1], run_type)
    print(f"single-engine fixed rows ({run_type}): E_low {e_low} mJ, E_high {e_high} mJ")
    return resloop.path_energies(e_low, e_high)


def main(argv=None, engine_factory=None, power=None, durations=None):
    """engine_factory, power and durations are replaced only by the CPU tests."""
    a = parse_args(argv)
    metas = [resloop.load_meta(a.onnx_dir, a.low), resloop.load_meta(a.onnx_dir, a.high)]
    if int(metas[1]["resolution"]) != 224:
        print(f"ERROR: --high must be the 224 engine, its JSON says {metas[1]['resolution']}", file=sys.stderr)
        return 2
    for m in metas:
        pp = m["preprocessing"]
        print(f"  {m['file']}: {m['resolution']}x{m['resolution']} mean {pp['mean']} std {pp['std']}")
    if os.path.realpath(a.low) == os.path.realpath(a.high):
        print("ERROR: --low and --high are the same file", file=sys.stderr)
        return 2
    saved = bench_chain.fixed_energies
    bench_chain.fixed_energies = resloop_fixed_energies
    try:
        return bench_chain.main(chain_argv(a), load=resloop.make_loader(a.onnx_dir, engine_factory),
                                power=power, durations=durations, images_fn=make_images_fn(metas))
    finally:
        bench_chain.fixed_energies = saved


if __name__ == "__main__":
    raise SystemExit(main())
