"""Helpers for the session scripts: build run_id strings, test whether a run is already measured, read the
last GR3D_FREQ value.

Each call is one short python3 process without GPU work.

    python3 session_state.py run-id fixed NAME RUN_TYPE            -> NAME_fixed-d1_RUN_TYPE
    python3 session_state.py run-id stream NAME THRESHOLD RUN_TYPE -> NAME_stream-t<threshold:g>_RUN_TYPE
    python3 session_state.py has-run OUT_DIR RUN_ID   exit 0: row in OUT_DIR/efficiency_chain.csv
                                                      exit 1: not measured yet
                                                      exit 2: latency_raw file without a row (interrupted run)
    python3 session_state.py gr3d                     last GR3D_FREQ value of the course telemetry log in
                                                      percent, or 'none'

The run_id strings equal those that bench_chain.main builds.
"""
import os
import sys

import jcommon


def run_id(mode, name, *rest):
    if mode == "fixed":
        (run_type,) = rest
        return f"{name}_fixed-d1_{run_type}"
    threshold, run_type = rest
    return f"{name}_stream-t{float(threshold):g}_{run_type}"


def has_run(out_dir, rid):
    if jcommon.existing_row(os.path.join(out_dir, "efficiency_chain.csv"), run_id=rid):
        return 0
    if os.path.exists(os.path.join(out_dir, "latency_raw", f"{rid}.csv")):
        return 2
    return 1


def gr3d():
    _, log, _ = jcommon.import_power_window()
    v = jcommon.last_gr3d(log)
    return "none" if v is None else str(v)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 64
    cmd, args = argv[0], argv[1:]
    if cmd == "run-id":
        print(run_id(*args))
        return 0
    if cmd == "has-run":
        return has_run(*args)
    if cmd == "gr3d":
        print(gr3d())
        return 0
    print(f"unknown command {cmd}", file=sys.stderr)
    return 64


if __name__ == "__main__":
    raise SystemExit(main())
