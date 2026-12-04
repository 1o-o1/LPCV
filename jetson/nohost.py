"""Run bench_chain.py or bench_resloop.py unchanged, with socket.gethostname() returning "n/a".

bench_chain.py (copied unchanged from code/jetson) writes socket.gethostname() into the "hostname" column of
efficiency_chain.csv. This wrapper keeps the board's host name out of the result files and changes nothing
else: same process, same arguments, same exit code, same protocol.

    python3 nohost.py bench_chain.py --mode fixed --depth 1 --name ti224 --engines engines/t224_single_r224.engine
    python3 nohost.py bench_resloop.py --name rl192_224 --threshold 0.39 --low ... --high ...
"""
import os
import runpy
import socket
import sys

ALLOWED = ("bench_chain.py", "bench_resloop.py")


def patch():
    socket.gethostname = lambda: "n/a"
    os.environ["LPCV_HOST"] = "n/a"        # bench_chain.py writes this variable into the "host" column


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or os.path.basename(argv[0]) not in ALLOWED:
        print(f"usage: nohost.py {{{'|'.join(ALLOWED)}}} [args...]", file=sys.stderr)
        return 64
    patch()
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(argv[0]))
    sys.argv = [script] + argv[1:]
    runpy.run_path(script, run_name="__main__")      # the script ends with raise SystemExit(main())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
