r"""Run bench_chain.py or bench_resloop.py with the host name replaced by "n/a".

bench_chain.py writes socket.gethostname() into the hostname column of efficiency_chain.csv. This wrapper
keeps the host name of the board out of the result files and changes nothing else. The benchmark runs in
the same process with the same arguments and returns the same exit code.

    python3 nohost.py bench_chain.py --mode fixed --depth 1 --name vit_tiny_r224 \
        --engines engines/vit_tiny_r224_seed0_single_r224.engine
    python3 nohost.py bench_resloop.py --name vit_tiny_resolution_loop_r192_r224 --threshold 0.39 --low ... --high ...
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
