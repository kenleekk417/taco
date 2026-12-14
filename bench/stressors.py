#!/usr/bin/env python
"""Small stand-ins for stress-ng, used only when stress-ng is not installed.

    python bench/stressors.py cpu N              # N processes doing integer/float arithmetic
    python bench/stressors.py vm N --bytes 1G    # N processes streaming over their own buffer
    python bench/stressors.py cpu -j 4 --seconds 30   # as a trace tool: 4 workers, stops by itself

Runs until killed, or for --seconds. bench/tool_slowdown.py starts it in its own process group and
kills the group. `-j N` is the same as N; written that way, the scheduler reads the worker count
from the command like `make -j N` (src/scheduler/policies.py, tool_cores_wanted), so a stressor in
a trace (bench/make_traces.py) gets as many cores as a build with the same -j.
"""
import argparse
import multiprocessing as mp
import signal
import sys
import time


def parse_size(s: str) -> int:
    units = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    s = s.strip().upper()
    return int(float(s[:-1]) * units[s[-1]]) if s[-1] in units else int(s)


def cpu_worker() -> None:
    x, y = 1, 1.0
    while True:
        for _ in range(100_000):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            y = y * 1.0000001 + 0.5
        if y > 1e300:
            y = 1.0


def vm_worker(nbytes: int) -> None:
    import numpy as np
    half = max(nbytes // 2 // 8, 1)
    a = np.ones(half, dtype=np.float64)
    b = np.empty_like(a)
    while True:  # read a, write b, then the other way: memory-bandwidth bound
        np.copyto(b, a)
        np.copyto(a, b)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["cpu", "vm"])
    p.add_argument("n", type=int, nargs="?", help="worker processes")
    p.add_argument("-j", "--jobs", type=int, help="the same as N")
    p.add_argument("--bytes", default="1G", help="per vm worker")
    p.add_argument("--seconds", type=float, help="stop after this long (default: until killed)")
    args = p.parse_args(argv)
    if args.n is not None and args.jobs is not None and args.n != args.jobs:
        p.error(f"N ({args.n}) and -j ({args.jobs}) differ")
    n = args.jobs if args.jobs is not None else args.n
    if n is None:
        p.error("give the number of workers: N or -j N")
    if args.seconds is not None and args.seconds < 0:
        p.error("--seconds must be >= 0")
    if n <= 0:
        return
    target, targs = (cpu_worker, ()) if args.kind == "cpu" else (vm_worker, (parse_size(args.bytes),))
    procs = [mp.Process(target=target, args=targs, daemon=True) for _ in range(n)]
    for pr in procs:
        pr.start()

    def stop(*_):
        for pr in procs:
            pr.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.seconds is not None:
        time.sleep(args.seconds)
        stop()
    for pr in procs:
        pr.join()


if __name__ == "__main__":
    main()
