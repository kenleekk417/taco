#!/usr/bin/env python3
"""How many CPUs a tool keeps busy, second by second (Linux, /proc/stat), over this process's CPU set.

    python bench/tool_busy.py 35 -- bash -c 'while :; do make -s -C t clean; make -s -C t -j 4; done'

Prints 5 s idle first (should be 0.0: nothing else running), then one line per second, then a
summary: the mean over 3-31 s is tool_slowdown's decode window (tool_warmup_s 3 + about 28 s of
decode, run 1), the part of a tool that Fig. 1 measures. The tool is killed at the end.
Run under the CPU set to check, e.g. `taskset -c 0-9,20-29 python bench/tool_busy.py ...`.
"""
import os
import signal
import subprocess
import sys
import time


def snap() -> dict:
    d = {}
    with open("/proc/stat") as f:
        for line in f:
            p = line.split()
            if p[0].startswith("cpu") and p[0] != "cpu":
                v = list(map(int, p[1:9]))
                d[int(p[0][3:])] = (sum(v), v[3] + v[4])          # total, idle + iowait
    return d


def sample(label: str, seconds: int, cpus: list) -> list:
    prev, vals = snap(), []
    for i in range(seconds):
        time.sleep(1)
        cur = snap()
        vals.append(sum(((cur[c][0] - prev[c][0]) - (cur[c][1] - prev[c][1]))
                        / max(1, cur[c][0] - prev[c][0]) for c in cpus))
        prev = cur
        print(f"{label} {i + 1:3d}s busy {vals[-1]:5.1f}  load1 {os.getloadavg()[0]:5.2f}", flush=True)
    return vals


def main() -> int:
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        sys.exit(__doc__)
    secs, cmd = int(sys.argv[1]), sys.argv[3:]
    cpus = sorted(os.sched_getaffinity(0))
    print(f"CPU set: {len(cpus)} logical CPUs; tool: {' '.join(cmd)}")
    idle = sample("idle", 5, cpus)
    p = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        vals = sample("tool", secs, cpus)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    win = vals[3:31]
    print(f"SUMMARY idle {mean(idle):.1f}; 3-31 s mean {mean(win):.1f} max {max(win, default=0):.1f}; "
          f"all {secs} s mean {mean(vals):.1f} busy CPUs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
