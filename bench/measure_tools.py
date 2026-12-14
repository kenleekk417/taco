#!/usr/bin/env python3
"""Measure the tools of a trace on this machine: replay them in order, without the model.

    python bench/measure_tools.py bench/traces/build_c.json --runs 3 --out $JOB_DIR/tool_times.csv \
        --trace-out $JOB_DIR/build_c.json [--cores 5-9,25-29] [--machine r5]

Each run copies the trace's repo to a new temporary folder (as the driver does), then runs every
tool command in that copy in trace order with bash, so later tools see what earlier ones built.
One CSV row per tool per run: wall seconds, user and system CPU seconds of the tool's processes,
exit code. --trace-out writes the trace with est_seconds set to the median wall time, for the
scheduler; the same machine and core set as the real runs make that estimate honest.
--cores runs the tools under taskset (the cores a tool would get from the scheduler).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.driver.trace import load_trace  # noqa: E402

COLUMNS = ["machine", "trace", "run", "turn", "cmd", "cores", "wall_s", "user_s", "sys_s", "exit_code"]


def run_once(trace, run: int, cores: str, timeout: float, machine: str):
    rows = []
    with tempfile.TemporaryDirectory(prefix="taco_measure_") as tmp:
        if trace.repo:
            src = REPO / trace.repo
            copy = Path(tmp) / "repo"
            shutil.copytree(src, copy, ignore=shutil.ignore_patterns(".git"))
        for i, turn in enumerate(trace.turns):
            call = turn.tool
            if call is None:
                continue
            cwd = (REPO / call.cwd).resolve()
            if trace.repo:
                cwd = copy / cwd.relative_to((REPO / trace.repo).resolve())
            argv = ["bash", "-c", call.cmd]
            if cores:
                argv = ["taskset", "-c", cores] + argv
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            t = time.perf_counter()
            try:
                code = subprocess.run(argv, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                code = 124
            wall = time.perf_counter() - t
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            rows.append({"machine": machine, "trace": trace.name, "run": run,
                         "turn": i, "cmd": call.cmd, "cores": cores or "all", "wall_s": round(wall, 3),
                         "user_s": round(after.ru_utime - before.ru_utime, 3),
                         "sys_s": round(after.ru_stime - before.ru_stime, 3), "exit_code": code})
            print(f"run {run} turn {i}: {wall:7.2f} s  exit {code}  {call.cmd}", file=sys.stderr, flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cores", default="", help="taskset CPU list for the tools (default: no limit)")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", required=True, help="CSV (appended, header if new)")
    ap.add_argument("--trace-out", help="write the trace with measured est_seconds here")
    ap.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0],
                    help="machine column (default: $MACHINE, set by run_queue.sh, else the short hostname)")
    a = ap.parse_args(argv)
    trace = load_trace(a.trace)
    rows = []
    for r in range(1, a.runs + 1):
        rows += run_once(trace, r, a.cores, a.timeout, a.machine)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
    med = {}
    for t in sorted({x["turn"] for x in rows}):
        med[t] = statistics.median(x["wall_s"] for x in rows if x["turn"] == t)
        print(f"turn {t}: median {med[t]:.2f} s", file=sys.stderr)
    if a.trace_out:
        data = json.loads(Path(a.trace).read_text())
        for t, s in med.items():
            data["turns"][t]["tool"]["est_seconds"] = round(s, 2)
        data["note"] = (data.get("note", "") + f" est_seconds measured by bench/measure_tools.py on "
                        f"{a.machine} (median of {a.runs}, cores {a.cores or 'all'}).").strip()
        Path(a.trace_out).write_text(json.dumps(data, indent=2) + "\n")
    codes = sorted({(x["turn"], x["exit_code"]) for x in rows if x["exit_code"] != 0})
    if codes:   # a test that fails before the fix is expected; a build that fails is not
        print(f"non-zero exit codes (turn, code): {codes}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
