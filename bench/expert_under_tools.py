#!/usr/bin/env python
"""One CPU MoE layer, timed call by call, while the agent trace's real tools run beside it (R3).

    python bench/expert_under_tools.py --trace bench/traces/build_c_heavy.json --repo $JOB_DIR/c_build \\
        --csv $JOB_DIR/expert_under_tools.csv [--placement shared|apart] [--experts 1] [--rounds 3]
    python bench/expert_under_tools.py --summary x.csv

Like APTO's Fig. 2(b), which times one expert on the CPU while four agent workers replay coding-agent
traces, but with the decode case of HybriMoE on our server: the CPU expert pool of
src/cpu/shared_vs_partitioned.py (random Q4_K/Q6_K weights in DeepSeek-V2-Lite's shapes, `--experts`
CPU experts per layer, a `--gap-ms` pause per layer for the GPU part of a step) runs layer after
layer, and the trace's tools run one after another, in trace order, in a copy of the repository:
the same commands the agent runs (make -j10, the memory-heavy tests, the clean rebuild).

Each layer call is labelled by the tool running when it started (`none` before the first tool and
between tools). Per round: `--alone-s` of layers with no tool, then every tool of the trace. Placement:
    shared  experts and tools on every CPU of this process (HybriMoE today)
    apart   the tool on the top `--tool-cores` physical cores (both hyperthreads), the experts on
            the rest (what TACO's CPU side gives a tool that gets cores)
Output: one CSV row per tool, round and placement: layers, mean / p50 / p75 / p90 / p99 / max in ms,
and the tool's wall time. --summary prints the slowdown against `none` per tool (median over rounds).
Needs cpuinfer_ext with set_cores (our HybriMoE fork) and Linux.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "cpu"))

COLUMNS = ["commit", "machine", "time", "round", "placement", "experts", "expert_threads", "tool", "tool_s",
           "layers", "mean_ms", "p50_ms", "p75_ms", "p90_ms", "p99_ms", "max_ms", "expert_cores", "tool_cores"]
SHORT = 0.5          # tools shorter than this (grep, a one-line sed) give too few layers to count


def pct(xs: List[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))] if s else float("nan")


def stats(xs: List[float]) -> Dict[str, float]:
    if not xs:
        return dict(layers=0, mean_ms="", p50_ms="", p75_ms="", p90_ms="", p99_ms="", max_ms="")
    return dict(layers=len(xs), mean_ms=round(statistics.fmean(xs), 4), p50_ms=round(pct(xs, .5), 4),
                p75_ms=round(pct(xs, .75), 4), p90_ms=round(pct(xs, .9), 4), p99_ms=round(pct(xs, .99), 4),
                max_ms=round(max(xs), 4))


def label(samples, windows) -> Dict[str, List[float]]:
    """samples: (start time, ms); windows: (name, start, end). The tool running at a sample's start,
    else 'none'."""
    out: Dict[str, List[float]] = defaultdict(list)
    for t, ms in samples:
        name = "none"
        for n, a, b in windows:
            if a <= t < b:
                name = n
                break
        out[name].append(ms)
    return out


def trace_tools(path: str) -> List[dict]:
    data = json.loads(Path(path).read_text())
    return [t["tool"] for t in data["turns"] if t.get("tool")]


def tool_name(t: dict, i: int) -> str:
    return f"{i}:{t.get('name') or t['cmd'].split()[0]}"


def summary(path: str) -> str:
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["layers"] and int(r["layers"]) > 0:
            by[r["placement"]][r["tool"]].append(r)
    lines = ["| placement | tool | rounds | layers | mean ms | p75 ms | p99 ms | mean vs none | p99 vs none | tool s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for pl, tools in sorted(by.items()):
        base = tools.get("none")
        bm = statistics.median(float(r["mean_ms"]) for r in base) if base else float("nan")
        b99 = statistics.median(float(r["p99_ms"]) for r in base) if base else float("nan")
        for tool, rs in sorted(tools.items(), key=lambda kv: (kv[0] != "none", kv[0])):
            m = statistics.median(float(r["mean_ms"]) for r in rs)
            p75 = statistics.median(float(r["p75_ms"]) for r in rs)
            p99 = statistics.median(float(r["p99_ms"]) for r in rs)
            ts = [float(r["tool_s"]) for r in rs if r["tool_s"]]
            lines.append(f"| {pl} | {tool} | {len(rs)} | {sum(int(r['layers']) for r in rs)} | {m:.3f} | {p75:.3f} | "
                         f"{p99:.3f} | {m / bm:.2f}x | {p99 / b99:.2f}x | "
                         f"{(statistics.median(ts) if ts else float('nan')):.1f} |")
    return "\n".join(lines)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace", default=str(REPO / "bench/traces/build_c_heavy.json"))
    ap.add_argument("--repo", help="a copy of the trace's repository, e.g. of bench/toy_repos/c_build, "
                                   "outside $JOB_DIR (tools run on a fresh copy, <repo>_work, every round)")
    ap.add_argument("--csv")
    ap.add_argument("--summary", metavar="CSV")
    ap.add_argument("--placement", choices=("shared", "apart"), default="shared")
    ap.add_argument("--tool-cores", type=int, default=8, help="physical cores for the tool with --placement apart")
    ap.add_argument("--expert-threads", type=int, default=7, help="compute threads (cpu_infer 8 runs 7)")
    ap.add_argument("--experts", type=int, default=1, help="CPU experts per layer (HSS gives decode 1)")
    ap.add_argument("--gap-ms", type=float, default=0.5)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--alone-s", type=float, default=20.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tool-timeout-s", type=float, default=600)
    ap.add_argument("--ext")
    ap.add_argument("--machine", default=os.environ.get("MACHINE", ""))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.summary:
        print(summary(a.summary))
        return 0
    if not a.csv or not a.repo:
        print("error: --csv and --repo are required", file=sys.stderr)
        return 2
    if not hasattr(os, "sched_getaffinity") or shutil.which("taskset") is None:
        print("needs Linux and taskset", file=sys.stderr)
        return 2
    import shared_vs_partitioned as svp
    me = sorted(os.sched_getaffinity(0))
    groups = svp.physical_groups(me)
    if a.placement == "apart":
        if len(groups) - a.tool_cores < 2:
            print(f"error: {len(groups)} physical cores, --tool-cores {a.tool_cores} leaves under 2", file=sys.stderr)
            return 2
        exp = sorted(c for g in groups[:-a.tool_cores] for c in g)
        tool = sorted(c for g in groups[-a.tool_cores:] for c in g)
    else:
        exp = tool = me
    if a.expert_threads + 1 > len(exp):
        print(f"error: {a.expert_threads} expert threads + 1 do not fit {len(exp)} CPUs "
              f"(use --expert-threads {len(exp) - 1} or fewer, or fewer --tool-cores)", file=sys.stderr)
        return 2
    if a.ext:
        sys.path.insert(0, a.ext)
    import torch
    import cpuinfer_ext

    torch.manual_seed(0)
    pool = cpuinfer_ext.CPUInfer(a.expert_threads + 1)
    if not hasattr(pool, "set_cores"):
        print("error: cpuinfer_ext has no set_cores; build our HybriMoE fork (thread cap)", file=sys.stderr)
        return 2
    layers = []
    for _ in range(a.layers):
        g, u, d = (torch.randint(0, 256, (int(svp.EXPERT_NUM * svp.INTER * svp.HIDDEN * svp.BYTES[t]),),
                                 dtype=torch.uint8) for t in (svp.Q4_K, svp.Q4_K, svp.Q6_K))
        cfg = cpuinfer_ext.moe.MOEConfig(svp.EXPERT_NUM, svp.TOP_K, svp.HIDDEN, svp.INTER, svp.STRIDE, svp.GMIN,
                                         svp.GMAX, g.data_ptr(), u.data_ptr(), d.data_ptr(), svp.Q4_K, svp.Q4_K,
                                         svp.Q6_K, svp.BF16)
        layers.append((cpuinfer_ext.moe.MOE(cfg), g, u, d))
    k = a.experts
    inp = torch.randn((1, svp.HIDDEN), dtype=torch.bfloat16).contiguous()
    out = torch.zeros((1, svp.HIDDEN), dtype=torch.bfloat16).contiguous()
    ids = torch.randperm(svp.EXPERT_NUM)[:k].view(1, k).to(torch.int64).contiguous()
    wts = torch.rand((1, k), dtype=torch.float32).contiguous()
    sizes = torch.full((1,), k, dtype=torch.int64).contiguous()
    os.sched_setaffinity(0, set(exp))
    if not pool.set_cores(svp.format_cores(exp)):
        raise SystemExit(f"set_cores rejected {svp.format_cores(exp)}")
    gap, nl = a.gap_ms / 1000, len(layers)
    samples, stop = [], threading.Event()

    def run_layers():
        i = 0
        while not stop.is_set():
            s = time.perf_counter()
            pool.submit(layers[i % nl][0].forward(1, k, sizes.data_ptr(), ids.data_ptr(), wts.data_ptr(),
                                                  inp.data_ptr(), out.data_ptr()))
            pool.sync()
            samples.append((s, (time.perf_counter() - s) * 1e3))
            i += 1
            if gap:
                time.sleep(gap)

    for i in range(50):                                  # warm-up, threads re-pin at the first jobs
        pool.submit(layers[i % nl][0].forward(1, k, sizes.data_ptr(), ids.data_ptr(), wts.data_ptr(),
                                              inp.data_ptr(), out.data_ptr()))
        pool.sync()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                            text=True).stdout.strip() or "?"
    tools = trace_tools(a.trace)
    new = not os.path.exists(a.csv) or os.path.getsize(a.csv) == 0
    f = open(a.csv, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    if new:
        w.writeheader()
    worker = threading.Thread(target=run_layers, daemon=True)
    worker.start()
    try:
        for rnd in range(a.rounds):
            # every round on a fresh copy of the repository (not timed): the trace edits a file
            # (sed) and builds it, so a reused tree would neither build from scratch nor edit
            work = a.repo.rstrip("/") + "_work"
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(a.repo, work)
            samples.clear()
            windows, tool_s = [], {}
            time.sleep(a.alone_s)
            for i, t in enumerate(tools):
                name = tool_name(t, i)
                cmd = ["taskset", "-c", svp.format_cores(tool), "/bin/bash", "-c", t["cmd"]]
                t0 = time.perf_counter()
                p = subprocess.run(cmd, cwd=work, capture_output=True,
                                   timeout=a.tool_timeout_s)
                t1 = time.perf_counter()
                windows.append((name, t0, t1))
                tool_s[name] = t1 - t0
                print(f"round {rnd} {a.placement}: {name} {t1 - t0:.1f} s (exit {p.returncode})", flush=True)
            got = label(list(samples), windows)
            for name in ["none"] + [tool_name(t, i) for i, t in enumerate(tools)]:
                xs = got.get(name, [])
                if name != "none" and tool_s.get(name, 0) < SHORT:
                    continue
                w.writerow(dict(commit=commit, machine=a.machine, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                round=rnd, placement=a.placement, experts=k, expert_threads=a.expert_threads,
                                tool=name, tool_s=round(tool_s.get(name, 0), 2) if name != "none" else "",
                                expert_cores=svp.format_cores(exp), tool_cores=svp.format_cores(tool),
                                **stats(xs)))
            f.flush()
    finally:
        stop.set()
        worker.join()
        f.close()
    print(summary(a.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
