#!/usr/bin/env python3
"""Upper bound on what the CPU side of tool_aware can save, from the tool-slowdown data (Fig. 1).

    python bench/gain_bound.py results/2026-11-16_tool_slowdown.csv [--tokens 150]

Model (two sessions on one engine, decode serialized by the engine lock): one session's tool
overlaps the other session's decode for at most min(W, D) seconds, where W is a session's total tool
time and D its total decode time. During the overlap, decode is slower by s (ms per token with the
tool on the same CPUs, over ms per token with no tool, minus 1). If tool_aware removed all of that
slowdown, the share of wall time saved would be f*s / (1 + f*s) with f = min(W, D) / D.

Two bounds per tool: s from "same CPUs" (everything recoverable), and s minus the slowdown with the
tool on the other NUMA node (what full core isolation recovers; the rest is memory bandwidth and
cannot be won back by giving the tool other cores). The CPU side of the GPU split (HSS) and the
GPU side (bigger expert cache) are not in this bound.
"""
import argparse
import csv
import statistics

TRACES = {"toy_c": (2.6, 5), "build_c": (331.7, 7)}   # total est tool seconds (build_c: measured, run 1), model turns


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--tokens", type=float, default=150, help="decoded tokens per turn (mean)")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.csv)))
    base = statistics.median(float(x["ms_per_token"]) for x in rows if x["tool"] == "none")
    other = {x["tool_cores"] for x in rows if x["tool_cores"] not in ("same", "-")}

    def slow(tool, th, cores):
        v = [float(x["ms_per_token"]) for x in rows
             if x["tool"] == tool and x["tool_threads"] == th and x["tool_cores"] in cores]
        return statistics.median(v) / base - 1 if v else float("nan")

    tok_s = 1000 / base
    print(f"no tool: {base:.0f} ms/token ({tok_s:.2f} tokens/s)")
    print("trace    tool       W s    D s   W/D   bound (same CPUs)   bound (isolation only)")
    for name, (w, turns) in TRACES.items():
        d = turns * a.tokens / tok_s
        f = min(w, d) / d
        for tool in sorted({x["tool"] for x in rows} - {"none"}):
            for th in ("4",):
                s_same, s_other = slow(tool, th, {"same"}), slow(tool, th, other)
                g = lambda s: f * s / (1 + f * s) * 100
                print(f"{name:8s} {tool:5s} {th:>2}  {w:6.0f} {d:6.0f} {w / d:5.2f}   {g(s_same):6.1f}%"
                      f"              {g(s_same - s_other):6.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
