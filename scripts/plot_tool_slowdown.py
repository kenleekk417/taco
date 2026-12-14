#!/usr/bin/env python
"""Plot and summarize a bench/tool_slowdown.py CSV for the decision gate (docs/workflow.md section 10).

    python scripts/plot_tool_slowdown.py results/2026-11-16_tool_slowdown.csv [--out paper/figures/x.pdf]
    # Fig. 1 (one column: the CPU-bound and memory-bound tools of run 1, and the build tool of the rerun,
    # results/2026-12-01_r4_build, against the rerun's own runs with no tool):
    python scripts/plot_tool_slowdown.py results/2026-11-25_r1/12_tool_slowdown/files/2026-11-25_tool_slowdown.csv \
        --panel lost --tools cpu,vm --also results/2026-12-01_r4_build/02_build_slowdown/files/2026-12-01_tool_slowdown.csv:build \
        --out paper/figures/tool_slowdown.pdf

Slowdown = median per-token latency with the tool / median per-token latency with no tool - 1.
Throughput lost = 1 - median tokens/s with the tool / median tokens/s with no tool (the paper's
measure, #85, #105): a slowdown of 68% is 40% of the throughput lost.
A tool placed on other CPUs (CSV column tool_cores) is its own series, e.g. "vm on 12-23,36-47".
Prints a table (median, min-max, coefficient of variation, slowdown, throughput lost) and the decision
band of the largest slowdown. The figure goes to paper/figures/<csv name>.pdf unless --out is given
(style: plot_common.py): by default two panels at the page width, tokens/s and the latency increase;
--panel lost draws one panel, the throughput lost against the tool threads, at the column width
(--width full for the page): a line through the median of the runs, every run as a dot. --tools picks the tools drawn
(e.g. cpu,vm: run 1's build tool, a llama.cpp build, keeps only about 1.6 cores busy, #88). --also CSV:TOOLS
(with --panel lost) adds tools of another CSV, each against the runs with no tool in its own CSV.
"""
import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import plot_common as pc

LOST_LABELS = {"cpu": "CPU-bound (stress-ng --cpu)", "vm": "memory-bound (stress-ng --vm)", "build": "build (make -j)"}
BANDS = [(15.0, "Go: CPU side is a main contribution (>= 15%)"),
         (5.0, "Go, lead with the combined system; CPU side as supporting result (5-15%)"),
         (float("-inf"), "Fallback: GPU side becomes the main contribution (< 5%)")]


def load(path: Path):
    groups = defaultdict(list)          # (series, tool_threads) -> [ms_per_token]
    meta = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ms = float(r["ms_per_token"])
            series = r["tool"] if r["tool_cores"] in ("same", "-") else f"{r['tool']} on {r['tool_cores']}"
            if ms == ms:                # skip nan
                groups[(series, int(r["tool_threads"]))].append(ms)
            meta = r
    return groups, meta


def band(slowdown: float) -> str:
    return next(text for lo, text in BANDS if slowdown >= lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out")
    ap.add_argument("--panel", choices=["both", "lost"], default="both",
                    help="both: tokens/s and latency increase (default); lost: throughput lost, one panel (Fig. 1)")
    ap.add_argument("--tools", help="comma-separated tools to draw, e.g. cpu,vm (default: every tool in the CSV)")
    ap.add_argument("--also", metavar="CSV:TOOLS", help="with --panel lost: more tools, from another CSV, against "
                    "that CSV's own runs with no tool (e.g. results/.../tool_slowdown.csv:build)")
    ap.add_argument("--width", choices=["full", "column"],
                    help="page or column width (default: full for both panels, column for lost)")
    args = ap.parse_args()
    path = Path(args.csv)
    groups, meta = load(path)
    if ("none", 0) not in groups:
        sys.exit("no baseline rows (tool = none) in the CSV")
    base = st.median(groups[("none", 0)])

    rows = []
    for (tool, n), ms in sorted(groups.items(), key=lambda kv: (kv[0][0] != "none", kv[0])):
        med = st.median(ms)
        cv = 100 * st.stdev(ms) / st.mean(ms) if len(ms) > 1 else float("nan")
        rows.append((tool, n, len(ms), 1000 / med, 1000 / max(ms), 1000 / min(ms), cv, 100 * (med / base - 1)))

    print(f"{path.name}: machine {meta.get('machine')}, engine {meta.get('engine')}, "
          f"CPUs {meta.get('cores')} ({meta.get('physical_cores')} physical; tools on the same CPUs unless noted), "
          f"cpu_infer {meta.get('cpu_infer')}, "
          f"cache_size {meta.get('cache_size')}")
    print(f"{'tool':<24} {'thr':>3} {'runs':>4} {'tok/s':>8} {'min-max':>15} {'CV%':>5} {'slowdown':>9} {'lost':>6}")
    for tool, n, k, med, lo, hi, cv, slow in rows:
        flag = "  <- CV > 5%, rerun off-peak" if cv == cv and cv > 5 else ""
        lost = 100 * (1 - med * base / 1000)
        print(f"{tool:<24} {n:>3} {k:>4} {med:>8.2f} {lo:>7.2f}-{hi:<7.2f} {cv:>5.1f} {slow:>8.1f}% {lost:>5.1f}%{flag}")
    tooled = [r for r in rows if r[0] != "none"]
    if args.tools:
        keep = set(args.tools.split(","))
        missing = keep - {r[0].split(" on ")[0] for r in tooled}
        if missing:
            sys.exit(f"--tools: not in the CSV: {sorted(missing)}")
        tooled = [r for r in tooled if r[0].split(" on ")[0] in keep]
    if tooled:
        worst = max(tooled, key=lambda r: r[7])
        print(f"\nlargest slowdown: {worst[7]:.1f}% ({worst[0]}, n={worst[1]})")
        print(f"decision band: {band(worst[7])}")
        for tool in sorted({r[0] for r in tooled}):
            t = [r for r in tooled if r[0] == tool]
            m = max(t, key=lambda r: r[7])
            print(f"  {tool}: up to {m[7]:.1f}% at n={m[1]} (throughput lost {100 * (1 - 1 / (1 + m[7] / 100)):.1f}%)")

    plt = pc.setup()
    if plt is None:
        print("matplotlib not installed: table only", file=sys.stderr)
        return
    base_tps = 1000 / base
    if args.panel == "lost":
        sets = [(tooled, groups, base_tps)]
        if args.also:
            csv2, _, tools2 = args.also.rpartition(":")
            groups2, meta2 = load(Path(csv2))
            same = [k for k in ("machine", "engine", "cores", "cpu_infer", "cache_size") if meta.get(k) != meta2.get(k)]
            if same or ("none", 0) not in groups2:
                sys.exit(f"--also: not comparable with {path.name}: {same or 'no baseline rows'}")
            base2 = st.median(groups2[("none", 0)])
            want = tools2.split(",")
            sets.append(([(t, n, len(ms), 1000 / st.median(ms)) for (t, n), ms in sorted(groups2.items())
                          if t.split(" on ")[0] in want], groups2, 1000 / base2))
            print(f"--also {Path(csv2).name}: {1000 / base2:.2f} tok/s with no tool (runs {len(groups2[('none', 0)])}); "
                  f"{path.name}: {base_tps:.2f}")
        lost_figure(pc, sets, args.width or "column", args.out or pc.default_out(path.stem))
        return
    fig, (ax1, ax2) = pc.figure(args.width or "full", ncols=2)
    ax1.axhline(base_tps, color=pc.GRAY, ls="--", lw=1, label="no tool")
    for tool in sorted({r[0] for r in tooled}):    # one look per tool kind, dashed on other CPUs
        t = sorted((r for r in tooled if r[0] == tool), key=lambda r: r[1])
        xs = [r[1] for r in t]
        meds = [r[3] for r in t]
        err = [[m - r[4] for m, r in zip(meds, t)], [r[5] - m for m, r in zip(meds, t)]]
        style = {**pc.tool_style(tool.split(" on ")[0]), "ls": "--" if " on " in tool else "-", "label": tool}
        ax1.errorbar(xs, meds, yerr=err, **style)
        ax2.plot(xs, [r[7] for r in t], **style)
    ax1.set(xlabel="tool threads (workers or make -j)", ylabel="decode tokens/s", ylim=(0, None))
    ax1.legend()
    for y, ls in ((5, ":"), (15, "--")):
        ax2.axhline(y, color=pc.GRAY, ls=ls, lw=0.8)
    ax2.set(xlabel="tool threads (workers or make -j)", ylabel="per-token latency increase (%)")
    fig.tight_layout()
    pc.save(fig, args.out or pc.default_out(path.stem))


def lost_figure(pc, sets, width, out) -> None:
    """One panel: throughput lost (%) against the tool threads, a line per tool through the median of the
    runs, every run drawn as a dot (#179: the interquartile bars were lopsided where the runs split in two).
    sets: one (rows, groups, tokens/s with no tool) per CSV."""
    fig, ax = pc.figure(width)
    series = [(tool, *s) for s in sets for tool in sorted({r[0] for r in s[0]}, key=lambda t: (" on " in t, t))]
    print("throughput lost (%), median [runs] :")
    for i, (tool, tooled, groups, base_tps) in enumerate(series):
        dx = (i - (len(series) - 1) / 2) * 0.15                   # -0.15, 0, +0.15 for three series
        t = sorted((r for r in tooled if r[0] == tool), key=lambda r: r[1])
        lost = [100 * (1 - r[3] / base_tps) for r in t]
        runs = [[100 * (1 - 1000 / ms / base_tps) for ms in groups[(r[0], r[1])]] for r in t]
        print(f"  {tool}: " + ", ".join(f"{r[1]} threads {m:.1f} [{' '.join(f'{u:.1f}' for u in v)}]"
                                         for r, m, v in zip(t, lost, runs)))
        kind = tool.split(" on ")[0]
        label = LOST_LABELS.get(kind, kind) + (f", on {tool.split(' on ')[1]}" if " on " in tool else "")
        style = {**pc.tool_style(kind), "ls": "--" if " on " in tool else "-", "label": label}
        ax.plot([r[1] + dx for r in t], lost, **style)
        ax.scatter([r[1] + dx for r, v in zip(t, runs) for _ in v], [u for v in runs for u in v], s=6,
                   color=style["color"], alpha=0.5, linewidths=0, zorder=3)
    ax.set_xticks(sorted({r[1] for s in sets for r in s[0]}))
    ax.set(xlabel="tool threads", ylabel="decoding throughput lost (%)", ylim=(0, None))
    ax.legend(loc="upper left")
    fig.tight_layout()
    pc.save(fig, out)


if __name__ == "__main__":
    main()
