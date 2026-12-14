#!/usr/bin/env python
"""Decode speed against the expert-cache size, from bench/sweep.py CSVs (R2): the table, and a figure.

    python scripts/plot_cache_size.py \\
        results/2026-11-27_r9_r2_allgpu/02_all_gpu_sweep/sweep_all_gpu.csv \\
        --check results/2026-11-26_r2/04_sweep_gpu_mem_static/sweep_gpu_mem_static.csv

In the paper these numbers are drawn by scripts/plot_scaling.py, panel (c) of Fig. scaling, which takes
load() and summary() from here; roles/R4-experiments/notes/check_eval_numbers.py uses the same two.
The figure this script writes itself (fig5b_cache_size, the paper's Fig. 5b until the #179 revision
of 12/04) is not in the paper any more.

That figure: one panel per tool, a group of bars per `--cache_size` (slots per layer), one bar per
variant, the median of the runs. Under every tick is the GPU memory the process had reserved at that
size (CSV column gpu_reserved_gib).
- gray = `static` (unmodified HybriMoE); blue, hatched = `all_gpu` (no decode expert on the CPU,
  issue #85).
`--check` CSVs are the same sweep from another night. They are printed, not drawn: two nights differ
by up to 4% at the same point, as much as `all_gpu` differs from `static`.
Its y axis starts at 4 tokens/s and it draws no range of the runs, so a bar's height overstates the
effects (2 to 10%). Do not put it into the paper as it is; panel (c) of plot_scaling.py draws points
with the range instead.

Prints the table behind the figure: tokens/s, ms per token, the tool's slowdown as throughput lost
(1 - tokens/s with the tool / tokens/s without, the paper's definition, issue #85), the CPU share
of the decode experts, and `all_gpu` against `static` with whether their runs overlap (we claim a
difference only where they do not). Exit code 1 if an `all_gpu` row has an expert on the CPU: such
rows are not valid.

Writes paper/figures/fig5b_cache_size.pdf and a PNG next to it (--out to change). Without
matplotlib only the table is printed. Uses scripts/plot_common.py for the paper's style when it
is there (#82); until then the same sizes and colors are written out below.
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import plot_common as pc
except ImportError:          # before #82 is merged
    pc = None

VARIANTS = {"static": "HybriMoE", "all_gpu": "no expert on the CPU"}     # drawn in this order
# plot_common.py's sizes and tool colors (Okabe-Ito), used only while that file is missing
FALLBACK_TOOLS = {"none": ("#7F7F7F", "o"), "build": ("#009E73", "s"), "cpu": ("#D55E00", "^"),
                  "vm": ("#CC79A7", "D")}
COLUMN_IN, HEIGHT_IN, FONT_PT = 3.33, 2.2, 8


def load(path) -> list:
    """Rows of a bench/sweep.py CSV whose sweep is cache_size, with numbers as numbers."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("sweep") != "cache_size":
                continue
            tps = float(r["decode_tok_s"])
            if tps != tps:              # nan: a run that failed
                continue
            rows.append(dict(r, slots=int(r["value"]), tps=tps, cpu=float(r["cpu_experts"]),
                             gpu=float(r["gpu_experts"]), gib=float(r["gpu_reserved_gib"] or "nan")))
    if not rows:
        raise SystemExit(f"{path}: no rows with sweep = cache_size")
    return rows


def invalid(rows: list) -> list:
    """`all_gpu` rows that had an expert on the CPU."""
    return [r for r in rows if r["variant"] == "all_gpu" and r["cpu"] != 0]


def summary(rows: list) -> list:
    """One dict per (variant, tool, slots): runs, median / min / max tokens/s, ms per token, GiB,
    the CPU share of the decode experts, and the tool's slowdown as throughput lost in percent
    (None for tool = none, or when the point has no rows without a tool)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["variant"], r["tool"], r["slots"])].append(r)
    med = {k: st.median(r["tps"] for r in v) for k, v in groups.items()}
    out = []
    for (variant, tool, slots), v in sorted(groups.items(), key=lambda kv: (
            list(VARIANTS).index(kv[0][0]) if kv[0][0] in VARIANTS else 99, kv[0][1] != "none", kv[0][1], kv[0][2])):
        tps = [r["tps"] for r in v]
        cpu, gpu = sum(r["cpu"] for r in v), sum(r["gpu"] for r in v)
        base = med.get((variant, "none", slots))
        out.append(dict(variant=variant, tool=tool, slots=slots, runs=len(v), tps=med[(variant, tool, slots)],
                        lo=min(tps), hi=max(tps), ms=1000 / med[(variant, tool, slots)],
                        gib=st.median(r["gib"] for r in v),
                        cpu_share=100 * cpu / (cpu + gpu) if cpu + gpu else float("nan"),
                        lost=None if tool == "none" or not base else 100 * (1 - med[(variant, tool, slots)] / base)))
    return out


def compare(rows: list, a: str = "static", b: str = "all_gpu") -> list:
    """(slots, tool, percent by which b's median tokens/s is above a's, do their runs overlap)
    for every point both variants have."""
    s = {(p["variant"], p["tool"], p["slots"]): p for p in summary(rows)}
    out = []
    for (variant, tool, slots), pa in s.items():
        pb = s.get((b, tool, slots))
        if variant != a or pb is None:
            continue
        out.append((slots, tool, 100 * (pb["tps"] / pa["tps"] - 1), pa["lo"] <= pb["hi"] and pb["lo"] <= pa["hi"]))
    return sorted(out, key=lambda x: (x[1] != "none", x[1], x[0]))


def print_table(path, rows: list) -> None:
    first = rows[0]
    tokens = sorted({r["tokens"] for r in rows})
    print(f"{Path(path).name}: machine {first.get('machine')}, commit {first.get('commit')}, "
          f"cpu_infer {first.get('cpu_infer')}, {'/'.join(tokens)} tokens per run")
    print(f"{'variant':<9} {'tool':<6} {'slots':>5} {'GiB':>5} {'runs':>4} {'tok/s':>6} {'min-max':>13} "
          f"{'ms/token':>8} {'lost':>6} {'CPU experts':>11}")
    for p in summary(rows):
        lost = "" if p["lost"] is None else f"{p['lost']:.1f}%"
        print(f"{p['variant']:<9} {p['tool']:<6} {p['slots']:>5} {p['gib']:>5.2f} {p['runs']:>4} {p['tps']:>6.2f} "
              f"{p['lo']:>6.2f}-{p['hi']:<6.2f} {p['ms']:>8.1f} {lost:>6} {p['cpu_share']:>10.1f}%")
    cmp_rows = compare(rows)
    if cmp_rows:
        print("all_gpu against static (median tokens/s; a difference counts only where the runs do not overlap):")
        for slots, tool, pct, overlap in cmp_rows:
            print(f"  {tool:<6} {slots:>3} slots: {pct:+5.1f}%  {'runs overlap' if overlap else 'separate'}")


def _style(plt):
    """(figure, axes, {tool: (color, marker)} lookup) in the paper's style."""
    if pc is not None:
        fig, ax = pc.figure()

        def tool(name):
            s = pc.tool_style(name)
            return s["color"], s["marker"]
        return fig, ax, tool
    plt.rcParams.update({
        "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT - 1,
        "ytick.labelsize": FONT_PT - 1, "legend.fontsize": FONT_PT - 1, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    fig, ax = plt.subplots(figsize=(COLUMN_IN, HEIGHT_IN))
    return fig, ax, lambda name: FALLBACK_TOOLS.get(name, ("#0072B2", "v"))


VARIANT_LOOK = {"static": ("#7F7F7F", ""), "all_gpu": ("#56B4E9", "//")}   # bar color, hatch (#179)


def plot(main_rows: list, check_rows: list, out: Path, tools=None, agent_slots=(16, 33)):
    """Grouped bars (#179, Apto's style): one panel per tool, a group per cache size, one bar per variant
    (median of the runs, no whiskers), y from 4 tokens/s. check_rows are printed, not drawn."""
    if pc is None:
        print("plot_common.py missing: table only", file=sys.stderr)
        return []
    plt = pc.setup()
    if plt is None:
        print("matplotlib not installed: table only", file=sys.stderr)
        return []
    from matplotlib.patches import Patch

    pts = summary(main_rows)
    tools = tools or sorted({p["tool"] for p in pts}, key=lambda t: (t != "none", t))
    variants = [v for v in VARIANTS if any(p["variant"] == v for p in pts)]
    slots = sorted({p["slots"] for p in pts})
    gib = {s: st.median(p["gib"] for p in pts if p["slots"] == s) for s in slots}
    fig, axes = pc.figure("column", 1.75, ncols=len(tools), sharey=True)
    axes = list(axes) if len(tools) > 1 else [axes]
    width = 0.8 / len(variants)
    for ax, tool in zip(axes, tools):
        band = []   # #179 review: no agent-runs band (the caption names the agent runs' size)
        if band:
            ax.axvspan(band[0] - 0.5, band[-1] + 0.5, color="0.93", lw=0, zorder=0)
            ax.text((band[0] + band[-1]) / 2, 0.99, "agent runs", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=FONT_PT - 2, color="0.35")
        for vi, variant in enumerate(variants):
            color, hatch = VARIANT_LOOK.get(variant, ("#0072B2", ""))
            for i, sl in enumerate(slots):
                q = next((q for q in pts if q["variant"] == variant and q["tool"] == tool and q["slots"] == sl), None)
                if q is None:
                    continue
                x = i + (vi - (len(variants) - 1) / 2) * width
                ax.bar([x], [q["tps"]], width=width, color=color, hatch=hatch, edgecolor="black", linewidth=0.5,
                       zorder=2)
        ax.set_xticks(range(len(slots)))
        ax.set_xticklabels([f"{s}" + chr(10) + f"{gib[s]:.1f}" for s in slots], fontsize=FONT_PT - 2)
        ax.set_title("no tool" if tool == "none" else f"{tool} tool", fontsize=FONT_PT - 1, pad=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(4, 5.7)
    axes[0].set_ylabel("decode tokens/s")
    fig.supxlabel("expert-cache slots per layer / GiB reserved", fontsize=FONT_PT, y=0.02)
    fig.legend(handles=[Patch(facecolor=VARIANT_LOOK[v][0], hatch=VARIANT_LOOK[v][1], edgecolor="black",
                              linewidth=0.5, label=VARIANTS[v]) for v in variants],
               loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=len(variants), columnspacing=1.2)
    fig.tight_layout(w_pad=0.5)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for path in (out, out.with_suffix(".png")) if out.suffix == ".pdf" else (out,):
        fig.savefig(path, dpi=300)
        print(f"figure: {path}")
        written.append(path)
    plt.close(fig)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", help="the sweep the figure shows (bench/sweep_all_gpu.sh or sweep_gpu_mem.sh)")
    ap.add_argument("--check", nargs="+", default=[], metavar="CSV", help="the same sweep from other nights")
    ap.add_argument("--tools", nargs="+", help="tools to draw (default: every tool of the first CSV)")
    ap.add_argument("--agent-slots", nargs=2, type=float, default=(16, 33), metavar=("LO", "HI"),
                    help="slots the agent runs use, drawn as a gray band (0 0: no band)")
    ap.add_argument("-o", "--out", default=str(REPO / "paper" / "figures" / "fig5b_cache_size.pdf"))
    args = ap.parse_args(argv)

    main_rows = load(args.csv)
    print_table(args.csv, main_rows)
    check_rows = []
    for path in args.check:
        rows = load(path)
        print()
        print_table(path, rows)
        check_rows += rows
    bad = invalid(main_rows + check_rows)
    if bad:
        print(f"\nNOT VALID: {len(bad)} all_gpu rows have experts on the CPU (cpu_experts > 0); no figure",
              file=sys.stderr)
        return 1
    plot(main_rows, check_rows, Path(args.out), args.tools, tuple(args.agent_slots))
    return 0


if __name__ == "__main__":
    sys.exit(main())
