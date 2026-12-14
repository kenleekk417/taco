#!/usr/bin/env python
"""Fig. 2b: the expert cache misses, and a waiting session's KV cache sits idle (Observation 3; R2).

    python scripts/plot_hit_rate_kv_idle.py --hit-rate results/2026-11-22_r2_hit_rate.csv \\
        results/2026-11-27_r2_main/08_static_1 results/2026-11-27_r2_main/02_static_2 \\
        results/2026-11-27_r2_main/05_static_4 results/2026-11-28_r1/05_static_4

Two panels, both of unmodified HybriMoE (`static`):
(a) decode hit rate of the GPU expert cache against `--cache_size`, from a hit-rate CSV
    (roles/R2-gpu/notes/hit_rate.py: hits and lookups per layer, summed over the layers). The hit
    rate does not depend on the machine. The gray band marks the cache sizes of the agent runs.
(b) for 1, 2 and 4 sessions, the share of a run's wall time during which 0, 1, 2, ... sessions
    have a tool running, from the driver's event logs (the job folders given as arguments, one
    `events_r*.jsonl` per repeat; folders with the same number of sessions are repeats of one
    bar). A session does not decode while its tool runs, so its KV cache is on the GPU and nobody
    reads it: with k sessions in a tool, k KV caches are idle.

Prints the tables behind both panels. For (b) also: the share of a session's own time that its
tool runs, the average number of sessions in a tool, and the idle KV memory that stands for
(`--kv-mib` per session, 486 for a 16K-token context). A log whose policy is not `static` is
refused, since under tool_aware the KV cache is moved off the GPU during the tool.

Writes paper/figures/fig2b_hit_rate_kv_idle.pdf and a PNG next to it (--out to change). Without
matplotlib only the tables are printed. Uses scripts/plot_common.py for the paper's style when it
is there (#82); until then the same sizes and colors are written out below.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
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

COLUMN_IN, HEIGHT_IN, FONT_PT = 3.33, 2.2, 8
GRAY = "#7F7F7F"             # plot_common.py's color of `static`
# 0, 1, 2, 3, 4+ sessions in a tool: one gray, light to dark (the count is a magnitude)
LEVELS = ["#FFFFFF", "#BFBFBF", "#7F7F7F", "#404040", "#000000"]


# ---- (a) hit rate ----------------------------------------------------------------------------
def hit_rates(path) -> list:
    """[(cache_size, hits, lookups, hit rate in %, CPU share of the decode experts in %)],
    decode rows of a hit-rate CSV summed over the layers, by cache size."""
    acc = defaultdict(lambda: [0, 0, 0, 0])
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["phase"] != "decode":
                continue
            a = acc[int(r["cache_size"])]
            for i, col in enumerate(("hits", "lookups", "cpu_experts", "gpu_experts")):
                a[i] += int(r[col])
    if not acc:
        raise SystemExit(f"{path}: no decode rows")
    return [(size, h, n, 100 * h / n, 100 * c / (c + g) if c + g else float("nan"))
            for size, (h, n, c, g) in sorted(acc.items())]


# ---- (b) idle KV ------------------------------------------------------------------------------
def read_log(path) -> list:
    """The driver's events of one run that belong to a session, in file order."""
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("src") == "driver" and e.get("session") is not None:
                events.append(e)
    return events


def tool_windows(events: list) -> dict:
    """{session: {"life": (first turn_start, last turn_end), "tools": [(start, end), ...]}}."""
    out = {}
    open_tool = {}
    for e in events:
        s = out.setdefault(e["session"], {"life": [None, None], "tools": []})
        if e["event"] == "turn_start" and s["life"][0] is None:
            s["life"][0] = e["t"]
        elif e["event"] == "turn_end":
            s["life"][1] = e["t"]
        elif e["event"] == "tool_start":
            open_tool[e["session"]] = e["t"]
        elif e["event"] == "tool_end" and e["session"] in open_tool:
            s["tools"].append((open_tool.pop(e["session"]), e["t"]))
    return {sid: {"life": tuple(s["life"]), "tools": s["tools"]} for sid, s in out.items()
            if None not in s["life"]}


def concurrency(windows: dict) -> dict:
    """{k: share of the run's wall time with exactly k sessions in a tool}; the wall time runs
    from the first turn_start to the last turn_end of any session."""
    t0 = min(s["life"][0] for s in windows.values())
    t1 = max(s["life"][1] for s in windows.values())
    points = sorted([(a, 1) for s in windows.values() for a, b in s["tools"]] +
                    [(b, -1) for s in windows.values() for a, b in s["tools"]])
    level, last, time_at = 0, t0, defaultdict(float)
    for t, step in points:
        t = min(max(t, t0), t1)
        time_at[level] += t - last
        last, level = t, level + step
    time_at[level] += t1 - last
    wall = t1 - t0
    return {k: v / wall for k, v in sorted(time_at.items())} if wall > 0 else {}


def summarize_run(path) -> dict:
    """One run: sessions, {k: share of wall}, the mean share of a session's own time in a tool,
    the average number of sessions in a tool, and the tool durations."""
    windows = tool_windows(read_log(path))
    if not windows:
        raise SystemExit(f"{path}: no session with a turn")
    shares = concurrency(windows)
    own = [sum(b - a for a, b in s["tools"]) / (s["life"][1] - s["life"][0]) for s in windows.values()]
    return dict(sessions=len(windows), shares=shares, own=st.mean(own),
                in_tool=sum(k * v for k, v in shares.items()),
                tool_s=[b - a for s in windows.values() for a, b in s["tools"]])


def job_policy(job) -> str:
    """`policy` from the job's summary.csv ("" when there is none)."""
    try:
        with open(Path(job) / "summary.csv", newline="", encoding="utf-8") as f:
            return ";".join(sorted({r.get("policy", "") for r in csv.DictReader(f)}))
    except OSError:
        return ""


def idle_kv(jobs: list) -> dict:
    """{sessions: {"runs": n, "shares": {k: mean share}, "own": mean, "in_tool": [per run], ...}}
    over every `events_r*.jsonl` (or `events.jsonl`) of the job folders."""
    by = defaultdict(list)
    for job in jobs:
        logs = sorted(glob.glob(str(Path(job) / "events_r*.jsonl"))) or sorted(glob.glob(str(Path(job) / "events.jsonl")))
        if not logs:
            raise SystemExit(f"{job}: no events_r*.jsonl")
        for log in logs:
            run = summarize_run(log)
            by[run["sessions"]].append(run)
    out = {}
    for n, runs in sorted(by.items()):
        levels = sorted({k for r in runs for k in r["shares"]})
        out[n] = dict(runs=len(runs), shares={k: st.mean(r["shares"].get(k, 0.0) for r in runs) for k in levels},
                      own=st.mean(r["own"] for r in runs), in_tool=[r["in_tool"] for r in runs],
                      tool_s=[x for r in runs for x in r["tool_s"]])
    return out


# ---- tables and figure -----------------------------------------------------------------------
def print_tables(rates: list, idle: dict, kv_mib: float) -> None:
    if rates:
        print("(a) decode hit rate of the GPU expert cache")
        print(f"{'slots':>5} {'hits':>8} {'lookups':>8} {'hit rate':>8} {'experts on the CPU':>18}")
        for size, h, n, rate, cpu in rates:
            print(f"{size:>5} {h:>8} {n:>8} {rate:>7.1f}% {cpu:>17.1f}%")
    if idle:
        print("(b) sessions with a tool running (their KV cache is idle), share of the wall time")
        levels = sorted({k for v in idle.values() for k in v["shares"]})
        head = " ".join(f"{k:>5}" for k in levels)
        print(f"{'sessions':>8} {'runs':>4} {head} {'>= 1':>6} {'own time in a tool':>18} {'in a tool, mean':>15} "
              f"{'idle KV':>9} {'tool s, median':>14}")
        for n, v in idle.items():
            cells = " ".join(f"{100 * v['shares'].get(k, 0):>4.0f}%" for k in levels)
            mean = st.mean(v["in_tool"])
            print(f"{n:>8} {v['runs']:>4} {cells} {100 * (1 - v['shares'].get(0, 0)):>5.0f}% {100 * v['own']:>17.1f}% "
                  f"{mean:>10.2f} ({min(v['in_tool']):.2f}-{max(v['in_tool']):.2f}) {kv_mib * mean:>5.0f} MiB "
                  f"{st.median(v['tool_s']):>12.0f}")


def plot(rates: list, idle: dict, out: Path, agent_slots=(16, 33)):
    """Draw the figure; returns the files written, or [] without matplotlib."""
    if pc is not None:
        plt = pc.setup()
    else:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            plt = None
    if plt is None:
        print("matplotlib not installed: tables only", file=sys.stderr)
        return []
    from matplotlib.patches import Patch
    if pc is None:
        plt.rcParams.update({
            "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT - 1,
            "ytick.labelsize": FONT_PT - 1, "legend.fontsize": FONT_PT - 1, "pdf.fonttype": 42, "ps.fonttype": 42,
            "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "axes.spines.top": False,
            "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4, "legend.frameon": False,
            "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COLUMN_IN, HEIGHT_IN), gridspec_kw={"wspace": 0.55})

    # (a) one series, so no legend: the points carry their values
    sizes = [r[0] for r in rates]
    ax1.set_xscale("log", base=2)
    if agent_slots and agent_slots[1] > agent_slots[0]:
        ax1.axvspan(*agent_slots, color="0.93", lw=0, zorder=0)
        ax1.text((agent_slots[0] * agent_slots[1]) ** 0.5, 0.03, "agent\nruns", transform=ax1.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=FONT_PT - 2, color="0.35", linespacing=0.9)
    ax1.plot(sizes, [r[3] for r in rates], color=GRAY, marker="o", zorder=3)
    for size, _, _, rate, _ in rates:
        ax1.annotate(f"{rate:.0f}%", (size, rate), textcoords="offset points", xytext=(-3, 4), ha="right",
                     fontsize=FONT_PT - 1.5)
    ax1.set_xticks(sizes)
    ax1.set_xticklabels([str(s) for s in sizes])
    ax1.minorticks_off()
    ax1.set_xlim(sizes[0] * 0.42, sizes[-1] * 1.3)       # room for the first point's label
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("(a) expert-cache slots")
    ax1.set_ylabel("decode hit rate (%)")

    # (b) stacked: the share of the wall time with k sessions in a tool
    ns = list(idle)
    levels = sorted({k for v in idle.values() for k in v["shares"]})
    bottoms = [0.0] * len(ns)
    for k in levels:
        vals = [100 * idle[n]["shares"].get(k, 0.0) for n in ns]
        color = LEVELS[min(k, len(LEVELS) - 1)]
        ax2.bar(range(len(ns)), vals, bottom=bottoms, width=0.62, color=color, edgecolor="0.25", linewidth=0.5,
                zorder=3)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v >= 9:              # a number only where it fits
                ax2.text(i, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=FONT_PT - 1.5,
                         color="white" if k >= 2 else "black", zorder=4)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax2.set_xticks(range(len(ns)))
    ax2.set_xticklabels([str(n) for n in ns])
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.grid(axis="x", visible=False)
    ax2.set_xlabel("(b) sessions")
    ax2.set_ylabel("wall time (%)")
    handles = [Patch(facecolor=LEVELS[min(k, len(LEVELS) - 1)], edgecolor="0.25", linewidth=0.5, label=str(k))
               for k in levels]
    ax2.legend(handles=handles, title="sessions in a tool\n(idle KV caches)", title_fontsize=FONT_PT - 1.5,
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(levels), columnspacing=0.8, handlelength=1.0,
               handletextpad=0.4)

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
    ap.add_argument("jobs", nargs="+", help="result folders of static driver jobs (events_r*.jsonl), for panel (b)")
    ap.add_argument("--hit-rate", required=True, metavar="CSV", help="hit-rate CSV for panel (a)")
    ap.add_argument("--kv-mib", type=float, default=486.0, help="GPU memory of one session's KV cache")
    ap.add_argument("--agent-slots", nargs=2, type=float, default=(16, 33), metavar=("LO", "HI"),
                    help="cache sizes of the agent runs, drawn as a gray band in (a) (0 0: no band)")
    ap.add_argument("--any-policy", action="store_true", help="also take logs whose policy is not static")
    ap.add_argument("-o", "--out", default=str(REPO / "paper" / "figures" / "fig2b_hit_rate_kv_idle.pdf"))
    args = ap.parse_args(argv)

    wrong = [(job, p) for job in args.jobs for p in [job_policy(job)] if p and p != "static"]
    if wrong and not args.any_policy:
        for job, p in wrong:
            print(f"{job}: policy {p}, not static (the KV cache is not on the GPU during its tool); "
                  "--any-policy to take it anyway", file=sys.stderr)
        return 1
    rates = hit_rates(args.hit_rate)
    idle = idle_kv(args.jobs)
    print_tables(rates, idle, args.kv_mib)
    plot(rates, idle, Path(args.out), tuple(args.agent_slots))
    return 0


if __name__ == "__main__":
    sys.exit(main())
