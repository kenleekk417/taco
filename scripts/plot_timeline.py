#!/usr/bin/env python3
"""Timeline of one or more driver runs from their event logs (R1; Fig. 7 without Nsight, #77).

    python scripts/plot_timeline.py results/2026-11-25_r1b/02_static_2_once/events.jsonl \
        results/2026-11-25_r1b/03_tool_aware_2_once/events.jsonl --labels static tool_aware \
        -o paper/figures/timeline.pdf

One panel per log, same time axis (minutes from the log's first driver event):
- per session, a row with its model turns (dark) and tool calls (light, with the physical cores the
  scheduler gave the tool, e.g. "4c"; no label: the tool shares every core), and under it a thin bar
  while the session's KV is off the GPU (kv_offload_done -> kv_prefetch_done);
- under the sessions, the expert threads (left axis) and the expert-cache slots (right axis) over
  time, from expert_threads_set and cache_resize_done. Only changes are logged, so the value before
  the first change comes from the driver's diag file next to the log (`<log>.diag.json`:
  cpu_status.active_threads, gpu_status.cache_slots, taken after loading, before the first turn);
  --threads0 / --slots0 override it. Without either, the line starts at the first change (a warning
  says so), which draws the first segment wrong (R4 on #84).
Writes a PDF and a PNG next to it. Needs matplotlib.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Okabe-Ito, readable in grayscale with the hatches below
TURN, TOOL, KV, THREADS, SLOTS = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9"


def load_lines(lines) -> List[dict]:
    ev = [json.loads(x) for x in lines if x.strip()]
    ev.sort(key=lambda e: e["t"])
    return ev


def load(path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return load_lines(f)


def intervals(ev: List[dict]) -> dict:
    """{'t0', 't1', 'sessions': {s: {'turns': [(a, b)], 'tools': [(a, b, cores)], 'kv_away': [(a, b)]}},
    'threads': [(t, n)], 'slots': [(t, n)]}, times in seconds from the first driver event."""
    drv = [e for e in ev if e["src"] == "driver"]
    if not drv:
        raise ValueError("no driver events: not a driver run (a preflight log?)")
    t0 = drv[0]["t"]
    t1 = max(e["t"] for e in ev) - t0
    ses: Dict[int, dict] = defaultdict(lambda: {"turns": [], "tools": [], "kv_away": []})
    open_turn, open_tool, cores, away = {}, {}, {}, {}
    threads, slots = [], []
    for e in ev:
        s, t, name, src = e.get("session"), e["t"] - t0, e["event"], e["src"]
        if src == "driver" and name == "turn_start":
            open_turn[s] = t
        elif src == "driver" and name == "turn_end" and s in open_turn:
            ses[s]["turns"].append((open_turn.pop(s), t))
        elif src == "driver" and name == "tool_start":
            open_tool[s], cores[s] = t, None
        elif src == "sched" and name == "decision" and e.get("unit") == "tool_cores" and s in open_tool:
            cores[s] = int(e.get("value") or 0) or None
        elif src == "driver" and name == "tool_end" and s in open_tool:
            ses[s]["tools"].append((open_tool.pop(s), t, cores.pop(s, None)))
        elif src == "gpu" and name == "kv_offload_done" and (e.get("value") or 0) > 0:
            away[s] = t
        elif src == "gpu" and name == "kv_prefetch_done" and s in away:
            ses[s]["kv_away"].append((away.pop(s), t))
        elif src == "cpu" and name == "expert_threads_set":
            threads.append((t, e.get("value")))
        elif src == "gpu" and name == "cache_resize_done":
            slots.append((t, e.get("value")))
    for s, a in away.items():
        ses[s]["kv_away"].append((a, t1))
    return {"t0": t0, "t1": t1, "sessions": dict(sorted(ses.items())), "threads": threads, "slots": slots}


def start_values(log) -> Tuple[Optional[float], Optional[float]]:
    """(expert threads, cache slots) before the run, from the driver's `<log>.diag.json`
    (written after loading, before the first turn), or None where it is missing."""
    try:
        with open(str(log) + ".diag.json", encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None, None
    return (d.get("cpu_status") or {}).get("active_threads"), (d.get("gpu_status") or {}).get("cache_slots")


def steps(points, start: Optional[float], t_end: float):
    """x, y of a step line from (t, value) changes, starting at `start` (or the first value)."""
    pts = [(t, v) for t, v in points if v is not None]
    if start is None and not pts:
        return [], []
    y0 = start if start is not None else pts[0][1]
    xs, ys = [0.0], [y0]
    for t, v in pts:
        xs += [t, t]
        ys += [ys[-1], v]
    xs.append(t_end)
    ys.append(ys[-1])
    return xs, ys


def plot(logs: List[str], labels: List[str], out: str, threads0: Optional[float], slots0: Optional[float],
         width: float = 7.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    matplotlib.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    data = [intervals(load(p)) for p in logs]
    starts = []                              # (threads, slots) before the first change, per log
    for p in logs:
        thr, slt = start_values(p)
        thr = threads0 if threads0 is not None else thr
        slt = slots0 if slots0 is not None else slt
        for name, v in (("expert threads", thr), ("cache slots", slt)):
            if v is None:
                print(f"warning: {p}: no start value for {name} (no .diag.json, no flag): "
                      "the line starts at the first change", file=sys.stderr)
        starts.append((thr, slt))
    t_end = max(d["t1"] for d in data) / 60
    # the same y range in every panel, so the panels compare at a glance
    all_thr = [v for d in data for _, v in d["threads"] if v is not None] + [t for t, _ in starts if t is not None]
    all_slt = [v for d in data for _, v in d["slots"] if v is not None] + [s for _, s in starts if s is not None]
    thr_lim = (0, max(all_thr, default=1) + 1)
    slt_lim = (min(all_slt, default=0) - 2, max(all_slt, default=1) + 2)
    heights = []
    for d in data:
        heights += [0.45 * len(d["sessions"]) + 0.3, 0.7]
    fig, axes = plt.subplots(len(heights), 1, figsize=(width, sum(heights) + 0.6), sharex=True,
                             gridspec_kw={"height_ratios": heights})
    for k, (d, label, (thr0, slt0)) in enumerate(zip(data, labels, starts)):
        ax, axc = axes[2 * k], axes[2 * k + 1]
        names = list(d["sessions"])
        for row, s in enumerate(names):
            y = len(names) - 1 - row
            v = d["sessions"][s]
            ax.broken_barh([(a / 60, (b - a) / 60) for a, b in v["turns"]], (y + 0.3, 0.55), color=TURN)
            ax.broken_barh([(a / 60, (b - a) / 60) for a, b, _ in v["tools"]], (y + 0.3, 0.55),
                           color=TOOL, hatch="//", edgecolor="white", linewidth=0)
            for a, b, c in v["tools"]:
                if c and (b - a) / 60 > 0.15:
                    ax.text((a + b) / 120, y + 0.575, f"{c}c", ha="center", va="center", fontsize=6)
            ax.broken_barh([(a / 60, (b - a) / 60) for a, b in v["kv_away"]], (y + 0.08, 0.14), color=KV)
        ax.set_yticks([len(names) - 1 - r + 0.575 for r in range(len(names))])
        ax.set_yticklabels([f"session {s}" for s in names])
        ax.set_ylim(0, len(names))
        ax.set_title(label, loc="left", fontsize=8, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        x, y = steps(d["threads"], thr0, d["t1"])
        if x:
            axc.step([t / 60 for t in x], y, where="post", color=THREADS, linewidth=1)
        axc.set_ylim(*thr_lim)
        axc.set_ylabel("expert\nthreads", color=THREADS, fontsize=7)
        axc.spines[["top"]].set_visible(False)
        axs = axc.twinx()
        x, y = steps(d["slots"], slt0, d["t1"])
        if x:
            axs.step([t / 60 for t in x], y, where="post", color=SLOTS, linewidth=1, linestyle="--")
        axs.set_ylim(*slt_lim)
        axs.set_ylabel("cache\nslots", color=SLOTS, fontsize=7)
        axs.spines[["top"]].set_visible(False)
    axes[-1].set_xlim(0, t_end)
    axes[-1].set_xlabel("time (min)")
    fig.legend(handles=[Patch(color=TURN, label="model turn"),
                        Patch(facecolor=TOOL, hatch="//", edgecolor="white", label="tool (cores given)"),
                        Patch(color=KV, label="KV off the GPU")],
               loc="upper right", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out.with_suffix('.pdf')} and .png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="events.jsonl of driver runs, one panel each")
    ap.add_argument("--labels", nargs="+", help="panel titles (default: the log's folder name)")
    ap.add_argument("-o", "--out", default="timeline.pdf")
    ap.add_argument("--threads0", type=float, help="expert threads before the first change (default: the log's .diag.json)")
    ap.add_argument("--slots0", type=float, help="cache slots before the first resize (default: the log's .diag.json)")
    ap.add_argument("--width", type=float, default=7.0, help="inches (7 = ACM two columns, 3.33 = one)")
    a = ap.parse_args(argv)
    labels = a.labels or [Path(p).parent.name for p in a.logs]
    if len(labels) != len(a.logs):
        ap.error("give one label per log")
    plot(a.logs, labels, a.out, a.threads0, a.slots0, a.width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
