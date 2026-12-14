#!/usr/bin/env python
"""Fig. 2a: the tool profile of a trace, from bench/measure_tools.py CSVs.

    python scripts/plot_tool_profile.py results/<queue>/08_measure_tools/files/tool_times.csv \
        [results/<queue>/09_measure_tools_part/files/tool_times_part.csv] [--out paper/figures/tool_profile.pdf] [--width column]

Per tool call (one trace turn): median wall time over the runs, and the average number of busy
cores = (user + sys CPU time) / wall time. Several CSVs (e.g. all CPUs vs the cores tool_aware
gives the tool) become side-by-side bars, labelled by their `cores` column (not the machine's name:
the paper is anonymous). --width column draws it at the column width as two stacked panels, wall
time above and busy cores below, a bar per call (a call shorter than 5 s gets its time written).
Prints the table too.
Memory per tool is not measured by measure_tools.py.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import plot_common as pc


def short(cmd: str, width: int = 28) -> str:
    cmd = " ".join(cmd.split())
    return cmd if len(cmd) <= width else cmd[:width - 3] + "..."


def call_label(cmd: str) -> str:
    """A call's command as two or three short lines (the x axis of the column-width figure)."""
    def step(w):                            # one word per step of a chain: clean, build, test
        return w[-1] if w[-1] in ("clean", "test") else "build" if w[0] == "make" else w[0]
    parts = [p.split() for p in cmd.split("&&") if p.split()]
    if len(parts) > 1:
        return "\n+".join(step(w) for w in parts)
    w = parts[0] if parts else [""]
    return "make\n" + " ".join(w[1:]) if w[0] == "make" and len(w) > 1 else w[0]


def load(path):
    """-> (label, {turn: [cmd, [wall_s], [busy cores], {exit codes}]})"""
    rows = defaultdict(lambda: ["", [], [], set()])
    label = "-"
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            wall = float(r["wall_s"])
            g = rows[int(r["turn"])]
            g[0] = r["cmd"]
            g[1].append(wall)
            g[2].append((float(r["user_s"]) + float(r["sys_s"])) / wall if wall > 0 else 0.0)
            g[3].add(int(r["exit_code"]))
            label = f"cores {r['cores']}"
    return label, dict(rows)


def table(data, turns) -> None:
    print(f"{'set':<30} {'turn':>4}  {'median s':>9} {'busy cores':>10}  exit  cmd")
    for label, rows in data:
        for t in turns:
            if t in rows:
                cmd, wall, busy, codes = rows[t]
                print(f"{label[:30]:<30} {t:>4}  {st.median(wall):9.2f} {st.median(busy):10.1f}  "
                      f"{','.join(map(str, sorted(codes))):>4}  {short(cmd, 60)}")
        print(f"{label[:30]:<30} {'all':>4}  {sum(st.median(r[1]) for r in rows.values()):9.2f}")


def legend_above(fig, ax, n: int) -> None:
    """With two or more CSVs the legend goes above the panels, so it never covers a bar."""
    if n > 1:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=n)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
    else:
        fig.tight_layout()


def column_figure(data, turns, out) -> None:
    """Fig. 2a at the column width (#120, the layout R5 proposed): wall time above, busy cores below,
    a bar per call; a call shorter than 5 s gets its time written above its bar."""
    fig, (ax1, ax2) = pc.figure("column", height=3.0, nrows=2, sharex=True)
    w = 0.7 / len(data)
    for i, (name, rows) in enumerate(data):
        xs = [k + (i - (len(data) - 1) / 2) * w for k in range(len(turns))]
        style = {**pc.series_style(i, kind="bar"), "label": name}
        wall = [st.median(rows[t][1]) if t in rows else 0 for t in turns]
        ax1.bar(xs, wall, w, **style)
        ax2.bar(xs, [st.median(rows[t][2]) if t in rows else 0 for t in turns], w, **style)
        for x, v in zip(xs, wall):
            if 0 < v < 5:
                ax1.annotate(f"{v:.2f} s", (x, v), xytext=(0, 2), textcoords="offset points", ha="center",
                             va="bottom", fontsize=pc.FONT_PT - 2)
    first = data[0][1]
    ax2.set_xticks(range(len(turns)), [f"{t}\n{call_label(first[t][0]) if t in first else ''}" for t in turns],
                   fontsize=pc.FONT_PT - 1)
    ax1.set_ylabel("wall time (s)")
    ax2.set_ylabel("busy cores")
    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)
    legend_above(fig, ax1, len(data))
    pc.save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", help="figure (.pdf or .png); default paper/figures/<first csv>_profile.pdf")
    ap.add_argument("--width", choices=["full", "column"], default="full", help="page (default) or column width")
    args = ap.parse_args()
    data = [load(p) for p in args.csv]
    turns = sorted({t for _, rows in data for t in rows})
    table(data, turns)

    plt = pc.setup()
    if plt is None:
        print("matplotlib not installed: table only")
        return
    out = args.out or pc.default_out(Path(args.csv[0]).stem + "_profile")
    if args.width == "column":
        column_figure(data, turns, out)
        return
    fig, (ax1, ax2) = pc.figure("full", height=2.6, ncols=2, sharey=True)
    h = 0.8 / len(data)
    for i, (label, rows) in enumerate(data):
        ys = [k + (i - (len(data) - 1) / 2) * h for k in range(len(turns))]
        style = {**pc.series_style(i, kind="bar"), "label": label}      # no dict | dict: Python 3.8
        ax1.barh(ys, [st.median(rows[t][1]) if t in rows else 0 for t in turns], h, **style)
        ax2.barh(ys, [st.median(rows[t][2]) if t in rows else 0 for t in turns], h, **style)
    first = data[0][1]
    ax1.set_yticks(range(len(turns)), [f"{t}: {short(first[t][0]) if t in first else ''}" for t in turns],
                   fontsize=pc.FONT_PT - 1)
    ax1.invert_yaxis()
    ax1.set_xlabel("wall time (s)")
    ax2.set_xlabel("busy cores, (user + sys) / wall")
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    legend_above(fig, ax1, len(data))
    pc.save(fig, out)


if __name__ == "__main__":
    main()
