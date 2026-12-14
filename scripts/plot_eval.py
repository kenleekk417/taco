#!/usr/bin/env python
"""Fig. 4, 5a and 6 of section 5 (R4), from the result files read by scripts/eval_data.py.

    python scripts/plot_eval.py [--fig 4 5a 6 est agent] [--out-dir paper/figures] [--table 3]

Fig. 4 (fig4_main, page width): wall time, turn p90 and turn p50 of each policy as percent of
    HybriMoE (`static`) on the same night, with the same sessions and trace: 1, 2 and 4 sessions of
    build_c_heavy and 2 sessions of build_c. Every repeat is drawn (first night filled, second night
    hollow, fifth night light); the bar is the mean of a policy's repeats with its 95% interval. TACO at 1
    session is the fifth night's rerun with the one-session rule (#112), not the first night's.
Fig. 5a (fig5a_threads): decode tokens/s against the CPU expert compute threads (cpu_infer - 1), one
    session, with no tool, the build tool and the vm tool. HybriMoE and TACO in the second sweep
    (median, min-max of the runs of a point); HybriMoE on another night as crosses: the first sweep, and at
    one thread the fifth night's, next to TACO of that night (TACO failed there in the second sweep).
Fig. 6 (fig6_ablation, column width): wall time of TACO, its CPU side only and its GPU side only, and
    static_cpu2 (HybriMoE at cpu_infer 2), at 4 sessions on the second night, as percent of static:
    bar = mean of the repeats, whiskers = min-max (#179).
fig_agent (new Fig. 5, page width, #179 D1): decode tokens/s, prefill tokens/s, mean tool time and wall time
    of HybriMoE, HybriMoE tuned (cpu_infer 2), HybriMoE + nice 19 and TACO (share_tools, cpu_infer 2),
    4 sessions of build_c_heavy, 3 runs each, queue 2026-12-02_r9_r3_phases (#155). Bar = mean, whiskers =
    min-max, the ratio to HybriMoE above each bar. The numbers are written out below (D1 of #179).
fig_estimates (column width; A of docs/proposals/runs45.md as bars): TACO without tool-time estimates
    against TACO with exact ones, 4 sessions of build_c_heavy on the third night (run 4), drawn as
    Fig. 4: wall time, turn mean, p50, p90 and tool time. The paper gives these numbers in Table 3.
--table 3: Table 3 (tool-time estimates and tool classes, B of runs45.md) as text and as the LaTeX
    rows of paper/sections/evaluation.tex: percent against the same night's reference, Welch's p.

Prints the numbers behind each figure. Writes <name>.pdf and a PNG next to it. Uses
scripts/plot_common.py for the paper's style when it is there (#82); until then the same sizes and
colors are written out below. Needs matplotlib and scipy.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_data as ed  # noqa: E402

try:
    import plot_common as pc
except ImportError:          # before #82 is merged
    pc = None

COLUMN_IN, FULL_IN, FONT_PT = 3.33, 7.0, 8
GRAY, BLUE, ORANGE, GREEN, PURPLE, SKY = "#7F7F7F", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"
POL = {  # policy: (color, marker, label); static, reactive and tool_aware as plot_common.POLICIES
    "static": (GRAY, "o", "static"),
    "static_cpu2": (SKY, "D", "static_cpu2"),
    "nice": ("#F0E442", "s", "nice"),
    "reactive": (ORANGE, "s", "reactive"),
    "cpu_only": (PURPLE, "v", "TACO, CPU side only"),
    "gpu_only": (GREEN, "P", "TACO, GPU side only"),
    "tool_aware": (BLUE, "^", "TACO"),
    "tool_aware_free": ("#D55E00", "v", "TACO, no estimates"),
}
TOOLS = {"none": (GRAY, "o", "no tool"), "build": (GREEN, "s", "build tool"), "vm": (PURPLE, "D", "vm tool")}
NIGHT_FILL = {"run2": "full", "run3": "hollow", "buildc": "hollow", "sleep": "light", "one": "light"}   # first, second, fifth night
RERUN = {("run2", "tool_aware", 1, "heavy")}   # before the one-session rule (#112): run again on the fifth night
OUTLIER = ("static", "vm", 9)   # the night's lowest point (3.37 tokens/s): hollow, off the line (#179)
METRIC_LABEL = {"wall_s": "wall time", "turn_s_p90": "turn latency p90", "turn_s_p50": "turn latency p50"}


def setup():
    if pc is not None:
        plt = pc.setup()
        if plt is not None:
            return plt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({    # as plot_common.setup() (#82)
        "font.size": FONT_PT, "axes.titlesize": FONT_PT, "axes.labelsize": FONT_PT,
        "xtick.labelsize": FONT_PT - 1, "ytick.labelsize": FONT_PT - 1, "legend.fontsize": FONT_PT - 1,
        "font.family": "sans-serif", "font.sans-serif": ["Linux Biolinum O", "Arial", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "lines.markersize": 4, "errorbar.capsize": 2,
        "legend.frameon": False, "hatch.linewidth": 0.5,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return plt


def fill(color, night):
    from matplotlib.colors import to_rgb
    return {"full": color, "hollow": "white", "light": tuple(1 - 0.35 * (1 - c) for c in to_rgb(color))}[NIGHT_FILL[night]]


def rel_points(cells, night, pol, s, trace, metric):
    """Each repeat as percent of the same night's HybriMoE mean (same sessions and trace)."""
    c = cells.get((night, pol, s, trace))
    if c is None or (night, pol, s, trace) in RERUN:
        return []
    base = st.mean(cells[(night, "static", s, trace)][metric])
    return [(v / base - 1) * 100 for v in c[metric]]


def dodge_plot(ax, labels, width, pols, groups, metric, cells):
    """groups: one list of (night, sessions, trace) per x position; one dodged slot per policy."""
    k = len(pols)
    for gi, nights in enumerate(groups):
        for pi, pol in enumerate(pols):
            x = gi + (pi - (k - 1) / 2) * width
            allv = []
            color, marker, _ = POL[pol]
            have = [(night, v) for night, s, trace in nights if (v := rel_points(cells, night, pol, s, trace, metric))]
            for ni, (night, v) in enumerate(have):
                allv += v
                dx = (ni - (len(have) - 1) / 2) * 0.3 * width     # one column per night
                ax.plot([x + dx + 0.06 * width * (j - 1) for j in range(len(v))], v, ls="", marker=marker,
                        mec=color, mfc=fill(color, night), mew=0.8, ms=3.5, zorder=3)
            if len(allv) >= 2:
                m, h = ed.ci95(allv)
                ax.errorbar([x], [m], yerr=[h], color=color, capsize=2, elinewidth=0.8, lw=0, zorder=4)
                ax.plot([x - 0.35 * width, x + 0.35 * width], [m, m], color=color, lw=1.4, zorder=4)
                print(f"  {METRIC_LABEL[metric]:17s} {labels[gi]:22s} {pol:11s} {m:+6.1f}% +-{h:4.1f}"
                      f"  repeats {' '.join(f'{u:+.1f}' for u in allv)}")
    ax.axhline(0, color="0.3", lw=0.6, zorder=1)


def legend_handles(pols, hollow=False):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=POL[p][0], marker=POL[p][1], mfc="white" if hollow else POL[p][0], ls="",
                   label=POL[p][2]) for p in pols]


def fig4(plt, cells, out_dir):
    from matplotlib.lines import Line2D
    print("Fig. 4: percent against static of the same night")
    pols = ["static", "static_cpu2", "reactive", "tool_aware"]
    groups = [[("run2", 1, "heavy"), ("one", 1, "heavy")], [("run2", 2, "heavy")],
              [("run2", 4, "heavy"), ("run3", 4, "heavy"), ("sleep", 4, "heavy")], [("buildc", 2, "build_c")]]
    labels = ["1 session", "2 sessions", "4 sessions", "2 sessions, build_c"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_IN, 1.9))
    for ax, metric in zip(axes, ["wall_s", "turn_s_p90", "turn_s_p50"]):
        dodge_plot(ax, labels, 0.19, pols, groups, metric, cells)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(["1", "2", "4", "2"])
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(METRIC_LABEL[metric])
        ax.grid(axis="x", visible=False)
    axes[1].set_xlabel("sessions (build_c_heavy; last group: build_c)")
    axes[0].set_ylabel("% against static\n(same night)")
    handles = legend_handles(pols)
    handles += [Line2D([], [], color="0.2", marker="o", ls="", label="first night"),
                Line2D([], [], color="0.2", marker="o", mfc="white", ls="", label="second night"),
                Line2D([], [], color="0.2", marker="o", mfc="0.72", ls="", label="fifth night"),
                Line2D([], [], color="0.2", lw=1.4, label="mean, 95% CI")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=8, columnspacing=0.8,
               handletextpad=0.3)
    fig.tight_layout(w_pad=1.0)
    save(plt, fig, out_dir, "fig4_main")


def fig6(plt, cells, out_dir):
    """Wall time only (#179): bar = mean of the repeats as percent of static's mean, whiskers = min-max."""
    print("Fig. 6: wall time, percent against static, 4 sessions, second night")
    pols = ["static_cpu2", "cpu_only", "gpu_only", "tool_aware"]
    base = st.mean(cells[("run3", "static", 4, "heavy")]["wall_s"])
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.6))
    for i, pol in enumerate(pols):
        v = [(1 - x / base) * 100 for x in cells[("run3", pol, 4, "heavy")]["wall_s"]]   # improvement, up is better
        m = st.mean(v)
        color, _, label = POL[pol]
        ax.bar([i], [m], width=0.6, color=color, edgecolor="black", linewidth=0.5, zorder=2)
        ax.text(i, m + 0.2, f"{m:.1f}%", ha="center", va="bottom", fontsize=FONT_PT - 1)
        print(f"  {pol:11s} {m:+6.1f}%  [{min(v):+.1f}, {max(v):+.1f}]  repeats {' '.join(f'{u:+.1f}' for u in v)}")
    ax.axhline(0, color="0.3", lw=0.6, zorder=1)
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels(["HybriMoE\ntuned", "CPU side\nonly", "GPU side\nonly", "TACO"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("wall-time improvement\nover HybriMoE (%)")
    ax.set_ylim(0, 12)
    fig.tight_layout()
    save(plt, fig, out_dir, "fig6_ablation")


def fig5a(plt, sweeps, out_dir):
    """Grouped bars (#179, Apto's style): one panel per tool, a group per thread count, HybriMoE and TACO of
    the second sweep (median, whiskers min-max); at one thread both from the rerun (TACO failed there in the
    second sweep). The first sweep is printed, not drawn. HybriMoE's outlier (vm, 9 threads) is hollow."""
    from matplotlib.patches import Patch
    print("Fig. 5a: decode tokens/s, median [min-max] of a point's runs")
    pts = {}
    for r in sweeps:
        pts.setdefault((r["night"], r["variant"], r["tool"], r["threads"]), []).append(r["tps"])
    for (night, var, tool, th), v in sorted(pts.items()):
        print(f"  {dict(run1='first', run3='second', cpu2='rerun')[night]:6s} sweep {var:10s} {tool:5s} {th} threads"
              f"  {st.median(v):.3f} [{min(v):.3f}-{max(v):.3f}] n={len(v)}")
    threads = [1, 3, 7]   # #179 review: 1 (best), 3, 7 (the default)
    # #179 review (12/04): the figure shows Observation 1 only (HybriMoE); TACO's single-session numbers are
    # in the text of 4.3 (printed above). All bars from the second sweep.
    vars_ = [("static", "HybriMoE")]
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN_IN, 1.6), sharey=True)
    w = 0.6
    for ax, tool in zip(axes, TOOLS):
        for vi, (var, _) in enumerate(vars_):
            color = POL[var][0]
            for i, th in enumerate(threads):
                v = pts.get(("run3", var, tool, th))
                if not v:
                    continue
                m = st.median(v)
                x = i
                ax.text(x, m, f"{m:.2f}", ha="center", va="bottom", fontsize=FONT_PT - 2)
                out = (var, tool, th) == OUTLIER
                ax.bar([x], [m], width=w, color="white" if out else color, edgecolor=color if out else "black",
                       hatch="xx" if out else "", linewidth=0.6, zorder=2)
        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels([str(t) for t in threads], fontsize=FONT_PT - 2)
        ax.set_title(TOOLS[tool][2], fontsize=FONT_PT - 1, pad=3)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(4, 5.5)
    axes[0].set_ylabel("decode tokens/s")
    axes[1].set_xlabel("CPU expert compute threads")
    fig.tight_layout(w_pad=0.3)
    save(plt, fig, out_dir, "fig5a_threads")


def fig_sessions(plt, cells, out_dir):
    """Session scaling (#179 review, course rule "scaling"): wall-time improvement over HybriMoE of the same
    queue, earlier configuration. 1 session: queue "one" (TACO with the one-session rule); 2 and 4 sessions and
    reactive at 1: queue "run2". Bar = mean of 3 runs, no whiskers."""
    print("fig_sessions: wall-time improvement over static of the same queue (%), Welch p")
    groups = [(1, {"tool_aware": "one", "reactive": "run2"}), (2, {"tool_aware": "run2", "reactive": "run2"}),
              (4, {"tool_aware": "run2", "reactive": "run2"})]
    pols = [("tool_aware", "TACO"), ("reactive", "reactive")]
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.45))
    w = 0.36
    for gi, (n, q) in enumerate(groups):
        for pi, (pol, _) in enumerate(pols):
            base = st.mean(cells[(q[pol], "static", n, "heavy")]["wall_s"])
            m = (1 - st.mean(cells[(q[pol], pol, n, "heavy")]["wall_s"]) / base) * 100
            c = ed.comp(cells[(q[pol], pol, n, "heavy")]["wall_s"], cells[(q[pol], "static", n, "heavy")]["wall_s"])
            x = gi + (pi - 0.5) * w
            ax.bar([x], [m], width=w, color=POL[pol][0], edgecolor="black", linewidth=0.5, zorder=2)
            ax.text(x, m + (0.2 if m >= 0 else -0.2), f"{m:+.1f}%", ha="center", va="bottom" if m >= 0 else "top",
                    fontsize=FONT_PT - 2)
            print(f"  {n} sessions {pol:10s} {m:+5.1f}%  p {c['p']:.3f}  (queue {q[pol]})")
    ax.axhline(0, color="0.3", lw=0.6, zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{n} session{'s' if n > 1 else ''}" for n, _ in groups])
    ax.set_ylim(-7, 7)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("wall-time improvement\nover HybriMoE (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=POL[p][0], edgecolor="black", linewidth=0.5, label=lab) for p, lab in pols],
              loc="upper left", ncol=2, columnspacing=1.0)
    fig.tight_layout()
    save(plt, fig, out_dir, "fig_sessions")


def fig_est(plt, cells, out_dir):
    """runs45.md A: TACO without estimates against exact estimates, same night (run 4), 4 sessions."""
    print("fig_estimates: percent against TACO with exact estimates, 4 sessions, third night")
    metrics = [("wall_s", "wall\ntime"), ("turn_s_mean", "turn\nmean"), ("turn_s_p50", "turn\np50"),
               ("turn_s_p90", "turn\np90"), ("tool_s_mean", "tool\ntime")]
    pols = [("tool_aware", "exact"), ("tool_aware_free", "no")]
    ref = cells[("run4", "tool_aware", 4, "heavy")]
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.9))
    width = 0.32
    for mi, (m, mlabel) in enumerate(metrics):
        base = st.mean(ref[m])
        for pi, (pol, plabel) in enumerate(pols):
            v = [(x / base - 1) * 100 for x in cells[("run4", pol, 4, "heavy")][m]]
            x = mi + (pi - 0.5) * width
            color, marker, _ = POL[pol]
            ax.plot([x + 0.06 * width * (j - 1) for j in range(len(v))], v, ls="", marker=marker, mec=color,
                    mfc=color, mew=0.8, ms=3.5, zorder=3)
            mean, h = ed.ci95(v)
            ax.errorbar([x], [mean], yerr=[h], color=color, capsize=2, elinewidth=0.8, lw=0, zorder=4)
            ax.plot([x - 0.35 * width, x + 0.35 * width], [mean, mean], color=color, lw=1.4, zorder=4)
            c = ed.comp(cells[("run4", pol, 4, "heavy")][m], ref[m])
            print(f"  {mlabel.replace(chr(10), ' '):10s} {plabel:5s} {mean:+6.1f}% +-{h:4.1f}  repeats {' '.join(f'{u:+.1f}' for u in v)}"
                  + ("" if pol == "tool_aware" else f"  Welch p {c['p']:.3f}"))
    ax.axhline(0, color="0.3", lw=0.6, zorder=1)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_xlim(-0.6, len(metrics) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("% against exact estimates\n(4 sessions, same night)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=POL[p][0], marker=POL[p][1], ls="", label=f"TACO, {lab} estimates")
               for p, lab in pols] + [Line2D([], [], color="0.2", lw=1.4, label="mean, 95% CI")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.8,
              handletextpad=0.3)
    fig.tight_layout()
    save(plt, fig, out_dir, "fig_estimates")


# D1 of #179: queue 2026-12-02_r9_r3_phases (#155), jobs 01_static_4, 03_static_cpu2_4, 05_nice_static_4,
# 04_share_cpu2_4; per run decode/prefill = sum tokens / sum seconds of turn_stats, wall and tool from summary.csv.
AGENT = {  # policy: (label, decode tok/s, prefill tok/s, wall s, mean tool s), one tuple per run
    "static": ("HybriMoE", [(2.679, 651.0, 1371.8, 55.7), (2.671, 690.8, 1373.5, 55.0), (2.649, 734.3, 1382.0, 56.3)]),
    "static_cpu2": ("HybriMoE\ntuned", [(3.248, 848.7, 1274.8, 48.2), (3.047, 753.3, 1209.3, 49.4),
                                        (3.093, 826.8, 1269.2, 53.3)]),
    "nice": ("HybriMoE\n+ nice", [(2.795, 700.4, 1321.1, 59.2), (2.881, 621.9, 1298.3, 61.2), (2.836, 650.6, 1331.9, 63.1)]),
    "tool_aware": ("TACO", [(3.404, 833.6, 1194.9, 61.9), (3.421, 875.5, 1160.4, 68.6), (3.504, 847.7, 1197.5, 56.7)]),
}


def fig_agent(plt, out_dir):
    """New Fig. 5 (#179): four panels, bar = mean of 3 runs, whiskers = min-max, ratio to HybriMoE above."""
    print("fig_agent: 4 sessions of build_c_heavy, mean [min-max] of 3 runs, ratio to HybriMoE")
    panels = [(0, "decode tokens/s", True), (1, "prefill tokens/s", True), (3, "mean tool time (s)", False),
              (2, "wall time (s)", False)]
    pols = list(AGENT)
    fig, axes = plt.subplots(1, 4, figsize=(FULL_IN, 1.5))
    for ax, (k, ylabel, higher) in zip(axes, panels):
        base = st.mean(r[k] for r in AGENT["static"][1])
        top = 0
        for i, pol in enumerate(pols):
            label, runs = AGENT[pol]
            v = [r[k] for r in runs]
            m = st.mean(v)
            color, _, _ = POL[pol]
            ax.bar([i], [m], width=0.65, color=color, edgecolor="black", linewidth=0.5, zorder=2)
            ratio = m / base if higher else base / m       # no whiskers (#179 review, 12/04)
            ax.text(i, m, f"{ratio:.2f}\u00d7", ha="center", va="bottom", fontsize=FONT_PT - 1)
            top = max(top, m)
            print(f"  {ylabel:20s} {label.replace(chr(10), ' '):16s} {m:8.3f} [{min(v):.3f}-{max(v):.3f}]  {ratio:.2f}x")
        ax.set_ylim(0, top * 1.22)
        ax.set_xticks([])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=POL[p][0], edgecolor="black", linewidth=0.5,
                              label=AGENT[p][0].replace(chr(10), " ")) for p in pols],
               loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, columnspacing=1.2)
    fig.tight_layout(w_pad=0.8)
    save(plt, fig, out_dir, "fig_agent")


TABLE3 = [  # (group, row, (queue, policy, sessions, trace) compared, reference)
    ("Estimates, against exact", "None", ("run4", "tool_aware_free", 4, "heavy"), ("run4", "tool_aware", 4, "heavy")),
    ("Estimates, against exact", "Halved", ("esthss", "tool_aware_half", 4, "heavy"), ("esthss", "tool_aware", 4, "heavy")),
    ("Tool classes, TACO against static", "Build", ("buildc", "tool_aware", 2, "build_c"), ("buildc", "static", 2, "build_c")),
    ("Tool classes, TACO against static", "Wait", ("run4", "tool_aware", 2, "wait"), ("run4", "static", 2, "wait")),
    ("Tool classes, TACO against static", "Memory", ("run4", "tool_aware", 2, "mem"), ("run4", "static", 2, "mem")),
]
TABLE3_COLS = [("wall_s", "wall"), ("turn_s_mean", "turn mean"), ("turn_s_p50", "turn median"),
               ("turn_s_p90", "turn p90"), ("tool_s_mean", "tools")]


def table3(cells):
    """Percent against the reference of the same night and Welch's p (two decimals, three below 0.1)."""
    pf = lambda p: f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    pc1 = lambda v: f"{v:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0")
    print("Table 3: percent against the same night's reference (repeats), Welch's p; * p < 0.05")
    print(f"  {'row':8s} {'n':>5s} " + " ".join(f"{lab:>16s}" for _, lab in TABLE3_COLS))
    tex = []
    for group, row, a, b in TABLE3:
        cs = [ed.comp(cells[a][m], cells[b][m]) for m, _ in TABLE3_COLS]
        n = f"{len(cells[a]['wall_s'])}/{len(cells[b]['wall_s'])}"
        print(f"  {row:8s} {n:>5s} " + " ".join(f"{pc1(c['pct']):>6s}% p {pf(c['p']):>5s}{'*' if c['p'] < 0.05 else ' '}"
                                         for c in cs))
        bold = lambda s, c, cmd: f"{chr(92)}{cmd}{{{s}}}" if c["p"] < 0.05 else s
        tex.append(f"    {row:6s} & " + " & ".join(f"${bold(pc1(c['pct']), c, 'mathbf')}$" for c in cs) + " " + chr(92) * 2)
        tex.append(f"    {'':6s} & " + " & ".join(bold(pf(c["p"]), c, "textbf") for c in cs) + " " + chr(92) * 2)
    print("  LaTeX rows (paper/sections/evaluation.tex, Table 3):")
    for line in tex:
        print(line)


def save(plt, fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"figure: {out_dir / (name + '.pdf')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fig", nargs="*", choices=["4", "5a", "6", "est", "agent", "sessions"],
                    default=["5a", "6", "est", "agent"])
    ap.add_argument("--out-dir", type=Path, default=ed.REPO / "paper" / "figures")
    ap.add_argument("--table", nargs="*", choices=["3"], default=[], help="print Table 3 (no figure)")
    args = ap.parse_args()
    if args.table:
        table3(ed.load_cells())
        if "--fig" not in sys.argv:
            return 0
    plt = setup()
    if {"4", "6", "est", "sessions"} & set(args.fig):
        cells = ed.load_cells()
        if "4" in args.fig:
            fig4(plt, cells, args.out_dir)
        if "6" in args.fig:
            fig6(plt, cells, args.out_dir)
        if "est" in args.fig:
            fig_est(plt, cells, args.out_dir)
        if "sessions" in args.fig:
            fig_sessions(plt, cells, args.out_dir)
    if "5a" in args.fig:
        fig5a(plt, ed.load_sweeps(), args.out_dir)
    if "agent" in args.fig:
        fig_agent(plt, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
