#!/usr/bin/env python
"""Fig. scaling (4.3, #179 review 12/04): one page-wide figure with three panels in one style.

    python scripts/plot_scaling.py [--out paper/figures/fig_scaling.pdf]

(a) Sessions: TACO's wall-time improvement over HybriMoE of the same run queue at 1, 2 and 4 sessions
    of build_c_heavy, earlier configuration (cpu_infer 8). 1 session: queue "one" (results/2026-12-01_r4_onesession
    and 2026-12-01_r4_ta1, TACO with the one-session rule); 2 and 4: queue "run2" (results/2026-11-27_r2_main).
    Mean of 3 runs; Welch p 0.103 / 0.099 / 0.004.
(b) Expert threads: HybriMoE's decode tokens/s with 1, 3 and 7 expert compute threads, one session, no tool,
    build tool (make -j4) and vm tool (stress-ng --vm 4); second sweep (results/2026-11-28_r9_r1_sweep), median of 3.
(c) Expert-cache size: HybriMoE's decode tokens/s at 8 to 64 slots per layer, no tool and vm tool
    (results/2026-11-27_r9_r2_allgpu/02_all_gpu_sweep/sweep_all_gpu.csv, variant static), median of 5.
    Under each tick is the GPU memory the process had reserved at that size (CSV column gpu_reserved_gib).
(b) and (c): one point per median with the minimum and maximum of the runs as whiskers, on an axis that
starts at 3.8 tokens/s (R2 on #185, 12/04). They were bars that started at 4: the 3% from 16 to 32 slots
was then drawn as a bar 15% taller, and without the range a reader cannot tell 2-3% from noise. Bars from
0 make every effect of the two panels (2 to 12%) too small to see at this height, so these are points,
which do not ask the reader to compare heights from the axis. The caption says where the axes start.
"""
import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_data as ed  # noqa: E402
import plot_cache_size as pcs  # noqa: E402
import plot_common as pc  # noqa: E402

CACHE_CSV = ed.REPO / "results/2026-11-27_r9_r2_allgpu/02_all_gpu_sweep/sweep_all_gpu.csv"
THREAD_SHADES = {1: "#D9D9D9", 3: "#A6A6A6", 7: "#595959"}
TOOL_LABEL = {"none": "no tool", "build": "build tool", "vm": "vm tool"}


THREAD_MARKERS = {1: "o", 3: "s", 7: "^"}
Y_LIM = (3.8, 6.0)   # tokens/s, (b) and (c): the lowest run drawn is 3.90 (vm tool, 8 slots), the highest 5.38;
                     # above it is room for the legends


def bar(ax, x, h, w, color, hatch=""):
    ax.bar([x], [h], width=w, color=color, hatch=hatch, edgecolor="black", linewidth=0.5, zorder=2)


def point(ax, x, runs_lo, median, runs_hi, color, marker):
    """The median of a point's runs as a marker, with a whisker from its lowest to its highest run."""
    ax.errorbar([x], [median], yerr=[[median - runs_lo], [runs_hi - median]], color=color, marker=marker,
                ls="", markersize=4, mec="black", mew=0.4, ecolor="black", elinewidth=0.7, capsize=2,
                capthick=0.7, zorder=3)


def key(color, marker, label):
    from matplotlib.lines import Line2D
    return Line2D([], [], color=color, marker=marker, ls="", markersize=4, mec="black", mew=0.4, label=label)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=pc.default_out("fig_scaling"))
    args = ap.parse_args()
    plt = pc.setup()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(pc.FULL_IN, 1.55), gridspec_kw={"width_ratios": [0.8, 1.1, 1.1]})

    # (a) sessions
    cells = ed.load_cells()
    print("(a) TACO wall-time improvement over HybriMoE of the same queue")
    for i, (n, q) in enumerate([(1, "one"), (2, "run2"), (4, "run2")]):
        base = st.mean(cells[(q, "static", n, "heavy")]["wall_s"])
        m = (1 - st.mean(cells[(q, "tool_aware", n, "heavy")]["wall_s"]) / base) * 100
        p = ed.comp(cells[(q, "tool_aware", n, "heavy")]["wall_s"], cells[(q, "static", n, "heavy")]["wall_s"])["p"]
        bar(a, i, m, 0.6, pc.BLUE)
        a.text(i, m + (0.15 if m >= 0 else -0.15), f"{m:+.1f}%", ha="center", va="bottom" if m >= 0 else "top",
               fontsize=pc.FONT_PT - 1)
        print(f"  {n} sessions {m:+.1f}%  p {p:.3f}")
    a.axhline(0, color="0.3", lw=0.6, zorder=1)
    a.set_xticks(range(3))
    a.set_xticklabels(["1", "2", "4"])
    a.set_xlabel("sessions")
    a.set_ylim(-2.6, 6)
    a.set_ylabel("wall-time improvement (%)")
    a.set_title("(a) TACO over HybriMoE", fontsize=pc.FONT_PT)

    # (b) expert threads, HybriMoE, second sweep
    pts = {}
    for r in ed.load_sweeps():
        pts.setdefault((r["night"], r["variant"], r["tool"], r["threads"]), []).append(r["tps"])
    print("(b) HybriMoE decode tokens/s, median of 3")
    w = 0.26
    for gi, tool in enumerate(TOOL_LABEL):
        for ti, th in enumerate(THREAD_SHADES):
            runs = pts[("run3", "static", tool, th)]
            m = st.median(runs)
            point(b, gi + (ti - 1) * w, min(runs), m, max(runs), THREAD_SHADES[th], THREAD_MARKERS[th])
            print(f"  {tool:5s} {th} threads {m:.3f}  ({min(runs):.3f}-{max(runs):.3f})")
    b.set_xticks(range(3))
    b.set_xticklabels(list(TOOL_LABEL.values()))
    b.set_xlim(-0.5, 2.5)
    b.set_ylim(*Y_LIM)
    b.set_ylabel("decode tokens/s")
    b.set_title("(b) HybriMoE, expert threads", fontsize=pc.FONT_PT)
    b.legend(handles=[key(col, THREAD_MARKERS[th], f"{th}") for th, col in THREAD_SHADES.items()],
             title="threads", title_fontsize=pc.FONT_PT - 1, loc="upper right", ncol=3, columnspacing=0.6,
             handlelength=1.0, handletextpad=0.3)

    # (c) cache size, HybriMoE
    summ = [q for q in pcs.summary(pcs.load(CACHE_CSV)) if q["variant"] == "static"]
    slots = sorted({q["slots"] for q in summ})
    print("(c) HybriMoE decode tokens/s, median of 5")
    looks = {"none": ("#A6A6A6", "o"), "vm": (pc.PURPLE, "D")}
    w = 0.3
    for si, sl in enumerate(slots):
        for ti, tool in enumerate(looks):
            q = next(q for q in summ if q["slots"] == sl and q["tool"] == tool)
            point(c, si + (ti - 0.5) * w, q["lo"], q["tps"], q["hi"], *looks[tool])
            print(f"  {sl:2d} slots {tool:4s} {q['tps']:.3f}  ({q['lo']:.3f}-{q['hi']:.3f})  {q['gib']:.2f} GiB")
    gib = {sl: st.median(q["gib"] for q in summ if q["slots"] == sl) for sl in slots}
    c.set_xticks(range(len(slots)))
    # two lines per tick, slots and GiB, in place of an x label: (a) has one tick line and a label, so
    # the three panels keep the same height
    c.set_xticklabels([f"{sl}\n{gib[sl]:.1f} GiB" for sl in slots])
    c.set_xlim(-0.5, len(slots) - 0.5)
    c.set_ylim(*Y_LIM)
    c.set_title("(c) HybriMoE, cache slots per layer", fontsize=pc.FONT_PT)
    c.legend(handles=[key(*looks[t], TOOL_LABEL[t]) for t in looks], loc="upper left", ncol=2,
             columnspacing=0.8, handlelength=1.0, handletextpad=0.3)
    for ax in (a, b, c):
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.0)
    pc.save(fig, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
