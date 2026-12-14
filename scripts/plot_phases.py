#!/usr/bin/env python
"""Fig. phases (section 2.4, #179 D2): where a decoded token's time goes on the main thread.

    python scripts/plot_phases.py [--out paper/figures/fig_phases.pdf]

One horizontal stacked bar per row: HybriMoE with no tool running, and HybriMoE, HybriMoE tuned
(cpu_infer 2) and TACO (share_tools, cpu_infer 2) in tool turns, i.e. turns during which other
sessions' tools run for at least half of the turn. Mean per token over the turns of a run, then the
mean of the 3 runs.
Source: queue 2026-12-02_r9_r3_phases (#155), jobs 01_static_4, 03_static_cpu2_4 and 04_share_cpu2_4,
turn_stats ph_<phase>_ms of events_r{1,2,3}.jsonl (four sessions of build_c_heavy, stagger 30 s).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_common as pc  # noqa: E402

PHASES = [  # (name, color, hatch)
    ("scheduling", pc.GRAY, ""),
    ("CPU submit", pc.PURPLE, ""),
    ("expert load", pc.BLUE, ""),
    ("CPU wait", "#B2182B", "xx"),
    ("GPU", pc.ORANGE, ""),
    ("rest", pc.VERMILION, "//"),
]
ROWS = [  # label, ms per token: sched (gate + hss), cpu_submit, load, cpu_wait, gpu, rest
    ("HybriMoE\nno tool", (9.7, 2.6, 15.7, 1.4, 90.7, 80.7)),
    ("HybriMoE\ntool turns", (21.0, 7.5, 31.7, 12.5, 171.7, 202.4)),
    ("HybriMoE tuned\ntool turns", (19.5, 9.3, 30.2, 4.4, 153.1, 158.0)),
    ("TACO\ntool turns", (18.2, 5.7, 28.2, 3.4, 132.5, 136.0)),
]
# Each bar's label: the sum of the unrounded phases, rounded (the sum of the rounded ones gives 374 for the tuned
# count). Overlapping tools count once, as in 4.1's tool turn (check_eval_numbers.py asserts both lists).
TOTALS = (200.79, 446.86, 374.68, 323.99)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=pc.default_out("fig_phases"))
    args = ap.parse_args()
    plt = pc.setup()
    fig, ax = pc.figure("column", 1.8)
    for y, ((label, ms), total) in enumerate(zip(ROWS, TOTALS)):
        left = 0.0
        for (name, color, hatch), v in zip(PHASES, ms):
            ax.barh([y], [v], left=left, color=color, hatch=hatch, edgecolor="black", linewidth=0.4, height=0.62,
                    label=name if y == 0 else None, zorder=2)
            left += v
        ax.text(left + 6, y, f"{total:.0f}", va="center", fontsize=pc.FONT_PT - 1)
        print(f"  {label.replace(chr(10), chr(32)):28s} " + " ".join(f"{v:6.1f}" for v in ms) + f"  total {left:.1f}")
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([r[0] for r in ROWS])
    ax.invert_yaxis()
    ax.set_xlim(0, 500)
    ax.set_xlabel("ms per token")
    ax.grid(axis="y", visible=False)
    ax.set_yticklabels([r[0] for r in ROWS], fontsize=pc.FONT_PT - 1)
    fig.tight_layout()
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, columnspacing=0.8, handlelength=1.4)
    pc.save(fig, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
