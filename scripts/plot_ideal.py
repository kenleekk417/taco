#!/usr/bin/env python
"""Fig. ideal (introduction, #179 Fig. N0): a schematic, not a measurement.

    python scripts/plot_ideal.py [--out paper/figures/fig_ideal.pdf]

Two timelines on one time axis. HybriMoE: session S3's build runs on the cores that also run S1's
decoding and the CPU experts, so S1's decoding takes about 2.2x as long (447 vs 201 ms per token, D2
of #179), and S3's KV cache sits idle on the GPU. TACO: S3's tool gets whole cores of its own, S2's
later tool shares them, the experts and the decode loop keep theirs, and S3's KV cache leaves the GPU
for the tool's duration so the expert cache grows.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_common as pc  # noqa: E402

TOOL, DECODE, EXPERT, KV = pc.VERMILION, pc.BLUE, pc.GREEN, pc.PURPLE


def tint(color, k=0.45):
    """A light version of an Okabe-Ito color, so that black text on it stays readable (#179)."""
    from matplotlib.colors import to_rgb
    return tuple(1 - k * (1 - c) for c in to_rgb(color))


def box(ax, x0, x1, y, color, text=""):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0, y + 0.12), x1 - x0, 0.76, facecolor=tint(color), edgecolor=color, linewidth=0.8))
    if text:
        ax.text((x0 + x1) / 2, y + 0.5, text, ha="center", va="center", color="black", fontsize=pc.FONT_PT - 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=pc.default_out("fig_ideal"))
    args = ap.parse_args()
    plt = pc.setup()
    rows = {  # panel: [(lane label, [(start s, end s, color, text)])], every lane the same height
        "HybriMoE": [
            ("S3 tool", [(4, 46, TOOL, "build")]),
            ("S1 decode", [(8, 41, DECODE, "decode, 2.2× longer")]),
            ("GPU", [(0, 4, EXPERT, ""), (4, 46, KV, "S3's KV (idle)"), (46, 60, EXPERT, "experts")]),
        ],
        "TACO": [
            ("S3 tool", [(4, 46, TOOL, "build")]),
            ("S2 tool", [(20, 44, TOOL, "tool")]),
            ("S1 decode", [(8, 23, DECODE, "decode")]),
            ("GPU", [(0, 4, EXPERT, ""), (4, 6, KV, ""), (6, 44, EXPERT, "experts"),
                     (44, 46, KV, ""), (46, 60, EXPERT, "")]),
        ],
    }
    fig, axes = pc.figure("column", 2.15, nrows=2, sharex=True,
                          gridspec_kw={"height_ratios": [len(v) for v in rows.values()]})
    for ax, (name, lanes) in zip(axes, rows.items()):
        for y, (label, boxes) in enumerate(reversed(lanes)):
            for x0, x1, color, text in boxes:
                box(ax, x0, x1, y, color, text)
        ax.set_yticks([i + 0.5 for i in range(len(lanes))])
        ax.set_yticklabels([lab for lab, _ in reversed(lanes)], fontsize=pc.FONT_PT - 2)
        ax.set_ylim(0, len(lanes))
        ax.set_xlim(0, 60)
        ax.grid(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(name, loc="left", fontsize=pc.FONT_PT, fontweight="bold", pad=3)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout(h_pad=1.2)
    pc.save(fig, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
