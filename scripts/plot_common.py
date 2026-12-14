"""One style for every paper figure (#23). Each scripts/plot_<figure>.py does:

    import plot_common as pc
    plt = pc.setup()                       # None if matplotlib is missing (print the table only)
    fig, ax = pc.figure()                  # one column; pc.figure("full", ncols=2) for two
    ax.plot(xs, ys, **pc.policy_style("tool_aware"))
    pc.save(fig, args.out or pc.default_out("main"))

Sizes follow the ACM two-column format (PPoPP): 3.33 in per column, 7 in across the page, 8 pt text.
Colors are Okabe-Ito (colorblind-safe), and every series also gets its own marker and hatch, so the
figure still reads in grayscale (workflow section 11). PDFs embed TrueType fonts (no Type 3).
No titles: the LaTeX caption says what the figure shows.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

COLUMN_IN = 3.33
FULL_IN = 7.0
HEIGHT_IN = 2.2
FONT_PT = 8

# Okabe-Ito
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442")
GRAY = "#7F7F7F"

# Same series, same look in every figure.
POLICIES = {
    "static": dict(color=GRAY, marker="o", hatch="//"),
    "reactive": dict(color=ORANGE, marker="s", hatch="\\\\"),
    "tool_aware": dict(color=BLUE, marker="^", hatch=""),
    "static_cpu2": dict(color=SKY, marker="D", hatch=".."),   # HybriMoE tuned (#179)
    "nice": dict(color=YELLOW, marker="s", hatch="--"),       # HybriMoE, tools at nice 19 (#179)
}
TOOLS = {
    "none": dict(color=GRAY, marker="o", hatch=""),
    "build": dict(color=GREEN, marker="s", hatch="//"),
    "cpu": dict(color=VERMILION, marker="^", hatch="\\\\"),
    "vm": dict(color=PURPLE, marker="D", hatch="xx"),
    "test": dict(color=SKY, marker="v", hatch=".."),
    "search": dict(color=YELLOW, marker="P", hatch="--"),
}
_OTHERS = [dict(color=c, marker=m, hatch=h) for c, m, h in
           zip((BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY), "os^Dv<", ("", "//", "\\\\", "xx", "..", "--"))]


def setup():
    """Load matplotlib with the paper style; None if it is not installed."""
    try:
        import matplotlib
    except ImportError:
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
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


def figure(width: str = "column", height: float = HEIGHT_IN, **subplots_kw):
    """-> (fig, axes) at the column ("column") or page ("full") width."""
    import matplotlib.pyplot as plt
    w = {"column": COLUMN_IN, "full": FULL_IN}[width]
    return plt.subplots(figsize=(w, height), **subplots_kw)


def _kwargs(s: dict, kind: str) -> dict:
    if kind == "line":
        return {"color": s["color"], "marker": s["marker"]}
    return {"color": s["color"], "hatch": s["hatch"], "edgecolor": "black", "linewidth": 0.5}


def _style(table: dict, name: str, kind: str) -> dict:
    s = table.get(name) or _OTHERS[sum(map(ord, name)) % len(_OTHERS)]   # unknown name: stable pick
    return {**_kwargs(s, kind), "label": name}


def policy_style(policy: str, kind: str = "line") -> dict:
    """kwargs for ax.plot/errorbar (kind="line") or ax.bar/barh (kind="bar")."""
    return _style(POLICIES, policy, kind)


def tool_style(tool: str, kind: str = "line") -> dict:
    return _style(TOOLS, tool, kind)


def series_style(i: int, kind: str = "line") -> dict:
    """The i-th of several unnamed series (e.g. one per CSV), without a label."""
    return _kwargs(_OTHERS[i % len(_OTHERS)], kind)


def default_out(name: str) -> Path:
    return REPO / "paper" / "figures" / f"{name}.pdf"


def save(fig, out) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"figure: {out}")
    return out
