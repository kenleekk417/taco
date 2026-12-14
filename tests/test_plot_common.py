"""scripts/plot_common.py: figures come out as PDFs with embedded TrueType fonts (no Type 3)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plot_common as pc  # noqa: E402


def test_styles_are_stable():
    assert pc.policy_style("tool_aware") == pc.policy_style("tool_aware")
    assert pc.policy_style("static")["color"] != pc.policy_style("tool_aware")["color"]
    assert pc.tool_style("new_tool")["label"] == "new_tool"           # unknown names still get a style
    assert "hatch" in pc.policy_style("reactive", kind="bar")
    assert "label" not in pc.series_style(7)


def test_save_pdf_embeds_truetype(tmp_path):
    if pc.setup() is None:
        pytest.skip("matplotlib not installed")
    fig, ax = pc.figure()
    ax.plot([1, 2], [3, 4], **pc.policy_style("static"))
    out = pc.save(fig, tmp_path / "x.pdf")
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    assert b"/Type3" not in data
    w, h = fig.get_size_inches()
    assert w == pytest.approx(pc.COLUMN_IN)
