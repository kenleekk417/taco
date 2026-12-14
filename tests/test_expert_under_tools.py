"""bench/expert_under_tools.py: labelling, statistics, the summary and the trace's tools. No cpuinfer_ext."""
import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
eut = pytest.importorskip("expert_under_tools")


def test_label_puts_each_sample_in_the_tool_running_at_its_start():
    windows = [("0:make", 10.0, 20.0), ("1:make", 25.0, 30.0)]
    got = eut.label([(5.0, 1.0), (10.0, 2.0), (19.9, 3.0), (20.0, 4.0), (26.0, 5.0)], windows)
    assert got["none"] == [1.0, 4.0] and got["0:make"] == [2.0, 3.0] and got["1:make"] == [5.0]


def test_stats_and_nearest_rank_percentiles():
    xs = [float(i) for i in range(1, 101)]                  # 1..100
    s = eut.stats(xs)
    assert s["layers"] == 100 and s["mean_ms"] == pytest.approx(50.5)
    assert (s["p50_ms"], s["p75_ms"], s["p99_ms"], s["max_ms"]) == (51.0, 75.0, 99.0, 100.0)
    assert eut.stats([])["layers"] == 0


def test_trace_tools_are_the_agent_commands():
    ts = eut.trace_tools(str(REPO / "bench/traces/build_c_heavy.json"))
    assert len(ts) == 6 and any("make -j10 test" in t["cmd"] for t in ts)


def test_summary_gives_slowdown_against_none(tmp_path):
    p = tmp_path / "x.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=eut.COLUMNS)
        w.writeheader()
        for r in range(3):
            w.writerow(dict(round=r, placement="shared", tool="none", layers=100, mean_ms=0.3, p50_ms=0.3,
                            p75_ms=0.31, p90_ms=0.32, p99_ms=0.34, max_ms=0.4, tool_s=""))
            w.writerow(dict(round=r, placement="shared", tool="1:make", layers=50, mean_ms=0.9, p50_ms=0.8,
                            p75_ms=1.0, p90_ms=1.2, p99_ms=1.7, max_ms=2.0, tool_s=52.5))
    s = eut.summary(p)
    assert "| shared | 1:make | 3 | 150 | 0.900 | 1.000 | 1.700 | 3.00x | 5.00x | 52.5 |" in s
