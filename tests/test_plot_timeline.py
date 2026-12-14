"""scripts/plot_timeline.py: intervals from an event log, and a plot when matplotlib is installed."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_timeline as pt  # noqa: E402


def ev(t, src, event, session=None, value=None, unit=None):
    e = {"t": t, "src": src, "session": session, "event": event}
    if value is not None:
        e["value"], e["unit"] = value, unit
    return e


LOG = [
    ev(100.0, "driver", "turn_start", 0), ev(110.0, "driver", "turn_end", 0),
    ev(110.0, "driver", "tool_start", 0, 60, "est_s"), ev(110.001, "sched", "decision", 0, 4, "tool_cores"),
    ev(110.002, "cpu", "expert_threads_set", None, 3, "threads"),
    ev(110.05, "gpu", "kv_offload_done", 0, 47.5, "MB"), ev(110.2, "gpu", "cache_resize_done", None, 29, "slots"),
    ev(140.0, "gpu", "cache_resize_done", None, 25, "slots"), ev(140.1, "gpu", "kv_prefetch_done", 0, 47.5, "MB"),
    ev(170.0, "driver", "tool_end", 0, 0, "exit_code"), ev(170.001, "cpu", "expert_threads_set", None, 7, "threads"),
    ev(170.02, "driver", "turn_start", 0), ev(180.0, "driver", "turn_end", 0),
    ev(120.0, "driver", "turn_start", 1), ev(125.0, "driver", "turn_end", 1),
    ev(125.0, "driver", "tool_start", 1, 0.1, "est_s"), ev(125.1, "driver", "tool_end", 1, 0, "exit_code"),
]


def test_intervals():
    d = pt.intervals(pt.load_lines(json.dumps(e) for e in LOG))
    s0, s1 = d["sessions"][0], d["sessions"][1]
    assert s0["turns"] == [(0.0, 10.0), (pytest.approx(70.02), 80.0)]
    assert s0["tools"] == [(10.0, 70.0, 4)] and s1["tools"][0][2] is None      # no decision: shares
    assert s0["kv_away"] == [(pytest.approx(10.05), pytest.approx(40.1))]
    assert [v for _, v in d["threads"]] == [3, 7] and [v for _, v in d["slots"]] == [29, 25]


def test_steps_start_value():
    xs, ys = pt.steps([(5.0, 3), (9.0, 7)], 7, 12.0)
    assert xs == [0.0, 5.0, 5.0, 9.0, 9.0, 12.0] and ys == [7, 7, 3, 3, 7, 7]


def test_preflight_log_is_refused():
    with pytest.raises(ValueError, match="no driver events"):
        pt.intervals([ev(1.0, "gpu", "kv_offload_done", -100, 1.9, "MB")])


def test_plot_writes_pdf_and_png(tmp_path):
    pytest.importorskip("matplotlib")
    log = tmp_path / "events.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in LOG))
    assert pt.main([str(log), str(log), "--labels", "a", "b", "--threads0", "7", "-o", str(tmp_path / "t.pdf")]) == 0
    assert (tmp_path / "t.pdf").stat().st_size > 1000 and (tmp_path / "t.png").exists()


def test_start_values_come_from_the_diag_file(tmp_path):
    """Only changes are logged: the value before the first one is in <log>.diag.json (R4 on #84)."""
    log = tmp_path / "events.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in LOG))
    assert pt.start_values(log) == (None, None)                       # no diag file
    (tmp_path / "events.jsonl.diag.json").write_text(json.dumps(
        {"cpu_status": {"active_threads": 7}, "gpu_status": {"cache_slots": 25}}))
    assert pt.start_values(log) == (7, 25)


def test_plot_warns_without_start_values(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    log = tmp_path / "events.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in LOG))
    pt.main([str(log), "--labels", "a", "-o", str(tmp_path / "t.pdf")])
    assert "no start value for expert threads" in capsys.readouterr().err
    (tmp_path / "events.jsonl.diag.json").write_text(json.dumps(
        {"cpu_status": {"active_threads": 7}, "gpu_status": {"cache_slots": 25}}))
    pt.main([str(log), "--labels", "a", "-o", str(tmp_path / "t.pdf")])
    assert "warning" not in capsys.readouterr().err
