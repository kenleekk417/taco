"""scripts/plot_hit_rate_kv_idle.py (Fig. 2b, R2): the tables behind the two panels, and the figure
when matplotlib is installed."""
import csv
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_hit_rate_kv_idle as fig  # noqa: E402


def write_hit_rate(path):
    cols = ["cache_size", "phase", "layer", "hits", "lookups", "cpu_experts", "gpu_experts"]
    rows = [(16, "decode", 1, 30, 100, 20, 80), (16, "decode", 2, 50, 100, 10, 90),      # 80 / 200 = 40%
            (16, "prefill", 1, 99, 100, 0, 100),                                        # not counted
            (64, "decode", 1, 100, 100, 17, 83), (64, "decode", 2, 100, 100, 17, 83)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    return path


def ev(t, event, session):
    return {"t": float(t), "src": "driver", "session": session, "event": event}


# Two sessions over 100 s. Tools: session 0 from 10 to 50 and from 60 to 70, session 1 from 30 to 80.
# So 0 sessions in a tool for 0-10 and 80-100 (30 s), one for 10-30 and 50-60 and 70-80 (40 s),
# two for 30-50 and 60-70 (30 s).
LOG = [ev(0, "turn_start", 0), ev(5, "turn_start", 1), ev(10, "turn_end", 0), ev(10, "tool_start", 0),
       ev(30, "turn_end", 1), ev(30, "tool_start", 1), ev(50, "tool_end", 0), ev(50, "turn_start", 0),
       ev(60, "turn_end", 0), ev(60, "tool_start", 0), ev(70, "tool_end", 0), ev(70, "turn_start", 0),
       ev(80, "tool_end", 1), ev(80, "turn_start", 1), ev(90, "turn_end", 0), ev(100, "turn_end", 1)]


def write_job(folder, logs, policy="static"):
    folder.mkdir(parents=True)
    for i, log in enumerate(logs, 1):
        lines = [json.dumps({"t": 0.0, "src": "gpu", "session": None, "event": "gpu_status"}), "not json"]
        lines += [json.dumps(e) for e in log]
        (folder / f"events_r{i}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "summary.csv").write_text("policy,sessions\n" + f"{policy},2\n" * len(logs), encoding="utf-8")
    return folder


def test_hit_rate_sums_the_decode_rows_over_the_layers(tmp_path):
    rates = fig.hit_rates(write_hit_rate(tmp_path / "hit.csv"))
    assert [(r[0], r[1], r[2]) for r in rates] == [(16, 80, 200), (64, 200, 200)]
    assert rates[0][3] == pytest.approx(40.0) and rates[1][3] == pytest.approx(100.0)
    assert rates[0][4] == pytest.approx(15.0) and rates[1][4] == pytest.approx(17.0)     # experts on the CPU


def test_tool_windows_and_how_many_sessions_are_in_a_tool(tmp_path):
    windows = fig.tool_windows(LOG)
    assert windows[0] == {"life": (0.0, 90.0), "tools": [(10.0, 50.0), (60.0, 70.0)]}
    assert windows[1] == {"life": (5.0, 100.0), "tools": [(30.0, 80.0)]}
    assert fig.concurrency(windows) == pytest.approx({0: 0.30, 1: 0.40, 2: 0.30})
    run = fig.summarize_run(write_job(tmp_path / "job", [LOG]) / "events_r1.jsonl")
    assert run["sessions"] == 2 and run["in_tool"] == pytest.approx(1.0)                  # 0.4 + 2 x 0.3
    assert run["own"] == pytest.approx((50 / 90 + 50 / 95) / 2)                          # each session's own time
    assert sorted(run["tool_s"]) == [10.0, 40.0, 50.0]


def test_a_tool_that_never_ends_and_a_session_without_a_turn_end_are_left_out():
    log = [ev(0, "turn_start", 0), ev(10, "turn_end", 0), ev(10, "tool_start", 0),      # no tool_end
           ev(2, "turn_start", 1)]                                                       # no turn_end
    windows = fig.tool_windows(log)
    assert windows == {0: {"life": (0.0, 10.0), "tools": []}}
    assert fig.concurrency(windows) == pytest.approx({0: 1.0})


def test_jobs_with_the_same_session_count_are_repeats_of_one_bar(tmp_path):
    one = [ev(0, "turn_start", 0), ev(10, "turn_end", 0), ev(10, "tool_start", 0), ev(40, "tool_end", 0),
           ev(40, "turn_start", 0), ev(50, "turn_end", 0)]                               # 60% of its time in a tool
    a = write_job(tmp_path / "a_static_2", [LOG, LOG])
    b = write_job(tmp_path / "b_static_2", [LOG])
    c = write_job(tmp_path / "c_static_1", [one])
    idle = fig.idle_kv([str(a), str(b), str(c)])
    assert list(idle) == [1, 2] and idle[2]["runs"] == 3 and idle[1]["runs"] == 1
    assert idle[1]["shares"] == pytest.approx({0: 0.4, 1: 0.6}) and idle[1]["own"] == pytest.approx(0.6)
    assert idle[2]["shares"] == pytest.approx({0: 0.30, 1: 0.40, 2: 0.30})


def test_main_refuses_a_policy_that_moves_the_kv_and_prints_the_tables(tmp_path, capsys):
    hit = write_hit_rate(tmp_path / "hit.csv")
    moved = write_job(tmp_path / "ta_2", [LOG], policy="tool_aware")
    assert fig.main([str(moved), "--hit-rate", str(hit), "--out", str(tmp_path / "x.pdf")]) == 1
    assert "not static" in capsys.readouterr().err and not (tmp_path / "x.pdf").exists()

    job = write_job(tmp_path / "static_2", [LOG])
    out = tmp_path / "fig" / "f.pdf"
    assert fig.main([str(job), "--hit-rate", str(hit), "--kv-mib", "500", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "   16       80      200    40.0%" in text
    assert "500 MiB" in text and " 70%" in text          # one session in a tool on average; >= 1 for 70% of the time
    pytest.importorskip("matplotlib")                    # without it: the tables only
    assert out.stat().st_size > 1000 and out.with_suffix(".png").stat().st_size > 1000
