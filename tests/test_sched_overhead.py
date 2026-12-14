"""bench/sched_overhead.py on hand-written event logs with known timings."""
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
import sched_overhead as so  # noqa: E402


def ev(t, src, event, session=None, value=None, unit=None):
    e = {"t": t, "src": src, "session": session, "event": event}
    if value is not None:
        e["value"], e["unit"] = value, unit
    return e


def write(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def tool_aware_log():
    """One tool of session 0 with KV offload; the next turn starts 20 ms after the tool, while the
    prefetch still runs (done 80 ms after the turn start). Session 1 only decodes."""
    return [
        ev(0.0, "driver", "turn_start", 1), ev(0.5, "driver", "turn_end", 1),
        ev(0.0, "driver", "turn_start", 0), ev(1.0, "driver", "turn_end", 0),
        ev(1.0, "driver", "tool_start", 0, 30, "est_s"),
        ev(1.0002, "cpu", "expert_threads_set", None, 5, "threads"),
        ev(1.0003, "sched", "decision", 0, 5, "expert_threads"),
        ev(1.0004, "sched", "decision", 0, 2, "tool_cores"),
        ev(1.0005, "sched", "decision", 0, 486, "kv_offload_mb"),
        ev(1.001, "gpu", "kv_offload_start", 0), ev(1.051, "gpu", "kv_offload_done", 0, 486, "MB"),
        ev(1.06, "gpu", "cache_resize_start", None, 20, "slots"), ev(1.2, "gpu", "cache_resize_done", None, 20, "slots"),
        ev(1.21, "sched", "decision", 0, 20, "cache_slots"),       # from the worker: not a start decision
        ev(31.0, "driver", "tool_end", 0, 0, "exit_code"),
        ev(31.0004, "sched", "decision", 0, 7, "expert_threads"),
        ev(31.001, "gpu", "cache_resize_start", None, 16, "slots"), ev(31.031, "gpu", "cache_resize_done", None, 16, "slots"),
        ev(31.02, "driver", "turn_start", 0),
        ev(31.06, "gpu", "kv_prefetch_start", 0), ev(31.1, "gpu", "kv_prefetch_done", 0, 486, "MB"),
        ev(40.0, "driver", "turn_end", 0),
    ]


def test_tool_aware_timings():
    out = so.analyse(so.load(json.dumps(e) for e in tool_aware_log()))
    assert out["sessions"] == 2 and out["tools"] == 1
    assert abs(out["start_ms_p50"] - 0.5) < 1e-6 and abs(out["end_ms_p50"] - 0.4) < 1e-6
    assert abs(out["resume_ms_p50"] - 20) < 1e-6
    assert out["restore_turns"] == 1 and out["restore_waited"] == 1 and abs(out["restore_ms_p50"] - 80) < 1e-6
    assert out["offloads"] == 1 and abs(out["offload_ms_p50"] - 50) < 1e-6
    assert out["prefetches"] == 1 and abs(out["prefetch_ms_p50"] - 40) < 1e-6 and out["prefetch_mb_p50"] == 486
    assert out["resizes"] == 2


def test_kv_back_before_the_turn_costs_nothing():
    log = [e for e in tool_aware_log() if e["event"] not in ("kv_prefetch_start", "kv_prefetch_done")]
    log += [ev(30.5, "gpu", "kv_prefetch_start", 0), ev(30.55, "gpu", "kv_prefetch_done", 0, 486, "MB")]
    out = so.analyse(so.load(json.dumps(e) for e in log))
    assert out["restore_turns"] == 1 and out["restore_waited"] == 0 and out["restore_ms_max"] == 0


def static_log(gap=0.015):
    return [
        ev(0.0, "driver", "turn_start", 0), ev(1.0, "driver", "turn_end", 0),
        ev(1.0, "driver", "tool_start", 0, 30, "est_s"), ev(1.0001, "sched", "decision", 0, 0, "static"),
        ev(31.0, "driver", "tool_end", 0, 0, "exit_code"),
        ev(31.0 + gap, "driver", "turn_start", 0), ev(40.0, "driver", "turn_end", 0),
    ]


def test_gpu_side_off_logs_zero_mb_moves_and_no_restore():
    log = static_log() + [ev(1.001, "gpu", "kv_offload_start", 0), ev(1.0011, "gpu", "kv_offload_done", 0, 0.0, "MB")]
    out = so.analyse(so.load(json.dumps(e) for e in log))
    assert out["offloads"] == 0 and out["restore_turns"] == 0 and out["end_ms_p50"] is None


def test_cli_compares_policies_and_reads_summary_csv(tmp_path, capsys):
    a = tmp_path / "ta"
    b = tmp_path / "st"
    a.mkdir()
    b.mkdir()
    write(a / "events_r1.jsonl", tool_aware_log())
    write(b / "events_r1.jsonl", static_log())
    with open(a / "summary.csv", "w", newline="") as f:      # the server's absolute path in `log`
        w = csv.DictWriter(f, fieldnames=["policy", "tag", "log"])
        w.writeheader()
        w.writerow({"policy": "tool_aware", "tag": "tool_aware s2 r1", "log": "/srv/x/04_ta/events_r1.jsonl"})
    out_csv = tmp_path / "o.csv"
    assert so.main([str(tmp_path), "--csv", str(out_csv)]) == 0
    text = capsys.readouterr().out
    assert "| tool_aware | tool_aware s2 r1 |" in text and "| static |" in text   # static: inferred
    assert "tool_aware minus static (median of the logs' medians): +5.00 ms" in text
    rows = list(csv.DictReader(open(out_csv)))
    assert len(rows) == 2 and set(rows[0]) == set(so.COLUMNS)


def reactive_log():
    """reactive: a memory-monitor offload that happens to follow a tool start, and cache resizes."""
    return [
        ev(0.0, "driver", "turn_start", 0), ev(1.0, "driver", "turn_end", 0),
        ev(1.0, "driver", "tool_start", 0, 30, "est_s"),
        ev(1.2, "sched", "decision", None, 15, "cache_slots"),
        ev(1.3, "sched", "decision", 0, 486, "kv_offload_mb"),
        ev(31.0, "driver", "tool_end", 0, 0, "exit_code"),
        ev(31.02, "driver", "turn_start", 0), ev(40.0, "driver", "turn_end", 0),
    ]


def test_reactive_is_not_taken_for_tool_aware():
    assert so.infer_policy(so.load(json.dumps(e) for e in reactive_log())) == "reactive"
    out = so.analyse(so.load(json.dumps(e) for e in reactive_log()), policy="reactive")
    assert out["start_ms_p50"] is None and abs(out["resume_ms_p50"] - 20) < 1e-6


def test_gpu_only_tool_aware_is_inferred():
    log = [e for e in tool_aware_log() if e.get("unit") not in ("tool_cores", "expert_threads")]
    assert so.infer_policy(so.load(json.dumps(e) for e in log)) == "tool_aware"


def cycles_log(n, back_before_s=1.0, late=()):
    """One session, n tool calls of 10 s with KV offload. The prefetch is done back_before_s before
    the next turn, except for the cycles in `late`, where it is done 0.2 s after the turn starts."""
    log, t = [ev(0.0, "driver", "turn_start", 0), ev(1.0, "driver", "turn_end", 0)], 1.0
    for k in range(n):
        log += [ev(t, "driver", "tool_start", 0, 10, "est_s"),
                ev(t + 0.0005, "sched", "decision", 0, 486, "kv_offload_mb"),
                ev(t + 0.001, "gpu", "kv_offload_start", 0), ev(t + 0.05, "gpu", "kv_offload_done", 0, 30.0, "MB"),
                ev(t + 10, "driver", "tool_end", 0, 0, "exit_code")]
        turn = t + 10.02
        done = turn + 0.2 if k in late else turn - back_before_s
        log += [ev(done - 0.04, "gpu", "kv_prefetch_start", 0), ev(done, "gpu", "kv_prefetch_done", 0, 30.0, "MB"),
                ev(turn, "driver", "turn_start", 0), ev(turn + 5, "driver", "turn_end", 0)]
        t = turn + 5
    return log


def test_kv_back_before_every_turn_over_several_tools():
    """R2's case on #78: the next tool's prefetch must not count as this turn's wait."""
    for n in (1, 3):
        out = so.analyse(so.load(json.dumps(e) for e in cycles_log(n)))
        assert out["restore_turns"] == n and out["restore_waited"] == 0 and out["restore_ms_max"] == 0


def test_one_late_prefetch_among_three():
    out = so.analyse(so.load(json.dumps(e) for e in cycles_log(3, late={1})))
    assert out["restore_turns"] == 3 and out["restore_waited"] == 1
    assert abs(out["restore_ms_max"] - 200) < 1e-6 and out["restore_ms_p50"] == 0


def test_first_costs_show_in_max_and_only_real_resizes_count():
    log = cycles_log(2)
    first = next(e for e in log if e["event"] == "kv_offload_done")
    first["t"] += 0.45                                        # first offload: pinned buffer, 0.5 s
    log += [ev(2.0, "gpu", "cache_resize_start", None, 20, "slots"), ev(5.0, "gpu", "cache_resize_done", None, 20, "slots"),
            ev(30.0, "gpu", "cache_resize_start", None, 18, "slots"), ev(30.1, "gpu", "cache_resize_done", None, 18, "slots"),
            ev(31.0, "gpu", "cache_resize_start", None, 40, "slots"), ev(31.2, "gpu", "cache_resize_done", None, 18, "slots")]
    out = so.analyse(so.load(json.dumps(e) for e in log))
    assert abs(out["offload_ms_max"] - 499) < 1e-6 and out["offload_ms_p50"] < 500
    assert out["resize_calls"] == 3 and out["resizes"] == 2    # the failed growth leaves 18
    assert abs(out["resize_ms_max"] - 3000) < 1e-6


def test_gpu_side_off_resizes_are_calls_not_resizes():
    log = static_log() + [ev(1.0, "gpu", "cache_resize_start", None, 20, "slots"),
                          ev(1.0, "gpu", "cache_resize_done", None, 16, "slots")]
    out = so.analyse(so.load(json.dumps(e) for e in log))
    assert out["resize_calls"] == 1 and out["resizes"] == 0 and out["resize_ms_p50"] is None


def test_offload_still_running_at_the_turn():
    """A very short tool: the turn starts while the offload runs; the prefetch follows it."""
    log = [ev(0.0, "driver", "turn_start", 0), ev(1.0, "driver", "turn_end", 0),
           ev(1.0, "driver", "tool_start", 0, 0.01, "est_s"), ev(1.0005, "sched", "decision", 0, 486, "kv_offload_mb"),
           ev(1.001, "gpu", "kv_offload_start", 0), ev(1.01, "driver", "tool_end", 0, 0, "exit_code"),
           ev(1.02, "driver", "turn_start", 0), ev(1.05, "gpu", "kv_offload_done", 0, 30.0, "MB"),
           ev(1.06, "gpu", "kv_prefetch_start", 0), ev(1.1, "gpu", "kv_prefetch_done", 0, 30.0, "MB"),
           ev(6.0, "driver", "turn_end", 0)]
    out = so.analyse(so.load(json.dumps(e) for e in log))
    assert out["restore_turns"] == 1 and out["restore_waited"] == 1 and abs(out["restore_ms_max"] - 80) < 1e-6
