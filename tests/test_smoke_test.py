"""bench/smoke_test.py (issue #11): the checks on a driver event log, the driver's arguments, and
one run with the mock engine through R3's driver."""
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
sys.path.insert(0, str(REPO))
import smoke_test as st                             # noqa: E402
from src.driver.trace import parse_trace            # noqa: E402

FLAGS = {"scheduler_policy": "tool_aware", "tool_aware_cpu": True, "tool_aware_gpu": True,
         "overlap_copies": True}


def trace(est_long=2.0):
    return parse_trace({"session": "t", "turns": [
        {"user": "a", "tool": {"cmd": "make -j4", "cwd": ".", "est_seconds": est_long}},
        {"user": "b", "tool": {"cmd": "grep x y", "cwd": ".", "est_seconds": 0.1}},
        {"user": "c"}]})


def events(sessions=2, est_long=2.0, cpu=True, gpu=True):
    """A log as the driver writes it. Per session: turn, long tool, turn, short tool, turn; the
    scheduler acts on the long tool only. Session s starts 1 s after s - 1, so tools overlap turns."""
    ev = []
    for s in range(sessions):
        def add(src, event, dt, session=s, **kw):
            ev.append(dict(t=100.0 + s + dt, src=src, session=session, event=event, **kw))
        add("driver", "turn_start", 0.0)
        add("driver", "turn_end", 0.5)
        add("driver", "tool_start", 0.6, value=est_long, unit="est_s")
        if cpu:
            add("cpu", "expert_threads_set", 0.61, session=None, value=3, unit="threads")
            add("sched", "decision", 0.62, value=4, unit="tool_cores")
        if gpu:
            add("gpu", "kv_offload_start", 0.63)
            add("gpu", "kv_offload_done", 0.7, value=486, unit="MB")
        add("driver", "tool_end", 2.6, value=0, unit="exit_code")
        add("driver", "turn_start", 2.7)
        add("driver", "turn_end", 3.2)
        add("driver", "tool_start", 3.3, value=0.1, unit="est_s")
        add("driver", "tool_end", 3.4, value=1, unit="exit_code")
        add("driver", "turn_start", 3.5)
        add("driver", "turn_end", 4.0)
    return sorted(ev, key=lambda e: e["t"])


def results(ev, flags=FLAGS, engine="hybrimoe", sessions=2, est_long=2.0, **kw):
    return {c: (s, d) for c, s, d in st.check(ev, [], [trace(est_long)] * sessions, flags, engine, **kw)}


def test_a_full_run_passes():
    r = results(events(), driver_errors=[])
    assert {c: s for c, (s, _) in r.items()} == {
        "driver ran": "PASS", "log format": "PASS", "event order": "PASS", "tool exit codes": "PASS",
        "scheduler decisions": "PASS", "sessions overlap": "PASS", "tool_aware_cpu": "PASS",
        "tool_aware_gpu": "PASS", "overlap_copies": "SKIP"}
    assert "each of the 2 tools of at least 0.5 s (2 shorter ones need none)" in r["scheduler decisions"][1]
    assert "[0, 1] in every session" in r["tool exit codes"][1]


def test_a_short_tool_needs_no_decision_and_no_gpu_events():
    # every tool under min_tool_s: the scheduler leaves them alone, so nothing is missing
    r = results(events(est_long=0.2, cpu=False, gpu=False), est_long=0.2)
    assert r["scheduler decisions"] == ("SKIP", "no tool of at least 0.5 s in the trace")
    assert r["tool_aware_cpu"] == ("SKIP", "no tool of at least 0.5 s in the trace")
    assert r["tool_aware_gpu"] == ("SKIP", "no tool of at least 1 s in the trace")
    # a tool between the two limits gets cores but its KV stays
    r = results(events(est_long=0.7, gpu=False), est_long=0.7)
    assert r["scheduler decisions"][0] == r["tool_aware_cpu"][0] == "PASS"
    assert r["tool_aware_gpu"] == ("SKIP", "no tool of at least 1 s in the trace")


def test_a_long_tool_without_its_events_fails():
    r = results(events(cpu=False, gpu=False))
    assert r["scheduler decisions"][0] == "FAIL" and "s0@" in r["scheduler decisions"][1]
    assert r["tool_aware_cpu"] == ("FAIL", "no events")
    assert r["tool_aware_gpu"] == ("FAIL", "no events")


def test_mock_engine_and_one_session_have_no_kv_move():
    r = results(events(gpu=False), engine="mock")
    assert r["tool_aware_gpu"] == ("SKIP", "the mock engine has no GPU side")
    assert r["scheduler decisions"][0] == "PASS"
    r = results(events(sessions=1, gpu=False), sessions=1)
    assert r["tool_aware_gpu"] == ("SKIP", "one session: its KV stays on the GPU")
    assert r["sessions overlap"] == ("SKIP", "one session")


def test_other_policies_and_gpu_side_alone():
    r = results(events(cpu=False, gpu=False), flags={"scheduler_policy": "static"})
    assert r["scheduler decisions"] == ("SKIP", "static policy: no decision per tool")
    assert "tool_aware_cpu" not in r and "tool_aware_gpu" not in r
    gpu_only = {"scheduler_policy": "tool_aware", "tool_aware_gpu": True}
    assert results(events(cpu=False), flags=gpu_only)["scheduler decisions"][0] == "FAIL"   # no decision event
    assert results(events(cpu=False, gpu=False), flags=gpu_only, engine="mock")["scheduler decisions"][0] == "SKIP"


def test_order_exit_codes_format_and_driver_errors():
    ev = events()
    cut = [e for e in ev if not (e["event"] == "tool_end" and e["session"] == 1 and e["value"] == 1)]
    assert results(cut)["event order"][0] == "FAIL"
    other = [dict(e, value=2) if e["event"] == "tool_end" and e["session"] == 1 and e["value"] == 1 else e
             for e in ev]
    assert results(other)["tool exit codes"][0] == "FAIL"
    r = {c: s for c, s, _ in st.check(ev, [3, 9], [trace()] * 2, FLAGS, "hybrimoe", driver_errors=["exit code 1"])}
    assert r["log format"] == "FAIL" and r["driver ran"] == "FAIL"


def test_driver_arguments():
    cfg = {"flags": dict(FLAGS, gpu_mem_budget_mb=6300), "tool_timeout_s": 300, "cache_size": 16,
           "prefetch_size": 0, "decode_tokens": 32}
    mock = st.driver_argv(cfg, Path("t.json"), 2, "mock", Path("x.jsonl"), 8)
    assert mock[:9] == ["t.json", "--copies", "2", "--parallel", "--engine", "mock", "--log", "x.jsonl",
                        "--tool-timeout"]
    assert "--cpu_infer" not in mock and "--cache_size" not in mock     # the mock engine refuses them
    sets = [mock[i + 1] for i, a in enumerate(mock) if a == "--set"]
    assert sets == ["scheduler_policy=tool_aware", "tool_aware_cpu=true", "tool_aware_gpu=true",
                    "overlap_copies=true", "gpu_mem_budget_mb=6300"]
    real = st.driver_argv(cfg, Path("t.json"), 2, "hybrimoe", Path("x.jsonl"), 8)
    assert real[-8:] == ["--cpu_infer", "8", "--cache_size", "16", "--prefetch_size", "0",
                         "--max_new_tokens", "32"]


def test_stop_on_nan_and_the_diagnosis_file(tmp_path):
    ok = st.stop_on_nan(lambda sid, msgs: ("text", [5, 0, 0, 0, 0, 0, 0, 0]))
    assert ok(0, []) == ("text", [5, 0, 0, 0, 0, 0, 0, 0])
    with pytest.raises(RuntimeError, match="token id 0"):
        st.stop_on_nan(lambda sid, msgs: ("", [0] * 32))(0, [])

    class Engine:                                   # what src/driver/engine.py's load_engine returns
        def generate(self, session_id, messages):
            return "", [0] * 32
    eng = types.SimpleNamespace(load_engine=lambda args, gpu=None: Engine())
    st.add_nan_stop(eng)                            # as drive() does for --engine hybrimoe
    with pytest.raises(RuntimeError, match="token id 0"):
        eng.load_engine(None).generate(0, [])

    log = tmp_path / "e.jsonl"
    assert st.read_diag(log) == {} and st.diag_run({}) == (None, None, None)
    (tmp_path / "e.jsonl.diag.json").write_text(json.dumps(
        {"argv": ["bench/traces/build_c.json", "--engine", "hybrimoe", "--copies", "2", "--parallel"]}))
    assert st.diag_run(st.read_diag(log)) == (["bench/traces/build_c.json"], 2, "hybrimoe")
    assert st.diag_run({"argv": ["a.json", "b.json"]}) == (["a.json", "b.json"], 1, "mock")


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("make") or not shutil.which("cc"),
                    reason="needs Linux, make and cc (the toy repo's tools)")
def test_mock_run_through_the_driver(tmp_path):
    pytest.importorskip("yaml")
    log = tmp_path / "smoke.jsonl"
    p = subprocess.run([sys.executable, str(REPO / "bench/smoke_test.py"), "--engine", "mock",
                        "--log", str(log), "--report", str(tmp_path / "smoke.md")],
                       capture_output=True, text=True, timeout=300)
    text = (tmp_path / "smoke.md").read_text()
    assert p.returncode == 0, text + p.stderr[-2000:]
    assert "| driver ran | PASS | 2 sessions finished |" in text
    assert "| tool_aware_gpu | SKIP | the mock engine has no GPU side |" in text
    assert "**PASS**" in text and (tmp_path / "smoke.jsonl.diag.json").exists()
    # the same log through --check: the trace, sessions and flags come from the diagnosis file
    p = subprocess.run([sys.executable, str(REPO / "bench/smoke_test.py"), "--check", str(log)],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "check only" in p.stdout and "**PASS**" in p.stdout, p.stdout + p.stderr
