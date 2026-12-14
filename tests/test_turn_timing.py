"""Per-turn timing (engine TurnStats -> driver turn_stats events -> summarize columns), no GPU.
The real backend's timing points (after the first token, after each decode step's synchronize) need
the model; here a fake backend reports fixed times."""
import io
import json
import math
import sys
import threading

import pytest

from src.driver.driver import Driver, event_signature, valid_order
from src.driver.engine import Engine, EngineConfig
from src.interfaces import EventLog, MockCpuSide, MockScheduler
from src.scheduler.summarize import TURN_STATS_COLS, summarize
from tests.test_engine import FakeBackend, converse, USERS


class TimedBackend(FakeBackend):
    """Reports prefill 50 ms and 10 ms per decode step, like HybrimoeBackend.last_timing."""

    def generate(self, cache, new_ids, start, max_new_tokens, history, forced=None):
        self.last_timing = None
        gen = super().generate(cache, new_ids, start, max_new_tokens, history, forced)
        self.last_timing = (0.05, [10.0] * (len(gen) - 1))
        return gen


def test_engine_splits_the_turn():
    eng = Engine(TimedBackend(reply_len=5), EngineConfig(4096, 16))
    converse(eng, 0, USERS[:2])
    st = eng.last_stats[0]
    assert st is eng.stats[-1]
    assert st.prefill_s == 0.05 and st.step_ms == [10.0] * (st.generated_tokens - 1)
    assert math.isclose(st.decode_s, 0.01 * (st.generated_tokens - 1))
    assert st.lock_wait_s >= 0 and st.wait_kv_s >= 0


def test_backend_without_timing_leaves_the_split_empty():
    eng = Engine(FakeBackend(), EngineConfig(4096, 16))
    converse(eng, 0, USERS[:1])
    st = eng.last_stats[0]
    assert st.prefill_s is None and st.decode_s is None and st.step_ms is None


def test_lock_wait_is_the_other_sessions_turn():
    eng = Engine(FakeBackend(delay=0.2), EngineConfig(4096, 16))
    t = [threading.Thread(target=converse, args=(eng, s, USERS[:1])) for s in (0, 1)]
    for x in t:
        x.start()
    for x in t:
        x.join()
    waits = sorted(eng.last_stats[s].lock_wait_s for s in (0, 1))
    assert waits[0] < 0.1 and waits[1] > 0.15          # the second waited for the first turn
    assert all(eng.last_stats[s].wait_kv_s < 0.1 for s in (0, 1))   # not counted as KV wait


def run_driver(backend, tmp_path):
    from tests.test_driver import make_trace
    buf = io.StringIO()
    log = EventLog(buf)
    eng = Engine(backend, EngineConfig(4096, 16))
    Driver(eng, MockScheduler(log), MockCpuSide(log), log, repo_root=tmp_path).run([make_trace()])
    return buf.getvalue().splitlines()


def test_driver_writes_turn_stats_after_each_turn_end(tmp_path):
    lines = run_driver(TimedBackend(reply_len=5), tmp_path)
    ev = [json.loads(x) for x in lines]
    stats = [e for e in ev if e["event"] == "turn_stats"]
    assert {e["src"] for e in stats} == {"engine"}
    units = [e["unit"] for e in stats]
    assert units.count("prefill_s") == 3 and units.count("step_ms_p90") == 3
    # every turn_stats event comes after its turn's turn_end, before the next turn_start
    for i, e in enumerate(ev):
        if e["event"] == "turn_stats":
            prev = [x["event"] for x in ev[:i] if x["src"] == "driver" and x["session"] == e["session"]]
            assert prev[-1] == "turn_end"
    assert valid_order(event_signature(lines), 0)       # driver order checks ignore them


def test_summary_columns(tmp_path):
    row = summarize(run_driver(TimedBackend(reply_len=5), tmp_path))
    assert all(c in row for c in TURN_STATS_COLS)
    assert row["tpot_ms_mean"] == 10.0 and row["tpot_ms_p90"] == 10.0
    assert row["prefill_s_mean"] == 0.05
    assert 0.05 <= row["ttft_s_p50"] < 0.2


def test_summary_without_turn_stats_is_nan(tmp_path):
    row = summarize(run_driver(FakeBackend(), tmp_path))   # lock and KV wait, no prefill/decode split
    assert row["wait_kv_s_mean"] >= 0
    assert math.isnan(row["tpot_ms_mean"]) and math.isnan(row["ttft_s_p90"])


def test_check_script_passes_a_log_whose_parts_cover_the_turns(tmp_path):
    from bench.check_turn_timing import check, turns
    lines = run_driver(TimedBackend(reply_len=5), tmp_path)
    rows = turns(lines)
    assert len(rows) == 3 and all("decode_s" in r for r in rows)
    errs = check(rows)          # the fake's 50 ms + 10 ms/step are not the wall time: ratio is off
    assert errs and "median ratio" in errs[-1]
    assert check([]) == ["no turns in the log"]
    assert "lack a part" in check(turns(run_driver(FakeBackend(), tmp_path)))[0]


def test_check_script_accepts_parts_that_add_up():
    from bench.check_turn_timing import check
    row = {"turn_s": 10.0, "lock_wait_s": 1.0, "wait_kv_s": 0.1, "prefill_s": 0.8, "decode_s": 7.9,
           "decode_tokens": 40}
    assert check([row, dict(row, session=1)]) == []
    assert check([dict(row, decode_s=4.0)])                  # half the turn unaccounted for


# ---- extra units: scheduler counters (B1) and decode phases (A), R3 -------------------------

class PhasedBackend(TimedBackend):
    """Reports decode phases like HybriMoEBackend with --phase_times."""

    def generate(self, cache, new_ids, start, max_new_tokens, history, forced=None):
        gen = super().generate(cache, new_ids, start, max_new_tokens, history, forced)
        self.last_phases = {"ph_gate_ms": 3.5, "ph_rest_ms": 70.0, "ph_cw_p99": 0.06, "ph_cw_n": 26.0}
        return gen


def test_sched_delta():
    from src.driver.engine import sched_delta
    a = dict(run=1.0, wait=0.5, slices=10, vcsw=3, ivcsw=1, proc_cpu=2.0)
    b = dict(run=1.4, wait=0.9, slices=14, vcsw=5, ivcsw=4, proc_cpu=6.0, rss_mb=9000.0)
    d = sched_delta(a, b, wall=2.0)
    assert d["sched_run_s"] == pytest.approx(0.4) and d["sched_wait_s"] == pytest.approx(0.4)
    assert (d["sched_slices"], d["sched_vcsw"], d["sched_ivcsw"]) == (4, 2, 3)
    assert d["proc_cpus_busy"] == pytest.approx(2.0)               # 4 CPU-seconds in 2 s
    assert d["proc_rss_mb"] == 9000.0
    assert sched_delta(None, b, 2.0) == {} and sched_delta(a, None, 2.0) == {}


def test_sched_snapshot_is_none_off_linux_and_counts_on_linux():
    from src.driver.engine import sched_snapshot
    s = sched_snapshot()
    if not sys.platform.startswith("linux"):
        assert s is None
        return
    assert s["run"] > 0 and s["wait"] >= 0 and s["slices"] > 0


def test_phases_and_sched_reach_the_turn_stats_events(tmp_path):
    from tests.test_driver import make_trace
    buf = io.StringIO()
    log = EventLog(buf)
    eng = Engine(PhasedBackend(reply_len=5), EngineConfig(4096, 16))
    Driver(eng, MockScheduler(log), MockCpuSide(log), log, repo_root=tmp_path).run([make_trace()])
    units = {json.loads(l)["unit"] for l in buf.getvalue().splitlines()
             if json.loads(l)["event"] == "turn_stats"}
    assert {"ph_gate_ms", "ph_rest_ms", "ph_cw_p99", "ph_cw_n"} <= units
    assert ("sched_wait_s" in units) == sys.platform.startswith("linux")
    st = eng.last_stats[0]
    assert st.extra["ph_rest_ms"] == 70.0


def test_a_nan_unit_is_left_out(tmp_path):
    from tests.test_driver import make_trace
    class NanBackend(TimedBackend):
        def generate(self, *a, **k):
            gen = super().generate(*a, **k)
            self.last_phases = {"ph_cw_p50": float("nan"), "ph_cw_n": 0.0}
            return gen
    buf = io.StringIO()
    log = EventLog(buf)
    Driver(Engine(NanBackend(reply_len=5), EngineConfig(4096, 16)), MockScheduler(log), MockCpuSide(log), log,
           repo_root=tmp_path).run([make_trace()])
    units = [json.loads(l)["unit"] for l in buf.getvalue().splitlines() if json.loads(l)["event"] == "turn_stats"]
    assert "ph_cw_n" in units and "ph_cw_p50" not in units
