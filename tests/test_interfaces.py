"""Smoke tests for the mocks and event log (docs/workflow.md, section 2)."""
import io
import json
import sys
import threading

import pytest

from src.interfaces import EventLog, MockCpuSide, MockGpuSide, MockScheduler


def test_every_interface_has_a_working_mock():
    log = EventLog(io.StringIO())
    for mock in (MockScheduler(log), MockCpuSide(log), MockGpuSide(log)):
        assert mock is not None  # abstract methods all implemented, else TypeError


def test_mock_scheduler_is_static():
    buf = io.StringIO()
    sched = MockScheduler(EventLog(buf))
    sched.on_turn_start(0)
    sched.on_turn_end(0)
    assert sched.on_tool_start(0, "make", 12.0) is None  # None = no core limit for the tool
    sched.on_tool_end(0, 0)
    assert [json.loads(l)["event"] for l in buf.getvalue().splitlines()] == ["decision"]


def test_mock_gpu_offload_is_idempotent():
    buf = io.StringIO()
    gpu = MockGpuSide(EventLog(buf))
    gpu.register_session(1, kv_cache=object())
    gpu.offload_kv(1)
    gpu.offload_kv(1)
    gpu.prefetch_kv(1)
    events = [json.loads(l)["event"] for l in buf.getvalue().splitlines()]
    assert events == ["kv_offload_start", "kv_offload_done", "kv_prefetch_start", "kv_prefetch_done"]


def test_mock_cpu_status_tracks_threads():
    cpu = MockCpuSide(EventLog(io.StringIO()), max_threads=16)
    cpu.set_expert_threads(10, list(range(10)))
    st = cpu.get_cpu_status()
    assert st.active_threads == 10 and st.max_threads == 16
    assert cpu.current_threads() == 10


def test_set_expert_threads_rejects_above_pool():
    cpu = MockCpuSide(EventLog(io.StringIO()), max_threads=9)
    with pytest.raises(ValueError):
        cpu.set_expert_threads(10, list(range(10)))


def test_cache_below_min_slots_rejected():
    gpu = MockGpuSide(EventLog(io.StringIO()), min_slots=6)
    with pytest.raises(ValueError):
        gpu.resize_expert_cache(5)
    gpu.resize_expert_cache(6)
    assert MockGpuSide(EventLog(io.StringIO()), min_slots=2).min_slots == 2  # e.g. Mixtral


def test_unregistered_session_rejected():
    gpu = MockGpuSide(EventLog(io.StringIO()))
    with pytest.raises(ValueError):
        gpu.offload_kv(7)
    gpu.register_session(7, kv_cache=object())
    gpu.offload_kv(7)
    gpu.release_session(7)
    with pytest.raises(ValueError):
        gpu.prefetch_kv(7)


def test_gpu_status_has_running_totals():
    st = MockGpuSide(EventLog(io.StringIO())).get_gpu_status()
    assert st.cache_hits == 0 and st.cache_lookups == 0 and st.slot_mb is None


def test_mock_run_tool_returns_exit_code(tmp_path):
    cpu = MockCpuSide(EventLog(io.StringIO()))
    ok = f'"{sys.executable}" -c "pass"'
    bad = f'"{sys.executable}" -c "raise SystemExit(3)"'
    assert cpu.run_tool(ok, str(tmp_path), None, 30) == 0
    assert cpu.run_tool(bad, str(tmp_path), [0, 1], 30) == 3


def test_event_log_lines_stay_whole_across_threads():
    buf = io.StringIO()
    log = EventLog(buf)
    ts = [threading.Thread(target=lambda: [log.emit("gpu", "gpu_status") for _ in range(200)])
          for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    lines = buf.getvalue().splitlines()
    assert len(lines) == 800 and all(json.loads(l)["event"] == "gpu_status" for l in lines)


def test_unknown_event_rejected():
    with pytest.raises(ValueError):
        EventLog(io.StringIO()).emit("cpu", "not_an_event")
