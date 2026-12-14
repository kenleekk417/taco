"""Several sessions at once (#6): the driver's threads, the engine's lock and the scheduler together."""
import io
import json
import sys

import pytest

from src.driver.driver import Driver, valid_order
from src.driver.engine import Engine, EngineConfig
from src.driver.trace import parse_trace
from src.interfaces import EventLog, MockCpuSide, MockScheduler
from src.scheduler import make_scheduler
from tests.test_engine import FakeBackend

PY = f'"{sys.executable}"'


def sleepy_trace(name="s", tool_s=0.4):
    tool = {"cmd": f'{PY} -c "import time; time.sleep({tool_s})" && echo -j2', "cwd": ".",
            "est_seconds": 2.0}
    return parse_trace({"session": name, "turns": [
        {"user": "First question, long enough.", "tool": tool},
        {"user": "Second question.", "tool": tool},
        {"user": "Last question.", "tool": None}]})


def run_parallel(tmp_path, traces, sched=None, cpu=None, stagger=0.0, delay=0.1):
    buf = io.StringIO()
    log = EventLog(buf)
    be = FakeBackend(delay=delay)
    eng = Engine(be, EngineConfig(4096, 16))
    cpu = cpu or MockCpuSide(log)
    sched = sched or MockScheduler(log)
    res = Driver(eng, sched, cpu, log, repo_root=tmp_path).run(traces, parallel=True, stagger_s=stagger)
    ev = [json.loads(l) for l in buf.getvalue().splitlines()]
    return res, ev, be, eng


def windows(ev, sid, start, end):
    out, t = [], None
    for e in ev:
        if e["src"] == "driver" and e["session"] == sid:
            if e["event"] == start:
                t = e["t"]
            elif e["event"] == end:
                out.append((t, e["t"]))
    return out


def test_one_session_generates_while_another_runs_a_tool(tmp_path):
    res, ev, be, eng = run_parallel(tmp_path, [sleepy_trace("a"), sleepy_trace("b")])
    assert [r.session_id for r in res] == [0, 1]
    assert be.max_running == 1                               # one session on the model at a time
    sig = [(e["src"], e["event"], e["session"], e.get("value")) for e in ev]
    assert valid_order(sig, 0) and valid_order(sig, 1)
    # a model turn of one session finished while the other session's tool was running
    # (turn_start is logged before the engine's lock, so the end is what shows the overlap)
    overlap = any(t0 < u1 < t1
                  for me, other in ((0, 1), (1, 0))
                  for (t0, t1) in windows(ev, me, "tool_start", "tool_end")
                  for (_, u1) in windows(ev, other, "turn_start", "turn_end"))
    assert overlap                                           # the point of several sessions
    assert eng.sessions() == []


def test_stagger(tmp_path):
    _, ev, _, _ = run_parallel(tmp_path, [sleepy_trace("a", 0.05), sleepy_trace("b", 0.05)], stagger=0.3)
    first = {e["session"]: e["t"] for e in reversed(ev) if e["event"] == "turn_start"}
    assert first[1] - first[0] >= 0.28


def test_each_session_gets_its_own_repo_copy(tmp_path):
    from tests.test_driver import edit_trace, make_proj
    make_proj(tmp_path)
    res, _, _, _ = run_parallel(tmp_path, [edit_trace("pa"), edit_trace("pa")], delay=0.0)
    assert [[t.exit_code for t in r.tools] for r in res] == [[0, 1], [0, 1]]   # not [0, 1] and [0, 2]
    assert (tmp_path / "proj" / "f.txt").read_text() == ""


def test_a_failing_session_is_reported_after_the_others_finish(tmp_path):
    bad = parse_trace({"session": "bad", "repo": "missing", "turns": [{"user": "x", "tool": None}]})
    buf = io.StringIO()
    log = EventLog(buf)
    eng = Engine(FakeBackend(), EngineConfig(4096, 16))
    with pytest.raises(RuntimeError, match="session 1 \(bad\)"):
        Driver(eng, MockScheduler(log), MockCpuSide(log), log, repo_root=tmp_path).run(
            [sleepy_trace("ok", 0.05), bad], parallel=True)
    assert sum(1 for l in buf.getvalue().splitlines() if '"turn_end"' in l and '"session": 0' in l) == 3


def test_tool_aware_with_two_sessions_restores_the_pool(tmp_path):
    buf = io.StringIO()
    log = EventLog(buf)
    cpu = MockCpuSide(log)                                   # 9 threads on CPUs 0-8
    sched = make_scheduler({"scheduler_policy": "tool_aware", "min_expert_cores": 2,
                            "split_cores_alone": True},    # every tool splits, also before b starts
                           log, cpu, None, core_groups=[[c] for c in range(9)])
    eng = Engine(FakeBackend(delay=0.05), EngineConfig(4096, 16))
    Driver(eng, sched, cpu, log, repo_root=tmp_path).run(
        [sleepy_trace("a"), sleepy_trace("b")], parallel=True, stagger_s=0.1)
    sched.close()
    assert cpu.threads == 9 and cpu.cores == list(range(9))  # full pool after the last tool
    threads = [json.loads(l)["value"] for l in buf.getvalue().splitlines() if '"expert_threads_set"' in l]
    assert min(threads) < 9 and len(threads) == 8           # 4 tool starts + 4 tool ends


def test_scheduler_gets_the_cores_back_when_run_tool_raises(tmp_path):
    buf = io.StringIO()
    log = EventLog(buf)

    class Broken(MockCpuSide):
        def run_tool(self, cmd, cwd, cores, timeout_s):
            raise ValueError("cores 99 are not online CPUs")

    cpu = Broken(log)
    sched = make_scheduler({"scheduler_policy": "tool_aware"}, log, cpu, None,
                           core_groups=[[c] for c in range(9)])
    eng = Engine(FakeBackend(), EngineConfig(4096, 16))
    with pytest.raises(ValueError, match="not online"):
        Driver(eng, sched, cpu, log, repo_root=tmp_path).run([sleepy_trace("x")])
    sched.close()
    assert cpu.threads == 9 and cpu.cores == list(range(9))      # pool restored
    ends = [json.loads(l) for l in buf.getvalue().splitlines() if '"tool_end"' in l]
    assert [e["value"] for e in ends] == [-1]                    # logged, with the error code


def test_other_sessions_generate_while_one_waits_for_its_kv(tmp_path):
    import threading
    import time as _t
    from src.interfaces import MockGpuSide

    class SlowFor0:
        def __init__(self, h): self.h = h
        def done(self): return True
        def wait(self, timeout=None): _t.sleep(0.6)
        def error(self): return None

    gpu = MockGpuSide(EventLog(io.StringIO()))
    plain = gpu.prefetch_kv
    slow = {"on": False}
    gpu.prefetch_kv = lambda sid: SlowFor0(plain(sid)) if (sid == 0 and slow["on"]) else plain(sid)
    eng = Engine(FakeBackend(), EngineConfig(4096, 16), gpu=gpu)
    m0 = [{"role": "user", "content": "first"}]
    eng.generate(0, m0)
    eng.generate(1, [{"role": "user", "content": "other"}])
    slow["on"] = True                                    # session 0's KV takes 0.6 s to come back
    done = {}

    def turn0():
        eng.generate(0, eng._sessions[0].messages + [{"role": "user", "content": "again"}])
        done[0] = _t.monotonic()

    t = threading.Thread(target=turn0)
    t0 = _t.monotonic()
    t.start()
    _t.sleep(0.1)
    eng.generate(1, eng._sessions[1].messages + [{"role": "user", "content": "more"}])
    done[1] = _t.monotonic()
    t.join()
    assert done[1] - t0 < 0.5 < done[0] - t0             # 1 did not wait for 0's KV
