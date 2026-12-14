"""Tests for src/cpu/cpu_side.py (R1, issue #8) with a fake CPUInfer. The real pool is checked
on devbox with src/cpu/check_cpu_side.py (needs the feat/thread-cap cpuinfer_ext)."""
import io
import json
import os
import sys
import warnings

import pytest

from src.cpu.cpu_side import HybrimoeCpuSide
from src.cpu.tool_cores import usable_cpus
from src.interfaces import CpuStatus, EventLog


class FakeCPUInfer:
    def __init__(self, pool=9):
        self.pool, self.cap, self.calls = pool, pool, []

    def max_threads(self):
        return self.pool

    def active_threads(self):
        self.calls.append("active_threads")
        return self.cap

    def set_active_threads(self, n):
        self.calls.append(("set_active_threads", n))
        self.cap = max(1, min(n, self.pool))

    def set_cores(self, s):
        self.calls.append(("set_cores", s))
        return True


def make(pool=9, tool_aware=True):
    out = io.StringIO()
    fake = FakeCPUInfer(pool)
    cpus = usable_cpus()
    side = HybrimoeCpuSide(EventLog(out), fake, cores=cpus, tool_aware=tool_aware)
    return side, fake, out, cpus


def events(out):
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_set_expert_threads_caps_and_logs():
    side, fake, out, cpus = make()
    side.set_expert_threads(4, cpus)
    assert fake.cap == 4 and side.current_threads() == 4
    assert not any(c[0] == "set_cores" for c in fake.calls if isinstance(c, tuple))  # same set
    ev = events(out)[-1]
    assert (ev["src"], ev["event"], ev["value"], ev["unit"]) == ("cpu", "expert_threads_set", 4, "threads")


def test_set_cores_only_when_the_set_changes():
    side, fake, _, cpus = make(pool=1)
    sub = cpus[:2]
    side.set_expert_threads(1, sub)
    side.set_expert_threads(1, list(reversed(sub)))  # same set, other order
    sets = [c for c in fake.calls if isinstance(c, tuple) and c[0] == "set_cores"]
    assert len(sets) == 1 and side.get_cpu_status().expert_cores == sorted(sub)


def test_bad_arguments_raise_and_change_nothing():
    side, fake, out, cpus = make()
    for n in (0, 10):
        with pytest.raises(ValueError):
            side.set_expert_threads(n, cpus)
    with pytest.raises(ValueError):
        side.set_expert_threads(2, [])
    with pytest.raises(ValueError):
        side.set_expert_threads(2, [max(cpus) + 1])
    assert side.current_threads() == 9 and fake.calls == ["active_threads"] and out.getvalue() == ""


def test_rejected_set_cores_raises():
    side, fake, _, cpus = make(pool=1)
    fake.set_cores = lambda s: False
    with pytest.raises(ValueError):
        side.set_expert_threads(1, cpus[:2])
    assert side.current_threads() == 1  # unchanged: the pool still had its old cap


def test_filling_the_set_warns():
    side, _, _, cpus = make(pool=max(2, len(usable_cpus())))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        side.set_expert_threads(len(cpus), cpus)
    assert any("keep n below" in str(x.message) for x in w)


def test_current_threads_does_not_call_the_pool():
    side, fake, _, cpus = make()
    side.set_expert_threads(3, cpus)
    n_calls = len(fake.calls)
    for _ in range(1000):
        assert side.current_threads() == 3
    assert len(fake.calls) == n_calls


def test_get_cpu_status_fields_and_event():
    side, _, out, cpus = make()
    side.set_expert_threads(5, cpus)
    st = side.get_cpu_status()
    assert isinstance(st, CpuStatus)
    assert (st.active_threads, st.max_threads, st.expert_cores) == (5, 9, cpus)
    assert 0 <= st.busy_cores <= len(cpus)
    assert events(out)[-1]["event"] == "cpu_status"


@pytest.mark.skipif(os.name != "posix", reason="run_tool needs /bin/sh")
def test_run_tool_passes_exit_code(tmp_path):
    side, _, _, _ = make()
    assert side.run_tool("exit 7", str(tmp_path), None, 30) == 7


# ---- tool_aware_cpu off (the default): shared, HybriMoE's behaviour

def test_flag_is_off_by_default():
    assert HybrimoeCpuSide(EventLog(io.StringIO()), FakeCPUInfer()).tool_aware is False
    assert HybrimoeCpuSide.from_config(EventLog(io.StringIO()), FakeCPUInfer(), {}).tool_aware is False
    assert HybrimoeCpuSide.from_config(EventLog(io.StringIO()), FakeCPUInfer(),
                                       {"tool_aware_cpu": True}).tool_aware is True
    with pytest.raises(ValueError):
        HybrimoeCpuSide.from_config(EventLog(io.StringIO()), FakeCPUInfer(), {"tool_aware_cpu": "yes"})


def test_off_leaves_the_pool_alone_but_checks_and_logs():
    side, fake, out, cpus = make(tool_aware=False)
    side.set_expert_threads(2, cpus[:1])
    assert fake.calls == ["active_threads"]  # no set_active_threads, no set_cores
    assert side.current_threads() == 9
    st = side.get_cpu_status()
    assert (st.active_threads, st.expert_cores) == (9, cpus)
    ev = [e for e in events(out) if e["event"] == "expert_threads_set"]
    assert len(ev) == 1 and ev[0]["value"] == 9  # the count really in use
    with pytest.raises(ValueError):
        side.set_expert_threads(10, cpus)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="core limits need Linux")
@pytest.mark.parametrize("flag", [True, False])
def test_run_tool_limits_cores_only_when_on(tmp_path, flag):
    side, _, _, cpus = make(tool_aware=flag)
    one = [cpus[-1]]
    assert side.run_tool("grep Cpus_allowed_list /proc/self/status > out", str(tmp_path), one, 30) == 0
    got = (tmp_path / "out").read_text().split(":")[1].strip()
    from src.cpu.tool_cores import parse_cores
    assert parse_cores(got) == (one if flag else sorted(os.sched_getaffinity(0)))


def test_set_expert_threads_rejects_cores_outside_the_cpuset(monkeypatch):
    import src.cpu.tool_cores as tc
    side, fake, _, cpus = make()
    monkeypatch.setattr(tc, "cpuset_cpus", lambda: cpus[:1])
    if len(cpus) > 1:
        with pytest.raises(ValueError, match="not allowed"):
            side.set_expert_threads(1, cpus[:2])


def test_expert_and_tool_cores_stay_on_this_process_cpus(monkeypatch, tmp_path):
    import src.cpu.tool_cores as tc
    side, fake, _, cpus = make()
    if len(cpus) < 2:
        pytest.skip("needs 2 CPUs")
    monkeypatch.setattr(tc, "cpuset_cpus", lambda: cpus)
    monkeypatch.setattr(tc, "own_cpus", lambda: cpus[:-1])   # started without the last CPU
    with pytest.raises(ValueError, match="outside this process's CPUs"):
        side.set_expert_threads(1, cpus[-1:])
    with pytest.raises(ValueError, match="outside this process's CPUs"):
        side.run_tool("true", str(tmp_path), cpus[-1:], 5)
    off, _, _, _ = make(tool_aware=False)                     # flag off: checked the same way
    with pytest.raises(ValueError, match="outside this process's CPUs"):
        off.run_tool("true", str(tmp_path), cpus[-1:], 5)
