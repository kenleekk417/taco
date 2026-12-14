"""Tests for src/cpu/cpu_status.py (R1, issue #8). The live tests need Linux."""
import os
import subprocess
import sys
import time

import pytest

from src.cpu import cpu_status as cs
from src.cpu.tool_cores import usable_cpus

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")

STAT = """cpu  100 0 50 800 50 0 0 0 0 0
cpu0 10 0 5 80 5 0 0 0 0 0
cpu1 90 0 45 720 45 0 0 0 0 0
intr 12345
"""


def test_read_cpu_ticks_parses_per_cpu_lines(tmp_path):
    p = tmp_path / "stat"
    p.write_text(STAT)
    assert cs.read_cpu_ticks(str(p)) == {0: (15, 100), 1: (135, 900)}


def test_read_own_ticks_survives_odd_command_names(tmp_path, monkeypatch):
    # a command name with spaces and ')' must not shift the fields
    line = "4242 (my (odd) name) S " + " ".join(["0"] * 10) + " 7 3 " + " ".join(["0"] * 30)
    real_open = open
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: real_open(tmp_path / "s", *a, **k)
                        if path == "/proc/4242/stat" else real_open(path, *a, **k))
    (tmp_path / "s").write_text(line)
    assert cs.read_own_ticks(4242) == 10


def fake_reader(monkeypatch, samples, cores=None):
    """Reader driven by a list of (time, {cpu: (busy, total)}, own ticks) samples."""
    it = iter(samples)
    cur = {}

    def step():
        cur["s"] = next(it)
    monkeypatch.setattr(cs.sys, "platform", "linux")
    monkeypatch.setattr(cs.time, "monotonic", lambda: cur["s"][0])
    monkeypatch.setattr(cs, "read_cpu_ticks", lambda: cur["s"][1])
    monkeypatch.setattr(cs, "read_own_ticks", lambda pid=0: cur["s"][2])
    step()
    r = cs.CpuLoadReader(cores)
    return r, step


def test_busy_cores_leaves_out_own_time(monkeypatch):
    # 1 s on 4 CPUs (100 ticks each): 250 busy ticks, 100 of them ours -> others 1.5 -> 2
    r, step = fake_reader(monkeypatch, [
        (0.0, {c: (0, 0) for c in range(4)}, 0),
        (1.0, {0: (100, 100), 1: (100, 100), 2: (50, 100), 3: (0, 100)}, 100),
    ])
    step()
    assert r.busy_cores() == 2


def test_busy_cores_only_counts_the_given_set(monkeypatch):
    r, step = fake_reader(monkeypatch, [
        (0.0, {c: (0, 0) for c in range(4)}, 0),
        (1.0, {0: (100, 100), 1: (100, 100), 2: (0, 100), 3: (0, 100)}, 0),
    ], cores=[2, 3])
    step()
    assert r.busy_cores() == 0


def test_short_window_returns_previous_value(monkeypatch):
    r, step = fake_reader(monkeypatch, [
        (0.0, {0: (0, 0)}, 0),
        (1.0, {0: (100, 100)}, 0),     # 1 core busy
        (1.01, {0: (100, 101)}, 0),    # 10 ms later: too short, keep 1
    ])
    step()
    assert r.busy_cores() == 1
    step()
    assert r.busy_cores() == 1


def test_mem_bw_is_none_without_resctrl(monkeypatch):
    monkeypatch.setattr(cs, "read_mbm_bytes", lambda pattern=None: None)
    assert cs.CpuLoadReader().mem_bw_gbs() is None


def test_mem_bw_from_counter_delta(monkeypatch):
    r, step = fake_reader(monkeypatch, [(0.0, {0: (0, 0)}, 0), (2.0, {0: (0, 200)}, 0)])
    vals = iter([10 * 10**9, 30 * 10**9])
    monkeypatch.setattr(cs, "read_mbm_bytes", lambda pattern=None: next(vals))
    assert r.mem_bw_gbs() is None   # first reading: nothing to compare with yet
    step()
    assert r.mem_bw_gbs() == pytest.approx(10.0)  # 20 GB in 2 s


@linux
def test_live_spinner_on_one_core_counts_as_busy():
    core = usable_cpus()[-1]
    spin = subprocess.Popen(["taskset", "-c", str(core), sys.executable, "-c",
                             "import time; t=time.time()\nwhile time.time()-t<3: pass"])
    try:
        time.sleep(0.3)
        r = cs.CpuLoadReader([core])
        time.sleep(1.0)
        assert r.busy_cores() == 1
    finally:
        spin.kill()
        spin.wait()


@linux
def test_live_own_spinning_is_not_counted():
    # two readers over the same 1 s while this process spins on one core: the one that
    # subtracts this process sees less than the one that subtracts an idle child
    core = usable_cpus()[-1]
    idle = subprocess.Popen(["sleep", "5"])
    old = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {core})
    try:
        mine, theirs = cs.CpuLoadReader([core]), cs.CpuLoadReader([core], pid=idle.pid)
        t = time.time()
        while time.time() - t < 1.0:
            pass
        m, o = mine.busy_cores(), theirs.busy_cores()
    finally:
        os.sched_setaffinity(0, old)
        idle.kill()
        idle.wait()
    assert o == 1
    assert m <= o


@linux
def test_call_is_fast():
    r = cs.CpuLoadReader()
    time.sleep(0.06)
    r.busy_cores()
    time.sleep(0.06)
    t = time.perf_counter()
    r.busy_cores()
    assert time.perf_counter() - t < 0.005
