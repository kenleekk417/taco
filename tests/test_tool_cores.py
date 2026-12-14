"""Tests for src/cpu/tool_cores.py (R1, issue #8). The core-limit tests need Linux."""
import os
import subprocess
import sys
import time

import pytest

import src.cpu.tool_cores as tc
from src.cpu.tool_cores import (TIMEOUT_EXIT, allowed_cpus, check_cores, cpuset_cpus, format_cores,
                                online_cpus, parse_cores, run_tool, start_tool, usable_cpus)

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="core limits need Linux")
posix = pytest.mark.skipif(os.name != "posix", reason="run_tool needs /bin/sh")
PY = f'"{sys.executable}"'


def test_parse_and_format_round_trip():
    assert parse_cores("0-3,8, 10-11") == [0, 1, 2, 3, 8, 10, 11]
    assert format_cores([11, 0, 1, 2, 3, 8, 10]) == "0-3,8,10-11"
    assert format_cores(parse_cores("12-23,36-47")) == "12-23,36-47"
    with pytest.raises(ValueError):
        parse_cores("5-2")


@posix
def test_exit_code_passed_through(tmp_path):
    assert run_tool(f'{PY} -c "pass"', str(tmp_path), None, 30) == 0
    assert run_tool(f'{PY} -c "raise SystemExit(3)"', str(tmp_path), None, 30) == 3
    assert run_tool("echo hi > out.txt", str(tmp_path), None, 30) == 0
    assert (tmp_path / "out.txt").read_text().strip() == "hi"  # runs in cwd


@posix
def test_timeout_kills_whole_tree(tmp_path):
    # the shell starts a child that would outlive it; both must be gone after the timeout
    pidfile = tmp_path / "child.pid"
    cmd = f'{PY} -c "import os,time; open(\'{pidfile}\',\'w\').write(str(os.getpid())); time.sleep(60)" & wait'
    t = time.time()
    assert run_tool(cmd, str(tmp_path), None, timeout_s=1.0, grace_s=0.5) == TIMEOUT_EXIT
    assert time.time() - t < 10
    child = int(pidfile.read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_bad_cores_rejected_before_start(tmp_path):
    with pytest.raises(ValueError):
        run_tool("touch x", str(tmp_path), [], 5)
    with pytest.raises(ValueError):
        run_tool("touch x", str(tmp_path), [max(online_cpus()) + 1], 5)
    assert not (tmp_path / "x").exists()


@linux
def test_tool_and_its_children_stay_on_cores(tmp_path):
    cores = usable_cpus()[:2]
    proc = start_tool("sleep 30 & sleep 30 & wait", str(tmp_path), cores)
    try:
        time.sleep(0.5)
        kids = subprocess.run(["pgrep", "-g", str(proc.pid)], capture_output=True, text=True).stdout.split()
        assert len(kids) >= 3  # sh + 2 sleeps
        for pid in kids:
            assert allowed_cpus(int(pid)) == cores
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()


@linux
def test_no_limit_inherits_caller_set(tmp_path):
    proc = start_tool("sleep 5", str(tmp_path), None)
    try:
        time.sleep(0.2)
        assert allowed_cpus(proc.pid) == sorted(os.sched_getaffinity(0))
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()


def test_check_cores_rejects_cores_outside_the_cpuset(monkeypatch):
    # e.g. a Slurm job that holds CPUs 0-1: CPU 2 is online but not ours
    monkeypatch.setattr(tc, "online_cpus", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(tc, "cpuset_cpus", lambda: [0, 1])
    assert check_cores([1, 0, 1]) == [0, 1]
    with pytest.raises(ValueError, match="not allowed"):
        check_cores([1, 2])
    with pytest.raises(ValueError, match="not online"):
        check_cores([7])
    with pytest.raises(ValueError, match="not allowed"):
        run_tool("true", ".", [2], 5)          # refused before anything starts


def test_check_cores_without_a_cpuset(monkeypatch):
    monkeypatch.setattr(tc, "online_cpus", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(tc, "cpuset_cpus", lambda: None)
    assert check_cores([3, 2]) == [2, 3]


@linux
def test_cpuset_contains_this_process_cpus():
    cs = cpuset_cpus()
    if cs is None:
        pytest.skip("no cgroup cpuset to read")
    assert set(os.sched_getaffinity(0)) <= set(cs)


def test_check_cores_keeps_tools_on_this_process_cpus(monkeypatch):
    # started by bench/pin.sh on node 0 (CPUs 0-1 here): a core of the other node is refused
    monkeypatch.setattr(tc, "online_cpus", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(tc, "cpuset_cpus", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(tc, "own_cpus", lambda: [0, 1])
    assert check_cores([1]) == [1]
    with pytest.raises(ValueError, match="outside this process's CPUs"):
        check_cores([2])
    with pytest.raises(ValueError, match="one NUMA node"):
        run_tool("true", ".", [3], 5)
    assert check_cores([2], within_affinity=False) == [2]   # reference runs only


@linux
def test_tool_cannot_leave_the_cpus_the_process_was_started_on(tmp_path):
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        pytest.skip("needs 2 CPUs")
    code = (f'import os, sys; sys.path.insert(0, {str(os.getcwd())!r}); '
            f'from src.cpu.tool_cores import run_tool; '
            f'run_tool("true", ".", [{cpus[-1]}], 5)')
    r = subprocess.run(["taskset", "-c", str(cpus[0]), sys.executable, "-c", code],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "outside this process's CPUs" in r.stderr
