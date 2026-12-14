"""The Fig. 5a tool_aware hook in bench/sweep.py (CPU side of R3's scheduler, one session)."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
sweep = pytest.importorskip("sweep")

TOOL_AWARE = {"scheduler_policy": "tool_aware", "tool_aware_cpu": True}
CONDITIONS = [("none", 0), ("vm", 4), ("build", 4)]


class FakeProc:
    returncode = None


def test_which_variants_run():
    assert sweep.supported("hybrimoe", {"scheduler_policy": "static"})
    assert sweep.supported("hybrimoe", TOOL_AWARE)
    assert sweep.supported("mock", dict(TOOL_AWARE, thread_aware_hss=False))
    # anything that needs the GPU side or the full driver is still skipped
    assert not sweep.supported("hybrimoe", dict(TOOL_AWARE, tool_aware_gpu=True))
    assert not sweep.supported("hybrimoe", {"scheduler_policy": "tool_aware"})
    assert not sweep.supported("hybrimoe", {"scheduler_policy": "reactive"})
    assert sweep.make_hook("mock", {"scheduler_policy": "static"}, CONDITIONS, 8) is None


def test_tool_gets_cores_and_experts_shrink_then_everything_comes_back():
    hook = sweep.make_hook("mock", TOOL_AWARE, CONDITIONS, 8)     # mock: 7 threads on CPUs 0-6
    try:
        assert hook.cpu.current_threads() == 7
        seen = []

        def start(cmd, cores):
            seen.append((cmd, cores))
            return FakeProc()

        proc, cores = hook.start("vm", "stress-ng --vm 4 --vm-bytes 1G", start)
        assert isinstance(proc, FakeProc)
        assert cores == "3-6" and seen == [("stress-ng --vm 4 --vm-bytes 1G", "3-6")]
        assert hook.cpu.current_threads() == 2                    # below the 3 CPUs the experts keep
        assert hook.cpu.get_cpu_status().expert_cores == [0, 1, 2]
        hook.end(-15)
        assert hook.cpu.current_threads() == 7
        assert hook.cpu.get_cpu_status().expert_cores == list(range(7))
    finally:
        hook.close()


def test_build_threads_come_from_the_command():
    hook = sweep.make_hook("mock", TOOL_AWARE, [("none", 0), ("build", 2)], 8)
    try:
        _, cores = hook.start("build", "make -s -C /x -j 2", lambda cmd, cores: FakeProc())
        assert cores == "5-6"
        hook.end(0)
    finally:
        hook.close()


def test_failed_start_gives_the_cores_back():
    hook = sweep.make_hook("mock", TOOL_AWARE, CONDITIONS, 8)

    def boom(cmd, cores):
        raise OSError("no taskset")

    try:
        with pytest.raises(OSError):
            hook.start("vm", "stress-ng --vm 4", boom)
        assert hook.cpu.current_threads() == 7
    finally:
        hook.close()


def test_csv_has_the_new_columns_last():
    assert sweep.COLUMNS[-3:-1] == ["expert_threads", "tool_cores"]      # phase_ms (#105) comes after them


def test_one_point_writes_rows_with_threads_and_cores(tmp_path, monkeypatch):
    """run_point() end to end with the mock engine (Linux calls replaced, tool = sleep)."""
    import argparse
    import csv
    import signal

    import tool_slowdown as ts
    monkeypatch.setattr(sweep.os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    monkeypatch.setattr(ts, "physical_cores", lambda cpus: 8)
    monkeypatch.setattr(ts, "report_memory", lambda log: "0")
    monkeypatch.setattr(ts, "tool_commands", lambda cfg, build_dir: {"vm": ("sleep 30", "sleep")})
    started = []
    real_start = ts.start_tool
    monkeypatch.setattr(ts, "start_tool", lambda cmd, cores: started.append(cores) or real_start(cmd, ""))
    monkeypatch.setattr(signal, "signal", lambda *a: None)    # run_point sets handlers
    cfg = {"sweep": {"param": "cpu_infer", "values": [8]}, "cpu_infer": 8, "cache_size": 16,
           "prefetch_size": 0, "decode_tokens": 4, "runs": 1, "warmup_runs": 0, "tool_warmup_s": 0,
           "cooldown_s": 0, "prompt": "x", "conditions": [{"tool": "none"}, {"tool": "vm", "threads": 4}],
           "variants": {"tool_aware": TOOL_AWARE}}
    out = tmp_path / "point.csv"
    with open(out, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=sweep.COLUMNS).writeheader()
    args = argparse.Namespace(engine="mock", out=str(out), machine="test",
                              config=str(REPO / "configs/sweep_cores.yaml"))
    sweep.run_point(args, cfg, 8, "tool_aware")
    rows = list(csv.DictReader(open(out)))
    assert [(r["tool"], r["expert_threads"], r["tool_cores"]) for r in rows] == [
        ("none", "7", "-"), ("vm", "2", "3-6")]
    assert started == ["3-6"]
