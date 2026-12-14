"""src/gpu/expert_place.py, bench/tool_slowdown.py's tool placement, and the driver's --experts check."""
import importlib.util
from pathlib import Path

import pytest

from src.driver import driver
from src.gpu import expert_place as ep

spec = importlib.util.spec_from_file_location(
    "tool_slowdown", Path(__file__).resolve().parents[1] / "bench" / "tool_slowdown.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)


class Cache:
    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
        return [unload_idxs[0]], load_idxs + unload_idxs[1:], org_indexes     # an HSS-like split


def test_install_and_undo():
    c, seen = Cache(), []
    undo = ep.install(c, "cpu", on_place=lambda old, new: seen.append((old, new)))
    assert c.calc_experts([1, 2], [3], [0, 1, 2], True, None) == ([1, 2, 3], [], [0, 1, 2])
    assert seen[0][0] == ([3], [1, 2], [0, 1, 2])
    assert c.calc_experts([1], [3, 4], [0, 1, 2], False, None) == ([3], [1, 4], [0, 1, 2])  # prefill
    undo()
    assert "calc_experts" not in vars(c)
    with pytest.raises(ValueError):
        ep.install(c, "disk")
    assert ts.place_all is ep.place_all


def test_tool_argv():
    assert ts.tool_argv("make", "") == ["/bin/bash", "-c", "make"]
    assert ts.tool_argv("make", "5-8,25-28") == ["taskset", "-c", "5-8,25-28", "/bin/bash", "-c", "make"]
    assert ts.tool_argv("make", "node1") == ["numactl", "--cpunodebind=1", "--membind=1", "/bin/bash", "-c", "make"]


def test_driver_refuses_experts_cpu_with_mock_or_the_during_tool_switch(tmp_path):
    trace = Path(__file__).resolve().parents[1] / "bench" / "traces" / "toy_c.json"
    for extra in (["--engine", "mock"],
                  ["--engine", "hybrimoe", "--policy", "tool_aware", "--set", "cpu_experts_during_tool=none"]):
        with pytest.raises(SystemExit):
            driver.main([str(trace), "--experts", "cpu", "--log", str(tmp_path / "e.jsonl")] + extra)


def test_prefill_split_counts_prefill_only():
    c = Cache()
    ep.install(c, "cpu")
    split = ep.install_prefill_split(c)
    c.calc_experts([1, 2], [3], [0, 1, 2], True, None)            # decode: not counted
    c.calc_experts([1], [3, 4], [0, 1, 2], False, None)           # prefill: HSS's split
    assert split.take() == dict(pf_cached=1.0, pf_uncached=2.0, pf_cpu=1.0, pf_gpu=2.0)
    assert split.take()["pf_cached"] == 0.0
