"""The all_experts_on_gpu variant of bench/sweep.py (R2, issue #85). No GPU needed."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
sweep = pytest.importorskip("sweep")

ALL_GPU = {"scheduler_policy": "static", "all_experts_on_gpu": True}


def test_which_variants_run():
    assert sweep.all_gpu(ALL_GPU) and sweep.supported("hybrimoe", ALL_GPU) and sweep.supported("mock", ALL_GPU)
    assert sweep.all_gpu({"all_experts_on_gpu": True})                    # the policy defaults to static
    assert not sweep.all_gpu({"scheduler_policy": "static"})
    assert not sweep.all_gpu({"scheduler_policy": "static", "all_experts_on_gpu": False})
    # only on top of unmodified HybriMoE: not together with a policy or another flag
    assert not sweep.supported("hybrimoe", dict(ALL_GPU, scheduler_policy="tool_aware"))
    assert not sweep.supported("hybrimoe", dict(ALL_GPU, tool_aware_gpu=True))
    assert sweep.make_hook("mock", ALL_GPU, [("none", 0), ("vm", 4)], 8) is None


class Engine:
    def __init__(self):
        self.counts = [0, 0]


class Cache:
    """HybriMoE's split for one decode step, as bench/tool_slowdown.py sees it: the engine counts
    inside HSS, which sends the experts that are not cached to the CPU here."""

    def __init__(self, engine):
        self.engine, self.cached = engine, {0, 1, 2}

    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
        if not generate:
            return [], load_idxs + unload_idxs, org_indexes
        self.engine.counts[0] += len(unload_idxs)
        self.engine.counts[1] += len(load_idxs)
        return unload_idxs, load_idxs, org_indexes

    def get_experts_weights(self, expert_idxs, layer_idx, loading_lock, prefill=False):
        order = sorted(expert_idxs, key=lambda e: e not in self.cached)  # cached first, stable
        return {e: None for e in order}, order


def test_install_sends_every_expert_to_the_gpu_and_counts_what_runs():
    engine = Engine()
    cache = Cache(engine)
    assert cache.calc_experts([0, 1, 2], [40, 41, 42], list(range(6)), True, None)[0] == [40, 41, 42]
    assert engine.counts == [3, 3]                       # as HybriMoE splits it

    engine.counts = [0, 0]
    undo = sweep.install_all_gpu(engine, cache)
    cpu, gpu, order = cache.calc_experts([0, 1, 2], [40, 41, 42], list(range(6)), True, None)
    assert (cpu, gpu, order) == ([], [0, 1, 2, 40, 41, 42], list(range(6)))
    assert engine.counts == [0, 6]                       # what really runs, not what HSS answered
    cache.calc_experts([0, 1], [50], [0, 1, 2], True, None)
    assert engine.counts == [0, 9]
    cache.calc_experts([0, 1, 2], [3], [0, 1, 2, 3], False, None)   # prefill: never counted
    assert engine.counts == [0, 9]
    # HybriMoE's order stays "cached first, then loaded": the GPU computes the cached experts
    # while the misses are copying. In expert order it would wait for a miss with a low id first.
    assert cache.get_experts_weights([42, 1, 7], 1, None)[1] == [1, 42, 7]
    cache.cached = {2}
    assert cache.get_experts_weights([0, 2, 9], 1, None)[1] == [2, 0, 9]     # not [0, 2, 9]
    assert "get_experts_weights" not in vars(cache)                          # never wrapped

    engine.counts = [0, 0]                               # the engine resets its counts per generation
    cache.calc_experts([0], [9], [0, 1], True, None)
    assert engine.counts == [0, 2]
    undo()                                               # takes the forced split away again
    assert cache._taco_fixed_order is False
