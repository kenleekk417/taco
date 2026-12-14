"""Tests for src/gpu/gpu_side.py (R2, issue #10).

Part 1 uses a fake cache and runs anywhere: arguments, events and status with tool_aware_gpu off.
Part 2 needs a GPU and HybriMoE (skipped otherwise): a small real KExpertsCache without a model,
so resize and the KV moves run in seconds. The real model is checked with
src/gpu/check_gpu_side.py.
"""
import io
import json
import random
import threading
import time
from types import SimpleNamespace

import pytest

from src.gpu import gpu_side as gs
from src.gpu.gpu_side import MIB, HybrimoeGpuSide
from src.interfaces import EventLog, GpuSide


def events(out):
    return [json.loads(line) for line in out.getvalue().splitlines()]


def names(out, skip=("gpu_status",)):
    return [e["event"] for e in events(out) if e["event"] not in skip]


# --------------------------------------------------------------------------
# Part 1: fake cache, tool_aware_gpu off
# --------------------------------------------------------------------------

class FakeCache:
    """What HybrimoeGpuSide touches when the flag is off; every other attribute is None."""

    def __init__(self, slots=16, layers=range(1, 27), experts=64):
        self.devices_usage = {"cuda:0": list(layers)}
        self.load_size = [slots] * (max(layers) + 1)
        self.expert_num_per_layer = experts
        self.dtype = SimpleNamespace(itemsize=4)
        self.gate_shape = SimpleNamespace(numel=lambda: 360448)  # 1.375 MiB, as DeepSeek-V2-Lite
        self.cached = set(range(slots))
        for a in gs._CACHE_ATTRS:
            if not hasattr(self, a):
                setattr(self, a, None)

    def get_expert_place(self, expert_idxs, layer_idx):
        hit = [e for e in expert_idxs if e in self.cached]
        miss = [e for e in expert_idxs if e not in self.cached]
        return hit, miss, list(range(len(expert_idxs)))

    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
        return [], load_idxs + unload_idxs, org_indexes

    def unload_expert_weights(self, expert_uid, device=None, layer_idx=None):
        return None

    def step(self, experts, generate=True):
        """The two calls KExpertsMarlin.forward makes at the start of a MoE layer."""
        hit, miss, order = self.get_expert_place(experts, 1)
        self.calc_experts(hit, miss, order, generate, None)


def make_off(**kw):
    out, cache = io.StringIO(), FakeCache()
    side = HybrimoeGpuSide(EventLog(out), cache=cache, **kw)
    side._memory = lambda: (8192 * MIB, 3072 * MIB, 3172 * MIB)  # free, allocated, reserved
    return side, cache, out


def test_is_a_gpu_side():
    side, _, _ = make_off(min_slots=2)
    assert isinstance(side, GpuSide) and side.min_slots == 2


def test_missing_cache_attribute_fails_at_construction():
    cache = FakeCache()
    del cache.slots2layer
    with pytest.raises(RuntimeError):
        HybrimoeGpuSide(EventLog(io.StringIO()), cache=cache)


def test_flag_off_resize_is_checked_and_logged_but_changes_nothing():
    side, _, out = make_off()
    for bad in (5, 65):  # below num_experts_per_tok, above the experts of a layer
        with pytest.raises(ValueError):
            side.resize_expert_cache(bad)
    h = side.resize_expert_cache(24)
    assert h.done() and h.error() is None
    assert side.get_gpu_status().cache_slots == 16
    ev = events(out)
    assert [(e["event"], e["value"], e["unit"]) for e in ev[:2]] == [
        ("cache_resize_start", 24, "slots"), ("cache_resize_done", 16, "slots")]


def test_flag_off_kv_calls_log_like_the_mock():
    side, _, out = make_off()
    side.register_session(1, kv_cache=object())
    side.prefetch_kv(1)  # already on the GPU: nothing to do, nothing logged
    side.offload_kv(1)
    side.offload_kv(1)
    side.prefetch_kv(1)
    assert names(out) == ["kv_offload_start", "kv_offload_done", "kv_prefetch_start", "kv_prefetch_done"]
    assert all(e["value"] == 0.0 and e["unit"] == "MB" for e in events(out) if e["event"].endswith("_done"))


def test_unregistered_session_rejected():
    side, _, _ = make_off()
    with pytest.raises(ValueError):
        side.offload_kv(7)
    side.register_session(7, kv_cache=object())
    assert side.offload_kv(7).done()
    side.release_session(7)
    side.release_session(7)  # unknown now: ignored, like the mock
    with pytest.raises(ValueError):
        side.prefetch_kv(7)


def test_register_twice_only_with_the_same_cache():
    side, _, _ = make_off()
    kv = object()
    side.register_session(3, kv)
    side.register_session(3, kv)
    with pytest.raises(ValueError):
        side.register_session(3, object())


def test_hit_counters_count_decode_steps_only():
    side, cache, _ = make_off()
    cache.step([0, 1, 2, 40, 41, 42])              # 3 of 6 cached
    cache.step([0, 1, 2, 3, 4, 5], generate=False)  # prefill: not counted
    st = side.get_gpu_status()
    assert (st.cache_hits, st.cache_lookups, st.hit_rate) == (3, 6, 0.5)
    assert st.pending_copies == 0 and st.slot_mb == 108.0  # 26 layers x 3 x 1.375 MiB, rounded to 2 MiB


def test_hit_rate_covers_the_steps_since_the_last_call():
    side, cache, _ = make_off()
    cache.step([0, 1, 2, 40, 41, 42])
    assert side.get_gpu_status().hit_rate == 0.5
    cache.step([0, 1, 2, 3, 4, 5])
    st = side.get_gpu_status()
    assert st.hit_rate == 1.0 and (st.cache_hits, st.cache_lookups) == (9, 12)
    assert side.get_gpu_status().hit_rate == 1.0  # no step in between: the last rate stays


def test_two_gpu_sides_on_one_cache_count_each_step_once():
    first, cache, _ = make_off()
    wrapped = cache.calc_experts
    cache.step([0, 1, 2, 40, 41, 42])
    second = HybrimoeGpuSide(EventLog(io.StringIO()), cache=cache)  # e.g. the next setting of a sweep
    second._memory = first._memory
    assert cache.calc_experts is wrapped  # not wrapped a second time
    cache.step([0, 1, 2, 3, 4, 5])
    assert (first.get_gpu_status().cache_hits, first.get_gpu_status().cache_lookups) == (9, 12)
    st = second.get_gpu_status()
    assert (st.cache_hits, st.cache_lookups) == (9, 12)  # the totals are the cache's
    assert st.hit_rate == 1.0                             # its window starts when it was created


class SplitCache(FakeCache):
    """Like HybriMoE in decode: cached experts on the GPU, the others on the CPU, and the GPU
    experts returned cached first."""

    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
        return (unload_idxs, load_idxs, org_indexes) if generate else ([], load_idxs + unload_idxs, org_indexes)

    def get_experts_weights(self, expert_idxs, layer_idx, loading_lock, prefill=False):
        order = sorted(expert_idxs, key=lambda e: e not in self.cached)  # cached first, stable
        return {e: None for e in order}, order


def test_all_experts_on_gpu_fixes_the_split_and_the_order_and_can_be_undone():
    from src.gpu.fixed_order import all_experts_on_gpu

    cache = SplitCache()
    side = HybrimoeGpuSide(EventLog(io.StringIO()), cache=cache)
    side._memory = lambda: (0, 0, 0)
    assert cache.calc_experts([0, 1], [40], [0, 1, 2], True, None)[0] == [40]       # 40 on the CPU
    assert cache.get_experts_weights([40, 2, 1], 1, None)[1] == [2, 1, 40]          # cached first

    undo = all_experts_on_gpu(cache)
    assert cache.calc_experts([0, 1], [40], [0, 1, 2], True, None) == ([], [0, 1, 40], [0, 1, 2])
    assert cache.get_experts_weights([40, 2, 1], 1, None)[1] == [1, 2, 40]          # by expert id
    cache.step([0, 1, 2, 40, 41, 42])
    assert side.get_gpu_status().cache_lookups == 6                                 # still counted
    with pytest.raises(RuntimeError):
        all_experts_on_gpu(cache)                                                   # not twice

    undo()
    assert cache.calc_experts([0, 1], [40], [0, 1, 2], True, None)[0] == [40]
    assert "get_experts_weights" not in vars(cache)                                 # the class's method again
    cache.step([0, 1, 2, 3, 4, 5])
    assert side.get_gpu_status().cache_lookups == 12                                # counters survived
    all_experts_on_gpu(cache)()                                                     # can be installed again

    # fixed_order=False (speed sweeps): the split is forced, HybriMoE's order is left alone
    undo = all_experts_on_gpu(cache, fixed_order=False)
    assert cache.calc_experts([0, 1], [40], [0, 1, 2], True, None) == ([], [0, 1, 40], [0, 1, 2])
    assert cache.get_experts_weights([40, 2, 1], 1, None)[1] == [2, 1, 40]          # cached first
    assert "get_experts_weights" not in vars(cache)
    with pytest.raises(RuntimeError):
        all_experts_on_gpu(cache)                                                   # not on top of it
    undo()
    assert cache.calc_experts([0, 1], [40], [0, 1, 2], True, None)[0] == [40]
    cache.step([0, 1, 2, 3, 4, 5])
    assert side.get_gpu_status().cache_lookups == 18                                # counters survived


def test_free_memory_counts_pytorchs_cache_and_respects_the_budget():
    side, _, out = make_off()
    assert side.get_gpu_status().free_mem_mb == 8192 + 100  # GPU free + reserved - allocated
    budget, _, _ = make_off(mem_budget_mb=4096)
    assert budget.get_gpu_status().free_mem_mb == 4096 - 3072
    full, _, _ = make_off(mem_budget_mb=1024)
    assert full.get_gpu_status().free_mem_mb == 0.0
    ev = events(out)[-1]
    assert (ev["src"], ev["event"], ev["unit"]) == ("gpu", "gpu_status", "MB")


def test_from_config_reads_and_checks_the_flags():
    log, cache = EventLog(io.StringIO()), FakeCache()
    side = HybrimoeGpuSide.from_config(log, {}, cache=cache)
    assert (side.tool_aware, side.overlap, side.mem_budget_mb) == (False, False, None)
    side = HybrimoeGpuSide.from_config(log, {"overlap_copies": True, "gpu_mem_budget_mb": 8000}, cache=cache)
    assert (side.tool_aware, side.overlap, side.mem_budget_mb) == (False, True, 8000)
    assert side.chunk == 4 * MIB  # default
    assert HybrimoeGpuSide.from_config(log, {"gpu_copy_chunk_mb": 16}, cache=cache).chunk == 16 * MIB
    assert side.strict_budget is False  # default
    assert HybrimoeGpuSide.from_config(log, {"gpu_strict_budget": True}, cache=cache).strict_budget is True
    for cfg in ({"tool_aware_gpu": "yes"}, {"overlap_copies": 1}, {"gpu_mem_budget_mb": -1},
                {"gpu_mem_budget_mb": True}, {"gpu_copy_chunk_mb": -1}, {"gpu_strict_budget": "yes"}):
        with pytest.raises(ValueError):
            HybrimoeGpuSide.from_config(log, cfg, cache=cache)


def test_worker_keeps_the_error_in_the_handle_and_wait_can_time_out():
    pytest.importorskip("torch")
    failed, gate = [], threading.Event()
    worker = gs._Worker(lambda job, err: failed.append((job.session, err)))
    slow = worker.submit(gate.wait)
    bad = worker.submit(lambda: 1 / 0, session=4)
    slow.wait(timeout=0.05)
    assert not slow.done() and worker.pending == 2  # wait returned after the timeout, still running
    gate.set()
    bad.wait()
    assert slow.done() and slow.error() is None
    assert bad.done() and isinstance(bad.error(), ZeroDivisionError)
    assert failed == [(4, bad.error())] and worker.pending == 0
    worker.close()


# --------------------------------------------------------------------------
# Part 2: a small real KExpertsCache on the GPU
# --------------------------------------------------------------------------

LAYERS, EXPERTS, SLOTS, SHAPE = [1, 2, 3], 8, 4, (16, 32)


def make_real(**kw):
    """(torch, side, cache, log text). Experts 0..3 of every layer start in the cache."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    ex = pytest.importorskip("ktransformers.operators.experts")
    ex.KScoreAwareCache._instance = ex.KExpertsCache._instance = None  # both are singletons
    cfg = SimpleNamespace(n_routed_experts=EXPERTS, num_hidden_layers=4, hidden_size=8, moe_intermediate_size=8)
    ex.KScoreAwareCache(4, EXPERTS)
    cache = ex.KExpertsCache(cfg, load_size=[SLOTS] * 4, shape=torch.Size(SHAPE), prefetch_size=0,
                             dtype=torch.int32, devices_usage={"cuda:0": list(LAYERS)})
    g = torch.Generator().manual_seed(0)
    for layer in LAYERS:
        for e in range(EXPERTS):
            w = [torch.randint(-2 ** 31, 2 ** 31 - 1, SHAPE, dtype=torch.int32, generator=g) for _ in range(3)]
            cache.load_weights_to_storage(*w, e + layer * EXPERTS, torch.int32)
    out = io.StringIO()
    kw.setdefault("tool_aware", True)
    return torch, HybrimoeGpuSide(EventLog(out), cache=cache, min_slots=2, **kw), cache, out


def use(torch, cache, layer, experts):
    """Load `experts` of `layer` onto the GPU the way one MoE layer does."""
    locks = [[torch.cuda.Event() for _ in range(3)] for _ in range(EXPERTS)]
    with gs._LAYER_LOCK:
        hit, miss, order = cache.get_expert_place(experts, layer)
        cache.calc_experts(hit, miss, order, True, torch.ones(EXPERTS, dtype=torch.int64))
        cache.get_experts_weights(experts, layer, locks)


def loaded(cache, layer):
    return {uid - layer * EXPERTS for uid in cache.loaded_experts_idx["cuda:0"][layer]}


def done(handle):
    handle.wait(timeout=60)
    assert handle.done() and handle.error() is None, handle.error()


class FakeKV:
    """The parts of HybriMoE's StaticCache that the KV moves use, with real GPU tensors."""
    is_MLA = True

    def __init__(self, torch, tokens, layers=5, max_pages=4, page_size=64, width=24):
        self.page_size, self.max_pages, self.max_cache_len = page_size, max_pages, max_pages * page_size
        self.key_cache = [torch.randn((max_pages, page_size, 1, width), device="cuda").to(torch.bfloat16)
                          for _ in range(layers)]
        for k in self.key_cache:
            k[-(-tokens // page_size):].zero_()  # pages never written are zero in a StaticCache
        self.value_cache = [None] * layers
        self.past_tokens = [tokens] * layers


def test_regrouping_keeps_the_cache_as_it_was():
    torch, side, cache, _ = make_real()
    assert all(loaded(cache, layer) == set(range(SLOTS)) for layer in LAYERS)
    assert side._pool.problems() == []  # every slot still holds its expert's weights
    assert side.get_gpu_status().cache_slots == SLOTS
    side.close()


def test_grow_adds_free_slots_and_shrink_keeps_the_best_experts():
    torch, side, cache, out = make_real()
    scores = cache.score_aware_cache.priority_scores
    done(side.resize_expert_cache(6))
    assert side.get_gpu_status().cache_slots == 6
    assert all(len(cache.free_memory_slots["cuda:0"][layer]) == 2 for layer in LAYERS)
    for layer in LAYERS:
        use(torch, cache, layer, [6, 7])  # go into the two new slots, nothing is evicted
        assert loaded(cache, layer) == {0, 1, 2, 3, 6, 7}
        scores[layer * EXPERTS:(layer + 1) * EXPERTS] = torch.tensor([.1, .2, .5, .6, 0, 0, .9, .8])
    assert side._pool.problems() == []
    done(side.resize_expert_cache(4))
    for layer in LAYERS:  # 0 and 1 had the lowest scores; 6 and 7 moved out of the removed levels
        assert loaded(cache, layer) == {2, 3, 6, 7}
    assert side._pool.problems() == []
    assert names(out) == ["cache_resize_start", "cache_resize_done"] * 2
    assert [e["value"] for e in events(out) if e["event"] == "cache_resize_done"] == [6, 4]
    side.close()


def test_same_resize_twice_returns_the_same_handle():
    torch, side, cache, out = make_real()
    first = side.resize_expert_cache(6)
    assert side.resize_expert_cache(6) is first
    done(first)
    assert names(out) == ["cache_resize_start", "cache_resize_done"]
    side.close()


def test_memory_is_back_after_grow_and_shrink():
    torch, side, cache, _ = make_real()
    before = torch.cuda.memory_allocated()
    for _ in range(20):
        done(side.resize_expert_cache(8))
        done(side.resize_expert_cache(4))
    assert torch.cuda.memory_allocated() == before and side._pool.problems() == []
    side.close()


def test_growth_over_the_budget_fails_in_the_handle_and_changes_nothing():
    torch, side, cache, out = make_real()
    side.mem_budget_mb = torch.cuda.memory_allocated() / MIB + 1  # room for less than one level
    h = side.resize_expert_cache(6)
    h.wait(timeout=60)
    assert h.done() and isinstance(h.error(), RuntimeError)
    assert side.get_gpu_status().cache_slots == SLOTS and "gpu_error" in names(out)
    side.mem_budget_mb = None
    done(side.resize_expert_cache(6))  # the same call works once there is room
    assert side.get_gpu_status().cache_slots == 6
    side.close()


def test_kv_comes_back_identical():
    for overlap, chunk_mb in ((False, 4.0), (True, 4.0), (True, 0.0), (True, 0.004)):
        for merge_below_mb in (0.0, 1.0):  # one copy per layer / all layers merged
            for tokens in (0, 130, 256):   # empty, partly filled, full
                # chunk 0 = a whole KV queued at once; 0.004 MiB = several chunks per layer
                torch, side, cache, out = make_real(overlap_copies=overlap, merge_below_mb=merge_below_mb,
                                                    copy_chunk_mb=chunk_mb)
                kv = FakeKV(torch, tokens)
                ref = [k.cpu() for k in kv.key_cache]
                side.register_session(1, kv)
                before = torch.cuda.memory_allocated()
                done(side.offload_kv(1))
                assert all(k is None for k in kv.key_cache)
                assert torch.cuda.memory_allocated() < before  # the GPU tensors are really gone
                done(side.prefetch_kv(1))
                torch.cuda.synchronize()
                assert all(torch.equal(k.cpu(), r) for k, r in zip(kv.key_cache, ref))
                moved = [e["value"] for e in events(out) if e["event"] in ("kv_offload_done", "kv_prefetch_done")]
                assert moved == [5 * -(-tokens // 64) * 64 * 24 * 2 / MIB] * 2  # layers x pages x page bytes
                side.close()


def test_kv_calls_are_idempotent():
    torch, side, cache, out = make_real()
    side.register_session(1, FakeKV(torch, 100))
    assert side.prefetch_kv(1).done()  # on the GPU already
    first = side.offload_kv(1)
    assert side.offload_kv(1) is first
    done(first)
    done(side.prefetch_kv(1))
    done(side.prefetch_kv(1))
    assert names(out) == ["kv_offload_start", "kv_offload_done", "kv_prefetch_start", "kv_prefetch_done"]
    side.release_session(1)
    with pytest.raises(ValueError):
        side.offload_kv(1)
    side.close()


def test_prefetch_over_the_budget_goes_ahead_and_leaves_a_trace_or_fails_when_strict():
    for strict in (False, True):
        torch, side, cache, out = make_real(strict_budget=strict)
        kv = FakeKV(torch, 1000, max_pages=16, width=576)  # 5.6 MiB on the GPU
        ref = [k.cpu() for k in kv.key_cache]
        side.register_session(1, kv)
        done(side.offload_kv(1))
        side.mem_budget_mb = torch.cuda.memory_allocated() / MIB + 1  # room for 1 MiB, the KV needs 5.6
        h = side.prefetch_kv(1)
        h.wait(timeout=60)
        over = [e for e in events(out) if e.get("unit") == "over_budget_mib"]
        if strict:  # fails in the Handle, the KV stays on the host, and the same call works later
            assert isinstance(h.error(), RuntimeError) and all(k is None for k in kv.key_cache)
            assert not over and "gpu_error" in names(out)
            side.mem_budget_mb = None
            done(side.prefetch_kv(1))
        else:       # the session must go on: the KV comes back, and one event says by how much
            assert h.done() and h.error() is None
            assert [(e["event"], e["session"]) for e in over] == [("gpu_status", 1)] and 4 < over[0]["value"] < 6
        torch.cuda.synchronize()
        assert all(torch.equal(k.cpu(), r) for k, r in zip(kv.key_cache, ref))
        side.close()


def test_kv_must_be_an_mla_static_cache_when_the_flag_is_on():
    torch, side, cache, _ = make_real()
    with pytest.raises(ValueError):
        side.register_session(1, object())
    side.close()


def test_resize_while_layers_run():
    torch, side, cache, _ = make_real()
    stop, rng = threading.Event(), random.Random(0)

    def decode():
        while not stop.is_set():
            for layer in LAYERS:
                use(torch, cache, layer, rng.sample(range(EXPERTS), 2))

    t = threading.Thread(target=decode)
    t.start()
    try:
        for n in range(30):
            done(side.resize_expert_cache(7 if n % 2 == 0 else 2 + n % 3))
            time.sleep(0.005)
    finally:
        stop.set()
        t.join()
    assert side._pool.problems() == []
    side.close()
