"""src/gpu/decode_phases.py and the two measurement keys of bench/sweep.py (R2, #105). No GPU needed."""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bench"))
from src.gpu.decode_phases import ALL, DecodePhases, format_phases, parse_phases  # noqa: E402

sweep = pytest.importorskip("sweep")


class Clock:
    """Time moves only when the fakes say so, in seconds."""

    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def spend(self, ms):
        self.t += ms / 1000


def make():
    clock = Clock()

    class Cache:
        def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
            clock.spend(2)                                   # hss
            return ([], load_idxs + unload_idxs, org_indexes) if not generate else (unload_idxs, load_idxs, org_indexes)

        def get_experts_weights(self, expert_idxs, layer_idx, loading_lock, prefill=False):
            clock.spend(3)                                   # load
            return {e: None for e in expert_idxs}, list(expert_idxs)

    class Cpu:
        def submit_for_one_decode(self, *a):
            clock.spend(1)                                   # cpu_submit

        def sync_for_one_decode(self):
            clock.spend(7)                                   # cpu_wait
            return "out"

    class Layer:
        """The call order of KExpertsMarlin.forward in a decode step."""

        def __init__(self, cache):
            self.cache, self.cpu_experts = cache, Cpu()

        def forward(self, generate=True, cpu=True):
            clock.spend(40)                                  # gate: reading the expert ids waits for the GPU
            cpu_idxs, gpu_idxs, _ = self.cache.calc_experts([0, 1], [5] if cpu else [], [0, 1, 2], generate, None)
            if cpu_idxs:
                self.cpu_experts.submit_for_one_decode(cpu_idxs)
            self.cache.get_experts_weights(gpu_idxs, 0, None)
            clock.spend(10)                                  # gpu: queueing the kernels
            if cpu_idxs:
                self.cpu_experts.sync_for_one_decode()
            return "hidden"

    cache = Cache()
    return clock, cache, Layer, Cpu, Layer(cache)


def test_phases_of_decode_layers_and_the_rest_of_the_token():
    clock, cache, Layer, Cpu, layer = make()
    phases = DecodePhases(cache, Layer, Cpu, clock=clock)
    t0 = clock()
    for _ in range(2):                       # 2 decode steps of 3 MoE layers, 5 ms outside each layer
        for _ in range(3):
            assert layer.forward() == "hidden"
            clock.spend(5)
    ms = phases.per_token(clock() - t0, 2)
    assert phases.layers == 6
    assert ms == pytest.approx({"gate": 120, "hss": 6, "cpu_submit": 3, "load": 9, "cpu_wait": 21, "gpu": 30,
                                "rest": 15})
    assert sum(ms.values()) == pytest.approx(1000 * (clock() - t0) / 2)      # nothing lost, nothing twice

    phases.reset()
    layer.forward(cpu=False)                 # no expert on the CPU: no submit, no wait
    ms = phases.per_token(0.055, 1)
    assert (ms["cpu_submit"], ms["cpu_wait"]) == (0, 0) and ms["gate"] == pytest.approx(40)


def test_prefill_layers_and_calls_outside_a_layer_are_not_counted():
    clock, cache, Layer, Cpu, layer = make()
    phases = DecodePhases(cache, Layer, Cpu, clock=clock)
    layer.forward(generate=False)            # prefill
    cache.get_experts_weights([1], 0, None)  # e.g. a prefetch outside any layer
    assert phases.layers == 0 and all(v == 0 for v in phases.totals.values())
    assert all(v != v for v in phases.per_token(1.0, 0).values())            # no decode step: nan


def test_it_keeps_earlier_wrappers_and_undo_restores_everything():
    clock, cache, Layer, Cpu, layer = make()
    calls = []
    inner = cache.calc_experts
    cache.calc_experts = lambda *a: calls.append(a[3]) or inner(*a)         # e.g. all_experts_on_gpu
    earlier = cache.calc_experts
    orig = (Layer.forward, Cpu.submit_for_one_decode, Cpu.sync_for_one_decode)
    phases = DecodePhases(cache, Layer, Cpu, clock=clock)
    with pytest.raises(RuntimeError):
        DecodePhases(cache, Layer, Cpu, clock=clock)                          # not twice
    layer.forward()
    assert calls == [True] and phases.totals["hss"] == pytest.approx(0.002)  # the earlier wrapper ran, and is timed
    phases.undo()
    assert cache.calc_experts is earlier and "get_experts_weights" not in vars(cache)
    assert (Layer.forward, Cpu.submit_for_one_decode, Cpu.sync_for_one_decode) == orig
    DecodePhases(cache, Layer, Cpu, clock=clock).undo()                       # can be installed again


def test_a_layer_that_raises_leaves_no_open_layer():
    clock, cache, Layer, Cpu, layer = make()
    phases = DecodePhases(cache, Layer, Cpu, clock=clock)
    cache_get = cache.get_experts_weights
    cache.get_experts_weights = lambda *a, **k: (_ for _ in ()).throw(ValueError("boom"))
    with pytest.raises(ValueError):
        layer.forward()
    cache.get_experts_weights = cache_get
    assert phases._open is None
    layer.forward()
    assert phases.layers == 2                # the failed layer had reached the split, so it counts too


def test_the_csv_cell_round_trips():
    ms = {name: i + 0.25 for i, name in enumerate(ALL)}
    cell = format_phases(ms)
    assert cell.startswith("gate=0.25;hss=1.25;") and cell.endswith("rest=6.25")
    assert parse_phases(cell) == ms
    assert parse_phases("-") == {} and parse_phases("") == {}


# ---- bench/sweep.py: tool_cores_apart and phase_times ---------------------------------------

STATIC = {"scheduler_policy": "static"}


def test_the_measurement_keys_go_with_static_and_all_gpu_only():
    assert sweep.COLUMNS[-1] == "phase_ms"
    assert sweep.supported("hybrimoe", dict(STATIC, phase_times=True))
    assert sweep.supported("hybrimoe", dict(STATIC, tool_cores_apart=4, phase_times=True))
    assert sweep.supported("hybrimoe", dict(STATIC, all_experts_on_gpu=True, tool_cores_apart=4))
    assert sweep.all_gpu(sweep.system_flags(dict(STATIC, all_experts_on_gpu=True, phase_times=True)))
    assert not sweep.supported("hybrimoe", dict(STATIC, tool_cores_apart=-1))
    assert not sweep.supported("hybrimoe", dict(STATIC, tool_cores_apart="4"))
    # tool_aware places the tool itself
    ta = {"scheduler_policy": "tool_aware", "tool_aware_cpu": True}
    assert sweep.supported("hybrimoe", ta) and not sweep.supported("hybrimoe", dict(ta, tool_cores_apart=4))
    assert not sweep.supported("hybrimoe", dict(ta, phase_times=True))
    assert sweep.system_flags(dict(STATIC, phase_times=True, tool_cores_apart=4)) == STATIC


def test_split_cpus_gives_the_tools_whole_physical_cores_from_the_top():
    groups = [[c, c + 20] for c in range(10)]                # r5's node 0: CPUs 0-9 and 20-29
    decode, tool = sweep.split_cpus(set(range(10)) | set(range(20, 30)), 4, groups)
    assert decode == [0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25]
    assert tool == [6, 7, 8, 9, 26, 27, 28, 29]
    assert not set(decode) & set(tool)
    with pytest.raises(SystemExit):
        sweep.split_cpus(range(20), 9, groups)               # 1 core left for decode
    with pytest.raises(SystemExit):
        sweep.split_cpus(range(20), 0, groups)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux only")
def test_confine_process_pins_every_thread_and_can_be_checked():
    import threading
    before = os.sched_getaffinity(0)
    if len(before) < 2:
        pytest.skip("needs 2 CPUs")
    stop = threading.Event()
    t = threading.Thread(target=stop.wait)
    t.start()
    try:
        keep = set(sorted(before)[:1])
        assert sweep.threads_outside(keep) != []             # nothing is confined yet
        sweep.confine_process(keep)
        assert sweep.threads_outside(keep) == []             # the main thread and the one started before
    finally:
        sweep.confine_process(before)
        stop.set()
        t.join()


def test_percentiles_per_layer_and_cpu_wait_only_where_the_cpu_had_experts():
    clock, cache, Layer, Cpu, layer = make()
    phases = DecodePhases(cache, Layer, Cpu, clock=clock)
    for _ in range(3):
        layer.forward()                      # with a CPU expert: 63 ms per layer, 7 ms wait
    layer.forward(cpu=False)                 # no CPU expert: 55 ms, no wait sample
    pct = phases.percentiles()
    assert pct["layer_n"] == 4 and pct["cw_n"] == 3
    assert pct["cw_p50"] == pytest.approx(7) and pct["cw_p99"] == pytest.approx(7)
    assert pct["layer_p50"] == pytest.approx(63) and pct["layer_p99"] == pytest.approx(63)
    from src.gpu.decode_phases import format_percentiles
    cell = format_percentiles(pct)
    assert cell.startswith("layer_n=4;layer_p50=63.000") and "cw_n=3" in cell
    assert parse_phases(format_phases(phases.per_token(0.25, 1)) + ";" + cell)["cw_p75"] == pytest.approx(7)
    phases.reset()
    assert phases.percentiles()["cw_n"] == 0
