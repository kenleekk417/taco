"""cpu_experts_during_tool (#85): the HSS switch and how tool_aware drives it (no GPU, no model)."""
import io
import json

import pytest

from src.interfaces import EventLog
from src.scheduler import make_scheduler
from src.scheduler.hss_switch import CpuExpertSwitch


class FakeCache:
    """calc_experts like HybriMoE's: decode -> (cpu, gpu, positions) from HSS; prefill -> all on GPU."""
    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
        all_idxs = load_idxs + unload_idxs
        if not generate:
            return [], all_idxs, org_indexes
        return all_idxs[-1:], all_idxs[:-1], org_indexes      # HSS: one expert to the CPU


LOAD, UNLOAD, ORG = [1, 2, 3, 4, 5], [9], [0, 1, 2, 3, 4, 5]


def test_switch_moves_every_decode_expert_to_the_gpu_and_back():
    cache = FakeCache()
    sw = CpuExpertSwitch(cache)
    assert cache.calc_experts(LOAD, UNLOAD, ORG, True, None)[0] == [9]          # HSS as it is
    sw.set_off(True)
    cpu, gpu, org = cache.calc_experts(LOAD, UNLOAD, ORG, True, None)
    assert cpu == [] and gpu == LOAD + UNLOAD and org == ORG
    assert cache.calc_experts(LOAD, UNLOAD, ORG, False, None) == ([], LOAD + UNLOAD, ORG)  # prefill
    sw.set_off(False)
    assert cache.calc_experts(LOAD, UNLOAD, ORG, True, None)[0] == [9]
    assert sw.counts == [1 + 0 + 1, 5 + 6 + 5]               # decode steps only, as sent
    sw.undo()
    assert "calc_experts" not in vars(cache)                 # the class's own method again


def test_switch_keeps_an_earlier_wrapper_and_refuses_a_second_install():
    cache = FakeCache()
    seen = []
    inner = cache.calc_experts

    def counters(*a):                                        # like HybrimoeGpuSide's hit counters
        seen.append(1)
        return inner(*a)

    cache.calc_experts = counters
    sw = CpuExpertSwitch(cache)
    sw.set_off(True)
    cache.calc_experts(LOAD, UNLOAD, ORG, True, None)
    assert seen == [1]                                       # still called
    with pytest.raises(RuntimeError, match="already installed"):
        CpuExpertSwitch(cache)
    sw.undo()
    assert cache.calc_experts is counters


class Recorder:
    """Records set_off calls; in_tool is kept as state (the scheduler sets it on every tool)."""
    def __init__(self):
        self.calls = []
        self.off = False
        self.in_tool = False

    def set_off(self, off):
        self.calls.append(off)
        self.off = off

    def set_in_tool(self, in_tool):
        self.in_tool = in_tool


def sched(mode, switch=None):
    buf = io.StringIO()
    s = make_scheduler({"scheduler_policy": "tool_aware", "cpu_experts_during_tool": mode},
                       EventLog(buf), None, None, cpu_switch=switch)
    return s, buf


def test_off_while_any_tool_runs_back_on_after_the_last():
    sw = Recorder()
    s, buf = sched("none", sw)
    s.on_tool_start(0, "make", 30.0)
    s.on_tool_start(1, "make", 30.0)                         # overlapping tools
    s.on_tool_end(0, 0)
    assert sw.calls == [True]                                # 1 still runs its tool
    s.on_tool_end(1, 0)
    assert sw.calls == [True, False]
    s.on_tool_end(1, 0)                                      # a second end changes nothing
    s.close()
    ev = [json.loads(l) for l in buf.getvalue().splitlines() if '"hss_cpu_experts"' in l]
    assert [e["value"] for e in ev] == [0, 1]


def test_hss_mode_never_turns_the_cpu_off_but_marks_tool_windows():
    sw = Recorder()
    s, _ = sched("hss", sw)
    s.on_tool_start(0, "make", 30.0)
    assert sw.in_tool and sw.calls == []
    s.on_tool_end(0, 0)
    assert not sw.in_tool
    s.close()
    assert sw.calls == []


def test_tool_during_own_turn_does_not_switch():
    sw = Recorder()
    s, _ = sched("none", sw)
    s.on_turn_start(0)
    with pytest.raises(RuntimeError, match="during its turn"):
        s.on_tool_start(0, "make", 30.0)
    s.close()
    assert sw.calls == []                                    # nothing was switched


def test_close_inside_a_tool_puts_hss_back():
    sw = Recorder()
    s, _ = sched("none", sw)
    s.on_tool_start(0, "make", 30.0)
    s.close()
    assert sw.calls == [True, False]


def test_bad_mode_is_rejected():
    with pytest.raises(ValueError, match="hss or none"):
        sched("gpu")


def test_driver_summary_counts_the_switches(tmp_path, monkeypatch):
    from src.driver.driver import main
    monkeypatch.setenv("JOB_DIR", str(tmp_path))
    assert main(["bench/traces/toy_c.json", "--copies", "2", "--parallel", "--policy", "tool_aware",
                 "--set", "cpu_experts_during_tool=none"]) == 0
    head, row = (tmp_path / "summary.csv").read_text().splitlines()
    r = dict(zip(head.split(","), row.split(",")))
    assert r["cpu_experts_during_tool"] == "none" and int(r["cpu_expert_switches"]) >= 2


def test_short_tool_leaves_hss_alone_but_counts_as_tool_time():
    sw = Recorder()
    s, _ = sched("none", sw)
    s.on_tool_start(0, "grep", 0.07)                         # below min_tool_s (0.5 s)
    assert sw.calls == [] and sw.in_tool
    s.on_tool_end(0, 0)
    s.on_tool_start(0, "make", 30.0)
    assert sw.calls == [True]
    s.close()


def test_switch_state_matches_the_tools_under_concurrency():
    import random
    import threading
    class SlowSwitch(Recorder):                              # widens any gap between count and switch
        def set_off(self, off):
            import time
            time.sleep(0.0005)
            super().set_off(off)

    sw = SlowSwitch()
    s, _ = sched("none", sw)
    errors = []

    def worker(sid):
        rnd = random.Random(sid)
        try:
            for _ in range(100):
                s.on_tool_start(sid, "make", 30.0)
                if rnd.random() < 0.5:
                    pass
                s.on_tool_end(sid, 0)
        except Exception as e:                               # pragma: no cover
            errors.append(e)

    def checker():                                           # an assert in a thread is lost: collect
        for _ in range(3000):
            with s._lock:                                    # off must follow the set, always
                if sw.off != bool(s._no_cpu) or sw.in_tool != bool(s._in_tool):
                    errors.append((sw.off, set(s._no_cpu), sw.in_tool, set(s._in_tool)))

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)] + [threading.Thread(target=checker)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s.close()
    assert not errors and sw.off is False and not s._no_cpu


def test_tool_counts_cover_only_tool_windows():
    cache = FakeCache()
    sw = CpuExpertSwitch(cache)
    cache.calc_experts(LOAD, UNLOAD, ORG, True, None)        # no tool: 1 CPU, 5 GPU
    sw.set_in_tool(True)
    cache.calc_experts(LOAD, UNLOAD, ORG, True, None)        # tool, hss: 1 CPU, 5 GPU
    sw.set_off(True)
    cache.calc_experts(LOAD, UNLOAD, ORG, True, None)        # tool, none: 0 CPU, 6 GPU
    assert sw.counts == [2, 16] and sw.tool_counts == [1, 11]
    sw.undo()


# ---- HSS's split per expert-thread count, pinned per cost table (#98) ----

def hss_cpu_experts(cache, cached):
    """CPU experts that HybriMoE's KExpertsCache.HSS (experts.py:1144, our HybriMoE fork main) picks
    for one decode token whose 6 experts include `cached` cached ones. A copy of its loop: GPU 0.5
    per expert, model_cpu_time(1) per CPU expert (intercept on the first), 0.418 per load."""
    order = [("c", i) for i in range(cached)] + [("u", i) for i in range(6 - cached)]
    g = c = m = 0.0
    cpu = 0
    while order:
        is_move = order[0][0] == "u"
        gt = 0.5
        ct, intercept = cache.model_cpu_time(1)
        if cpu == 0:
            ct += intercept
        if is_move and m + 0.418 > g:
            gt += m + 0.418 - g
        if g + gt <= c + ct:
            if is_move:
                m += 0.418
            g += gt
            order.pop(0)
        else:
            c += ct
            cpu += 1
            order.pop(-1)
    return cpu


ONE_PER_K = [1] * 7
# host of the table -> {expert threads: CPU experts for 0..6 cached}, full pool 7 (cpu_infer 8)
EXPECTED_SPLIT = {
    "devbox": {7: [2, 1, 1, 1, 1, 1, 1], 6: ONE_PER_K, 5: ONE_PER_K, 4: ONE_PER_K,
              3: ONE_PER_K, 2: [0] * 7, 1: [0] * 7},
    "r5": {7: [2, 1, 1, 1, 1, 1, 1], 6: ONE_PER_K, 5: ONE_PER_K, 4: ONE_PER_K,
                          3: [1, 0, 0, 0, 0, 0, 0], 2: [0] * 7, 1: [0] * 7},
}


@pytest.mark.parametrize("table", [
    "src/cpu/cost_table.json",
    "results/2026-11-25_r1/15_cost_model/2026-11-25_r1_cost_table_r5.json",
])
def test_hss_split_per_thread_count_is_pinned(table):
    """A refit of the cost table that moves an expert between CPU and GPU fails here, with the
    table in the diff. At 3 threads (a -j10 tool on R5's node 0) the two tables differ (#98)."""
    import os
    from src.cpu.cost_model import CpuCostModel
    from src.scheduler.hss_cost import install_thread_aware_cost
    if not os.path.exists(table):
        pytest.skip(f"{table} not in this checkout")
    host = json.load(open(table, encoding="utf-8")).get("host")
    if host not in EXPECTED_SPLIT:
        pytest.fail(f"new cost table from {host!r}: add its HSS split to EXPECTED_SPLIT")

    class Cache:
        def model_cpu_time(self, token_num):        # HybriMoE's constants (experts.py:1193)
            return 1 * token_num, 0.79

    class Cpu:
        n = 7

        def current_threads(self):
            return self.n

        def get_cpu_status(self):
            from src.interfaces import CpuStatus
            return CpuStatus(active_threads=7, max_threads=7)

    cache, cpu = Cache(), Cpu()
    undo = install_thread_aware_cost(cache, cpu, CpuCostModel.load(table))
    got = {}
    for n in EXPECTED_SPLIT[host]:
        cpu.n = n
        got[n] = [hss_cpu_experts(cache, k) for k in range(7)]
    undo()
    assert got == EXPECTED_SPLIT[host]


def test_switch_events_follow_the_switch_order_under_concurrency():
    """The log must alternate off/on in the order the switch changed (R2, #97): a timeline that
    replays the events draws the switch's real state."""
    import threading
    import time
    sw = Recorder()
    s, buf = sched("none", sw)
    emit = s._decision

    def slow_decision(*a, **k):                              # widens any gap before the write
        time.sleep(0.0005)
        emit(*a, **k)

    s._decision = slow_decision

    def worker(sid):
        for _ in range(100):
            s.on_tool_start(sid, "make", 30.0)
            s.on_tool_end(sid, 0)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s.close()
    values = [json.loads(l)["value"] for l in buf.getvalue().splitlines() if '"hss_cpu_experts"' in l]
    assert values and values == [0, 1] * (len(values) // 2), values[:20]
    assert len(values) == 2 * sw.calls.count(True)           # one event per switch
