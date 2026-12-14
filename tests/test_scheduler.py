"""Scheduler policies with fake CPU and GPU sides (no GPU, no model)."""
import io
import json
import sys
import time

import pytest

from src.driver.driver import Driver, MockEngine
from src.driver.trace import parse_trace
from src.interfaces import CpuStatus, EventLog, GpuStatus, MockCpuSide, MockScheduler
from src.scheduler import ReactivePolicy, ToolAwarePolicy, make_scheduler, tool_cores_wanted

# 6 physical cores with hyperthreads: [0, 6], [1, 7], ..., [5, 11]
GROUPS = [[c, c + 6] for c in range(6)]
ALL = sorted(c for g in GROUPS for c in g)


class FakeCpu:
    def __init__(self, max_threads=9):
        self.max, self.calls = max_threads, []

    def get_cpu_status(self):
        return CpuStatus(active_threads=self.max, max_threads=self.max, expert_cores=ALL)

    def set_expert_threads(self, n, cores):
        assert 1 <= n <= self.max and (n < len(cores) or n == self.max), (n, cores)
        self.calls.append((n, sorted(cores)))

    def current_threads(self):
        return self.calls[-1][0] if self.calls else self.max


class Done:
    def done(self): return True
    def wait(self, timeout=None): return None
    def error(self): return None


class FakeGpu:
    min_slots = 6

    def __init__(self, slots=16, free_mb=5000.0, slot_mb=108.0):
        self.slots, self.free_mb, self.slot = slots, free_mb, slot_mb
        self.calls = []

    def get_gpu_status(self):
        return GpuStatus(free_mem_mb=self.free_mb, cache_slots=self.slots, hit_rate=0.0,
                         pending_copies=0, slot_mb=self.slot)

    def offload_kv(self, sid):
        self.calls.append(("offload", sid))
        return Done()

    def prefetch_kv(self, sid):
        self.calls.append(("prefetch", sid))
        return Done()

    def resize_expert_cache(self, slots):
        assert slots >= self.min_slots
        self.slots = slots
        self.calls.append(("resize", slots))
        return Done()


def tool_aware(cpu=None, gpu=None, kv_mb=486.0, others=True, **cfg):
    log = EventLog(io.StringIO())
    s = make_scheduler({"scheduler_policy": "tool_aware", **cfg}, log, cpu, gpu, kv_mb=kv_mb,
                       core_groups=GROUPS)
    if others:                     # another session is active, so the GPU side may act
        s.on_turn_start(99)
        s.on_turn_end(99)
    return s, log


# ---- parsing --------------------------------------------------------------

@pytest.mark.parametrize("cmd, want", [
    ("make -j4", 4), ("make -j 8 && make test", 8), ("make --jobs=6", 6),
    ("pytest -q -n 3 tests", 3), ("python -m pytest -n 4", 4),
    ("sed -i 's/a/b/' src/stats.c && make -j4", 4),
    ("head -n 5 f", 1), ("grep -rn count_above src", 1), ("make test", 1),
])
def test_tool_cores_wanted(cmd, want):
    assert tool_cores_wanted(cmd, cmd.split()[0], {}) == want


def test_tool_cores_from_table():
    assert tool_cores_wanted("stress-ng --vm 2", "stress-ng", {"stress-ng": 3}) == 3


# ---- static ---------------------------------------------------------------

def test_static_changes_nothing():
    cpu, gpu = FakeCpu(), FakeGpu()
    s = make_scheduler({"scheduler_policy": "static"}, EventLog(io.StringIO()), cpu, gpu, kv_mb=486)
    assert s.on_tool_start(0, "make", 30.0, cmd="make -j4") is None
    s.on_tool_end(0, 0)
    assert cpu.calls == [] and gpu.calls == []


def test_unknown_policy():
    with pytest.raises(ValueError, match="scheduler_policy"):
        make_scheduler({"scheduler_policy": "magic"}, EventLog(io.StringIO()))


# ---- tool_aware, CPU side -------------------------------------------------

def test_tool_gets_whole_cores_from_the_top_and_experts_shrink():
    cpu = FakeCpu()
    s, _ = tool_aware(cpu)
    cores = s.on_tool_start(0, "make", 5.0, cmd="make -j2")
    assert cores == [4, 5, 10, 11]                           # 2 physical cores, both threads
    n, expert = cpu.calls[-1]
    assert n == 7 and expert == [0, 1, 2, 3, 6, 7, 8, 9]     # 9 - 2 threads, on the rest
    s.on_tool_end(0, 0)
    assert cpu.calls[-1] == (9, ALL)                         # back to the full pool
    s.close()


def test_overlapping_tools_restore_correctly():
    cpu = FakeCpu()
    s, _ = tool_aware(cpu)
    a = s.on_tool_start(0, "make", 5.0, cmd="make -j2")
    b = s.on_tool_start(1, "make", 5.0, cmd="make -j2")
    assert not set(a) & set(b) and cpu.calls[-1][0] == 3     # 9 - 4, capped below the 4 CPUs left
    s.on_tool_end(0, 0)
    assert cpu.calls[-1][0] == 7 and not set(cpu.calls[-1][1]) & set(b)   # b keeps its cores
    s.on_tool_end(1, 0)
    assert cpu.calls[-1] == (9, ALL)
    s.close()


def test_experts_keep_their_floor():
    cpu = FakeCpu()
    s, _ = tool_aware(cpu, min_expert_cores=2)
    cores = s.on_tool_start(0, "make", 5.0, cmd="make -j32")
    assert len(cores) == 8                                   # 4 of 6 physical cores
    n, expert = cpu.calls[-1]
    assert len(expert) == 4 and n == 3                       # below the 4 CPUs left (R1 #37)
    s.close()


def test_one_thread_pool_keeps_its_thread_and_moves_off_the_tool():
    """cpu_infer 2 (one compute thread): the floor of 2 threads must not exceed the pool (run 3's sweep)."""
    cpu = FakeCpu(max_threads=1)
    s, _ = tool_aware(cpu)
    cores = s.on_tool_start(0, "make", 5.0, cmd="make -j10")
    assert len(cores) == 8                                   # 4 of 6 physical cores, floor of 2 kept
    n, expert = cpu.calls[-1]
    assert n == 1 and not set(expert) & set(cores)           # the one thread, away from the tool
    s.on_tool_end(0, 0)
    assert cpu.calls[-1] == (1, ALL)
    s.close()


def test_r5_node0_tool_does_not_cost_threads_while_cores_remain():
    # R5's node 0: 10 physical cores with siblings, cpu_infer 8 -> 7 expert threads (#57 q1).
    groups = [[c, c + 20] for c in range(10)]
    cpu = FakeCpu(max_threads=7)
    cpu.get_cpu_status = lambda: CpuStatus(active_threads=7, max_threads=7,
                                           expert_cores=sorted(c for g in groups for c in g))
    s = make_scheduler({"scheduler_policy": "tool_aware", "split_cores_alone": True},
                       EventLog(io.StringIO()), cpu, None, core_groups=groups)
    a = s.on_tool_start(0, "make", 60.0, cmd="make -j4")
    assert len(a) == 8 and cpu.calls[-1][0] == 7             # 6 cores / 12 CPUs left: keep all 7
    b = s.on_tool_start(1, "make", 60.0, cmd="make -j4")
    assert len(b) == 8 and cpu.calls[-1][0] == 3             # 2 cores / 4 CPUs left: below 4
    s.on_tool_end(0, 0)
    assert cpu.calls[-1][0] == 7
    s.close()


def test_short_tool_left_alone():
    cpu = FakeCpu()
    s, _ = tool_aware(cpu, min_tool_s=0.5)
    assert s.on_tool_start(0, "grep", 0.1, cmd="grep -rn x src") is None
    s.on_tool_end(0, 0)
    assert cpu.calls == []
    s.close()


def test_tool_during_own_turn_is_an_error():
    s, _ = tool_aware(FakeCpu())
    s.on_turn_start(0)
    with pytest.raises(RuntimeError, match="during its turn"):
        s.on_tool_start(0, "make", 5.0, cmd="make -j2")
    s.close()


def test_decision_overhead_below_1ms():
    s, _ = tool_aware(FakeCpu(), FakeGpu(), min_offload_s=1e9)    # CPU path only
    t0 = time.perf_counter()
    for i in range(200):
        s.on_tool_start(i, "make", 5.0, cmd="make -j2")
        s.on_tool_end(i, 0)
    per_event = (time.perf_counter() - t0) / 400
    s.close()
    assert per_event < 1e-3, per_event


# ---- tool_aware, GPU side -------------------------------------------------

def test_offload_grow_then_shrink_and_prefetch_at_tool_end():
    gpu = FakeGpu(slots=16)
    s, _ = tool_aware(gpu=gpu, min_offload_s=1.0, prefetch_lead_s=0.5)
    s.on_turn_start(0)
    s.on_turn_end(0)
    s.on_tool_start(0, "make", 30.0, cmd="make -j4")
    assert gpu.calls[0] == ("offload", 0)                    # at once, not on the worker
    s.drain()
    assert gpu.calls[1] == ("resize", 20)                    # 486 MiB // 108 MiB = 4 slots
    s.on_tool_end(0, 0)                                      # before the timer
    s.drain()
    assert gpu.calls[2:] == [("resize", 16), ("prefetch", 0)]  # shrink first, then the KV
    s.close()
    assert len(gpu.calls) == 4                               # the cancelled timer did nothing


def test_timer_brings_the_kv_back_before_the_tool_ends():
    gpu = FakeGpu(slots=16)
    s, _ = tool_aware(gpu=gpu, min_offload_s=0.1, prefetch_lead_s=0.2)
    s.on_tool_start(0, "make", 0.4, cmd="make")
    time.sleep(0.5)                                          # timer at 0.4 - 0.2 s
    s.drain()
    assert gpu.calls == [("offload", 0), ("resize", 20), ("resize", 16), ("prefetch", 0)]
    s.on_tool_end(0, 0)
    s.drain()
    assert len(gpu.calls) == 4                               # nothing twice
    s.close()


def test_two_sessions_each_take_back_their_own_slots():
    gpu = FakeGpu(slots=16)
    s, _ = tool_aware(gpu=gpu, min_offload_s=1.0)
    s.on_tool_start(0, "make", 30.0)
    s.on_tool_start(1, "make", 30.0)
    s.drain()
    assert gpu.slots == 24
    s.on_tool_end(0, 0)
    s.drain()
    assert gpu.slots == 20 and ("prefetch", 0) in gpu.calls and ("prefetch", 1) not in gpu.calls
    s.on_tool_end(1, 0)
    s.drain()
    assert gpu.slots == 16
    s.close()


def test_short_tool_keeps_kv_on_gpu():
    gpu = FakeGpu()
    s, _ = tool_aware(gpu=gpu, min_offload_s=1.0)
    s.on_tool_start(0, "make", 0.2)
    s.on_tool_end(0, 0)
    s.close()
    assert gpu.calls == []


# ---- tool_aware without estimates (use_estimates false, run 4) ------------

def test_without_estimates_offload_waits_and_kv_returns_at_tool_end():
    gpu = FakeGpu(slots=16)
    s, _ = tool_aware(gpu=gpu, use_estimates=False, min_offload_s=0.1, prefetch_lead_s=0.5)
    s.on_tool_start(0, "make", 0.0, cmd="make -j4")          # the estimate is not read
    assert gpu.calls == []                                   # nothing before min_offload_s
    time.sleep(0.3)
    s.drain()
    assert gpu.calls == [("offload", 0), ("resize", 20)]
    time.sleep(0.3)                                          # no early bring-back timer
    s.drain()
    assert len(gpu.calls) == 2
    s.on_tool_end(0, 0)
    s.drain()
    assert gpu.calls[2:] == [("resize", 16), ("prefetch", 0)]
    s.close()


def test_without_estimates_short_tool_never_offloads():
    gpu = FakeGpu()
    s, _ = tool_aware(gpu=gpu, use_estimates=False, min_offload_s=0.3)
    s.on_tool_start(0, "make", 1e6, cmd="make")              # a huge estimate changes nothing
    s.on_tool_end(0, 0)                                      # ends before the timer
    time.sleep(0.45)
    s.drain()
    s.close()
    assert gpu.calls == []


def test_without_estimates_cpu_side_acts_on_every_tool():
    with_est, _ = tool_aware(FakeCpu(), min_tool_s=0.5)
    assert with_est.on_tool_start(0, "make", 0.1, cmd="make -j2") is None   # too short by estimate
    with_est.close()
    cpu = FakeCpu()
    s, _ = tool_aware(cpu, use_estimates=False, min_tool_s=0.5)
    assert s.on_tool_start(0, "make", 0.1, cmd="make -j2") is not None
    s.on_tool_end(0, 0)
    assert cpu.calls[-1][0] == cpu.max                       # everything back
    s.close()


def test_without_estimates_one_session_keeps_its_kv():
    gpu = FakeGpu()
    s, _ = tool_aware(gpu=gpu, others=False, use_estimates=False, min_offload_s=0.05)
    s.on_turn_start(0)
    s.on_turn_end(0)
    s.on_tool_start(0, "make", 0.0, cmd="make")
    time.sleep(0.2)
    s.drain()
    s.on_tool_end(0, 0)
    s.close()
    assert gpu.calls == []


def test_use_estimates_must_be_a_bool():
    with pytest.raises(ValueError, match="use_estimates"):
        make_scheduler({"scheduler_policy": "tool_aware", "use_estimates": "no"}, EventLog(io.StringIO()))


# ---- reactive -------------------------------------------------------------

def reactive(gpu, **cfg):
    c = {"scheduler_policy": "reactive", "low_free_mb": 1000, "high_free_mb": 3000,
         "reactive_hold_s": 0.0, **cfg}
    return make_scheduler(c, EventLog(io.StringIO()), None, gpu, kv_mb=486, start=False)


def test_reactive_ignores_tools_and_follows_memory():
    gpu = FakeGpu(slots=16, free_mb=500)
    s = reactive(gpu)
    assert s.on_tool_start(0, "make", 30.0, cmd="make -j8") is None
    assert gpu.calls == []
    s.step()
    assert gpu.calls == [("resize", 14)]                     # low: shrink by 2
    gpu.free_mb = 5000
    s.step()
    assert gpu.calls[-1] == ("resize", 16)                   # room: grow by 2
    s.close()


def test_reactive_offloads_only_idle_sessions():
    gpu = FakeGpu(slots=6, free_mb=500)                      # cache already at min_slots
    s = reactive(gpu)
    for sid in (0, 1):
        s.on_turn_start(sid)
        s.on_turn_end(sid)
    s.on_turn_start(0)                                       # session 0 is decoding again
    s.step()
    assert gpu.calls == [("offload", 1)]
    s.step()
    assert gpu.calls == [("offload", 1)]                     # 1 already out, 0 is decoding
    s.close()


# ---- with the driver ------------------------------------------------------

PY = f'"{sys.executable}"'


def test_driver_passes_the_command_and_old_schedulers_still_work(tmp_path):
    seen = []

    class Recorder(MockScheduler):
        def on_tool_start(self, session_id, tool_name, est_seconds, cmd=""):
            seen.append(cmd)
            return None

    trace = parse_trace({"session": "t", "turns": [
        {"user": "Build it, long enough.", "tool": {"cmd": f"{PY} -c pass", "cwd": ".", "est_seconds": 1}}]})
    log = EventLog(io.StringIO())
    Driver(MockEngine(), Recorder(log), MockCpuSide(log), log, repo_root=tmp_path).run([trace])
    assert seen == [f"{PY} -c pass"]
    Driver(MockEngine(), MockScheduler(log), MockCpuSide(log), log, repo_root=tmp_path).run([trace])


def test_driver_with_tool_aware_scheduler(tmp_path):
    buf = io.StringIO()
    log = EventLog(buf)
    cpu = MockCpuSide(log)                                   # 9 threads on CPUs 0-8
    s = make_scheduler({"scheduler_policy": "tool_aware", "min_expert_cores": 2,
                        "split_cores_alone": True}, log, cpu, None, core_groups=[[c] for c in range(9)])
    trace = parse_trace({"session": "t", "turns": [
        {"user": "Build it, long enough.",
         "tool": {"cmd": f"{PY} -c pass && echo -j3", "cwd": ".", "est_seconds": 2}},
        {"user": "Again.", "tool": None}]})
    res = Driver(MockEngine(), s, cpu, log, repo_root=tmp_path).run([trace])[0]
    s.close()
    assert [t.exit_code for t in res.tools] == [0]
    ev = [json.loads(l) for l in buf.getvalue().splitlines()]
    threads = [e["value"] for e in ev if e["event"] == "expert_threads_set"]
    assert threads == [5, 9]       # 9 - 3 = 6, capped below the 6 CPUs left; then the full pool
    names = [e["event"] for e in ev if e["src"] == "driver"]
    assert names == ["turn_start", "turn_end", "tool_start", "tool_end", "turn_start", "turn_end"]


def test_one_session_keeps_its_kv_on_the_gpu():
    gpu = FakeGpu()
    s, _ = tool_aware(gpu=gpu, others=False, min_offload_s=1.0)
    s.on_turn_start(0)
    s.on_turn_end(0)
    s.on_tool_start(0, "make", 30.0)
    s.on_tool_end(0, 0)
    s.drain()
    assert gpu.calls == []
    s.on_turn_start(1)                                       # a second session arrives
    s.on_turn_end(1)
    s.on_tool_start(0, "make", 30.0)
    s.drain()
    assert gpu.calls[0] == ("offload", 0)
    s.on_tool_end(0, 0)
    s.on_session_end(1)                                      # alone again
    s.drain()
    gpu.calls.clear()
    s.on_tool_start(0, "make", 30.0)
    s.close()
    assert gpu.calls == []


def test_failed_grow_is_undone():
    class Full(FakeGpu):
        def resize_expert_cache(self, slots):
            class Err(Done):
                def error(self): return MemoryError("over the GPU budget")
            if slots > self.slots:
                self.calls.append(("resize-failed", slots))
                return Err()
            return super().resize_expert_cache(slots)

    gpu = Full(slots=16)
    s, _ = tool_aware(gpu=gpu, min_offload_s=1.0)
    s.on_tool_start(0, "make", 30.0)
    s.drain()
    assert s._slots == 16 and 0 not in s._extra              # count undone
    s.on_tool_end(0, 0)
    s.drain()
    s.close()
    assert gpu.calls == [("offload", 0), ("resize-failed", 20), ("prefetch", 0)]   # no shrink


# ---- thread-aware HSS cost (R1's hss_cost.py) ----------------------------

def test_hss_cost_follows_the_thread_count():
    from src.cpu.cost_model import CpuCostModel
    from src.scheduler.hss_cost import install_thread_aware_cost

    class Cache:
        def model_cpu_time(self, token_num):
            return 1 * token_num, 0.79

    cache, cpu = Cache(), FakeCpu(max_threads=9)
    model = CpuCostModel.load("src/cpu/cost_table.json")
    undo = install_thread_aware_cost(cache, cpu, model)
    assert cache.model_cpu_time(3) == (3, 0.79)              # full pool: exactly HybriMoE's
    cpu.set_expert_threads(3, ALL)
    t, i = cache.model_cpu_time(3)
    assert t > 3                                             # fewer threads: CPU looks slower
    undo()
    assert cache.model_cpu_time(3) == (3, 0.79)


# ---- run summary, diagnosis, preflight -----------------------------------

def test_summary_counts_our_decision_units(tmp_path):
    from src.scheduler.summarize import summarize
    buf = io.StringIO()
    log = EventLog(buf)
    for sid in (0, 1):
        log.emit("driver", "turn_start", session=sid)
        log.emit("driver", "turn_end", session=sid)
    log.emit("sched", "decision", session=0, value=486, unit="kv_offload_mb")
    log.emit("sched", "decision", session=0, value=20, unit="cache_slots")
    log.emit("sched", "decision", session=0, value=486, unit="kv_prefetch_mb")
    log.emit("driver", "tool_start", session=1, value=1, unit="est_s")
    log.emit("driver", "tool_end", session=1, value=-1, unit="exit_code")
    row = summarize(buf.getvalue().splitlines())
    assert (row["sessions"], row["turns"], row["kv_offloads"], row["kv_prefetches"],
            row["cache_resizes"], row["tool_errors"]) == (2, 2, 1, 1, 1, 1)


def test_cli_writes_log_diagnosis_and_summary(tmp_path, monkeypatch):
    from src.driver.driver import main
    monkeypatch.setenv("JOB_DIR", str(tmp_path))
    assert main(["bench/traces/toy_c.json", "--copies", "2", "--parallel", "--policy", "tool_aware",
                 "--tag", "t1"]) == 0
    diag = json.loads((tmp_path / "events.jsonl.diag.json").read_text())
    assert diag["phase"] == "done" and [p["phase"] for p in diag["phases"]] == ["load", "parts", "run", "done"]
    assert diag["cpu_status"]["max_threads"] == 9
    rows = (tmp_path / "summary.csv").read_text().splitlines()
    assert len(rows) == 2 and "t1" in rows[1] and rows[0].startswith("commit,")


def test_cli_preflight_with_mocks(tmp_path, monkeypatch):
    from src.driver.driver import main
    monkeypatch.setenv("JOB_DIR", str(tmp_path))
    assert main(["bench/traces/toy_c.json", "--preflight"]) == 0
    diag = json.loads((tmp_path / "events.jsonl.diag.json").read_text())
    pf = diag["preflight"]
    assert pf["passed"] and pf["offload_kv"] == pf["prefetch_kv"] == pf["turn_after_kv_move"] == "ok"


def test_cli_failure_is_in_the_diagnosis(tmp_path, monkeypatch):
    from src.driver.driver import main
    monkeypatch.setenv("JOB_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        main(["bench/traces/toy_c.json", "--policy", "tool_aware", "--set", "min_expert_cores=x"])
    diag = json.loads((tmp_path / "events.jsonl.diag.json").read_text())
    assert "traceback" in diag and diag["phase"] in ("parts", "run")


def test_reactive_thresholds_follow_kv_and_slot_size():
    s = make_scheduler({"scheduler_policy": "reactive"}, EventLog(io.StringIO()), None,
                       FakeGpu(slot_mb=108.0), kv_mb=486, start=False)
    assert (s.low_mb, s.high_mb) == (486, 486 + 2 * 108)       # R2's rule (#57), any budget
    s.close()
    with pytest.raises(ValueError, match="above"):
        make_scheduler({"scheduler_policy": "reactive", "low_free_mb": 500, "high_free_mb": 400},
                       EventLog(io.StringIO()), None, FakeGpu(), kv_mb=486, start=False)


def test_reactive_waits_for_a_level_to_hold():
    gpu = FakeGpu(slots=16, free_mb=300)                       # below one KV
    s = reactive(gpu, low_free_mb=None, high_free_mb=None, reactive_hold_s=3.0)
    s.step(now=0.0)
    s.step(now=2.0)
    gpu.free_mb = 600                                          # the turn's peak is over
    s.step(now=2.5)
    gpu.free_mb = 300
    s.step(now=3.0)
    s.step(now=5.9)
    assert gpu.calls == []                                     # never 3 s in a row
    s.step(now=6.1)
    assert gpu.calls == [("resize", 14)]
    s.close()


def test_reactive_makes_room_before_an_offloaded_kv_comes_back():
    gpu = FakeGpu(slots=6, free_mb=500)
    s = reactive(gpu)
    s.on_turn_start(1)
    s.on_turn_end(1)
    s.step()                                                   # cache at min: offload idle 1
    assert gpu.calls == [("offload", 1)]
    gpu.slots, gpu.free_mb = 20, 100                           # meanwhile the cache grew
    s.on_turn_start(1)                                         # 1's KV needs 486 MiB back
    assert gpu.calls[-1] == ("resize", 16)                     # ceil((486 - 100) / 108) = 4 slots
    s.on_turn_end(1)
    gpu.free_mb = 5000
    s.on_turn_start(1)                                         # not offloaded any more: no shrink
    assert gpu.calls[-1] == ("resize", 16)
    s.close()


def test_tool_without_jobs_gets_a_share_of_the_cores():
    cpu = FakeCpu()
    s, _ = tool_aware(cpu)                                   # 6 physical cores, fraction 0.5
    cores = s.on_tool_start(0, "make", 40.0, cmd="make test")
    assert len(cores) == 6 and cores == [3, 4, 5, 9, 10, 11]  # 3 whole cores, not 1 (run 1b)
    s.on_tool_end(0, 0)
    s.close()
    s, _ = tool_aware(FakeCpu(), tool_core_fraction=0.0)     # at least one core
    assert len(s.on_tool_start(0, "make", 40.0, cmd="make test")) == 2
    s.close()
    s, _ = tool_aware(FakeCpu(), tool_cores={"make": 1})     # the table wins over the share
    assert len(s.on_tool_start(0, "make", 40.0, cmd="make test")) == 2
    s.close()


def test_kept_kv_is_not_counted_as_an_offload():
    from src.scheduler.summarize import summarize
    buf = io.StringIO()
    log = EventLog(buf)
    s = make_scheduler({"scheduler_policy": "tool_aware", "min_offload_s": 1.0}, log, None, FakeGpu(),
                       kv_mb=486)
    s.on_turn_start(0)
    s.on_turn_end(0)
    s.on_tool_start(0, "make", 30.0)                         # alone: the KV stays
    s.on_tool_end(0, 0)
    s.close()
    row = summarize(buf.getvalue().splitlines())
    assert (row["kv_offloads"], row["kv_kept"]) == (0, 1)


# ---- one session: the CPU side leaves the cores alone (#105) --------------------------------------
def _alone_sched(**extra):
    buf = io.StringIO()
    cpu = MockCpuSide(EventLog(buf))                         # 9 threads on CPUs 0-8
    s = make_scheduler(dict({"scheduler_policy": "tool_aware", "min_expert_cores": 2}, **extra),
                       EventLog(buf), cpu, None, core_groups=[[c] for c in range(9)])
    return s, cpu, buf


def _units(buf, unit):
    return [json.loads(l)["value"] for l in buf.getvalue().splitlines() if f'"unit": "{unit}"' in l]


def test_one_session_tool_keeps_every_core():
    from src.scheduler.summarize import summarize
    s, cpu, buf = _alone_sched()
    s.on_turn_start(0)
    s.on_turn_end(0)
    assert s.on_tool_start(0, "make", 60.0, cmd="make -j3") is None     # no taskset: every core
    assert cpu.threads == 9 and cpu.cores == list(range(9))
    s.on_tool_end(0, 0)
    assert _units(buf, "tool_alone") == [0] and _units(buf, "tool_cores") == []
    assert summarize(buf.getvalue().splitlines())["tool_alone"] == 1
    s.close()


def test_tool_splits_once_another_session_is_active():
    s, cpu, buf = _alone_sched()
    for sid in (0, 1):
        s.on_turn_start(sid)
    s.on_turn_end(0)
    cores = s.on_tool_start(0, "make", 60.0, cmd="make -j3")
    assert cores == [6, 7, 8] and cpu.threads < 9
    s.on_tool_end(0, 0)
    s.on_turn_end(1)
    s.on_session_end(1)                                       # alone again
    s.on_turn_start(0)
    s.on_turn_end(0)
    assert s.on_tool_start(0, "make", 60.0, cmd="make -j3") is None
    s.on_tool_end(0, 0)
    assert _units(buf, "tool_cores") == [3] and _units(buf, "tool_alone") == [0]
    assert cpu.threads == 9
    s.close()


def test_split_cores_alone_keeps_the_old_behaviour():
    s, cpu, buf = _alone_sched(split_cores_alone=True)
    s.on_turn_start(0)
    s.on_turn_end(0)
    assert s.on_tool_start(0, "make", 60.0, cmd="make -j3") == [6, 7, 8]
    s.on_tool_end(0, 0)
    assert _units(buf, "tool_alone") == [] and cpu.threads == 9
    s.close()


def test_run_session_count_decides_before_the_others_start():
    s, cpu, buf = _alone_sched()
    s.expect_sessions(4)                                      # --copies 4 --parallel, --stagger
    s.on_turn_start(0)
    s.on_turn_end(0)
    assert s.on_tool_start(0, "make", 60.0, cmd="make -j3") == [6, 7, 8]   # others not started yet
    s.on_tool_end(0, 0)
    s.close()
    s, cpu, buf = _alone_sched()
    s.expect_sessions(1)
    s.on_turn_start(0)
    s.on_turn_end(0)
    assert s.on_tool_start(0, "make", 60.0, cmd="make -j3") is None
    s.close()


@pytest.mark.parametrize("args, alone", [(["--copies", "1"], True),
                                         (["--copies", "2", "--parallel"], False),
                                         (["--copies", "2"], True)])        # one after another
def test_driver_tells_the_scheduler_how_many_sessions_overlap(tmp_path, monkeypatch, args, alone):
    from src.driver.driver import main
    monkeypatch.setenv("JOB_DIR", str(tmp_path))
    assert main(["bench/traces/toy_c.json", "--policy", "tool_aware", *args]) == 0
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    units = [json.loads(l).get("unit") for l in lines if '"decision"' in l]
    assert ("tool_alone" in units) == alone and ("tool_cores" in units) == (not alone)


# ---- overflow_tools: a tool that finds no spare core (R3) -----------------------------------



def test_overflow_tool_is_unpinned_by_default():
    cpu = FakeCpu()
    s, _ = tool_aware(cpu)
    a = s.on_tool_start(0, "make", 5.0, cmd="make -j10")      # takes all 4 spare physical cores
    assert len(a) == 8
    assert s.on_tool_start(1, "make", 5.0, cmd="make -j4") is None     # runs on every CPU, as runs 1-5
    s.close()


def test_overflow_tool_shares_the_tools_cores_not_the_experts():
    cpu = FakeCpu()
    s, log = tool_aware(cpu, overflow_tools="share_tools")
    a = s.on_tool_start(0, "make", 5.0, cmd="make -j10")
    pool = cpu.calls[-1]
    b = s.on_tool_start(1, "make", 5.0, cmd="make -j4")
    assert b == a                                            # pinned to the first tool's cores
    assert cpu.calls[-1] == pool                             # the experts keep theirs, unchanged
    assert not set(b) & set(pool[1])
    assert _units(log.out, "tool_cores_shared") == [4]
    s.on_tool_end(1, 0)                                      # the sharing tool ends first
    assert cpu.calls[-1] == pool
    s.on_tool_end(0, 0)
    assert cpu.calls[-1] == (9, ALL)                         # everything back
    s.close()


def test_cores_pass_to_the_sharing_tool_when_their_owner_ends_first():
    cpu = FakeCpu()
    s, log = tool_aware(cpu, overflow_tools="share_tools")
    a = s.on_tool_start(0, "make", 5.0, cmd="make -j10")
    pool = cpu.calls[-1]
    s.on_tool_start(1, "make", 5.0, cmd="make -j4")
    s.on_tool_end(0, 0)                                      # owner ends, the sharer still runs on a
    assert cpu.calls[-1] == pool                             # so the experts do not get a back yet
    assert _units(log.out, "tool_cores_handed") == [4]
    assert s.on_tool_start(2, "make", 5.0, cmd="make -j4") == a      # a third tool shares them too
    s.on_tool_end(1, 0)                                      # cores pass on to tool 2
    assert cpu.calls[-1] == pool
    s.on_tool_end(2, 0)
    assert cpu.calls[-1] == (9, ALL)
    s.close()


def test_overflow_tool_with_cores_left_is_unchanged():
    cpu = FakeCpu()
    s, _ = tool_aware(cpu, overflow_tools="share_tools")
    a = s.on_tool_start(0, "make", 5.0, cmd="make -j2")
    b = s.on_tool_start(1, "make", 5.0, cmd="make -j2")      # 2 + 2 of 4 spare: both get their own
    assert len(a) == len(b) == 4 and not set(a) & set(b)
    s.close()


def test_overflow_tools_value_is_checked():
    with pytest.raises(ValueError):
        tool_aware(FakeCpu(), overflow_tools="share_all")


# ---- lend idle cores (lend_idle_cores) -------------------------------------

class LendingCpu(FakeCpu):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.lends = []

    def lend_tools(self, cores):
        self.lends.append(("lend", sorted(cores)))
        return 1

    def reclaim_tools(self):
        self.lends.append(("reclaim",))
        return 1


def test_lend_idle_cores_off_by_default():
    cpu = LendingCpu()
    s, _ = tool_aware(cpu)
    s.on_tool_start(0, "make", 5.0, cmd="make -j2")
    s.on_turn_start(1)
    s.on_turn_end(1)
    assert cpu.lends == []
    s.close()


def test_tools_get_every_core_while_nobody_is_in_a_turn():
    cpu = LendingCpu()
    s, _ = tool_aware(cpu, lend_idle_cores=True)
    cpu.lends.clear()                                    # tool_aware() ran one turn of session 99
    s.on_tool_start(0, "make", 5.0, cmd="make -j2")
    s.on_turn_start(1)                                   # session 1 wants the model: take back
    s.on_turn_start(2)                                   # a second one waits: nothing more
    s.on_turn_end(1)                                     # 2 still in its turn: keep
    assert cpu.lends == [("reclaim",)]
    s.on_turn_end(2)                                     # nobody left: lend the whole expert set
    assert cpu.lends[-1] == ("lend", ALL)
    s.close()


def test_cpu_side_without_lending_is_left_alone():
    s, _ = tool_aware(FakeCpu(), lend_idle_cores=True)   # no lend_tools: nothing to call
    s.on_tool_start(0, "make", 5.0, cmd="make -j2")
    s.on_turn_start(1)
    s.on_turn_end(1)
    s.close()
