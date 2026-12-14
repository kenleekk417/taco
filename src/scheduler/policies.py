"""Scheduler policies (R3, issue #6): when to use the CPU-side and GPU-side mechanisms.

    sched = make_scheduler(cfg, log, cpu, gpu, kv_mb=engine_kv_mb)   # after engine and GpuSide exist
    ...driver runs...
    sched.close()

Config `scheduler_policy` (docs/workflow.md, "Feature flags"):
- static      change nothing (= HybriMoE). Tools run without a core limit.
- reactive    VAMP-like: ignores tool events; a monitor thread reads GPU free memory and shrinks
              the expert cache, or offloads the KV of an idle session, when it stays low, and grows
              the cache when there is room. The thresholds follow what gets allocated, not the
              budget (R2, #57): low = one session's KV, high = low + reactive_step_slots slots, so
              they work at every gpu_mem_budget_mb. A level must hold for reactive_hold_s before
              the monitor acts, so the short peak of a turn does not shrink the cache. Before an
              offloaded session's turn, the cache shrinks enough for its KV to come back within
              the budget.
- tool_aware  acts on tool events (below).
The flags tool_aware_cpu / tool_aware_gpu live in CpuSide / GpuSide: with a flag off the calls are
checked and logged but change nothing, so every policy can run with either mechanism off (ablation).

tool_aware, CPU side (CpuSide, R1):
- Tool start: the tool gets k whole physical cores of the expert core set (k from `-jN`,
  `--jobs N`, `pytest -n N` in the command, else `tool_cores` in the config, else
  tool_core_fraction of the set's physical cores), taken from
  the top of the set, never so many that the experts keep fewer than `min_expert_cores`. The
  experts keep the other CPUs with n = min(max_threads, CPUs they keep - 1) threads: the count
  drops only when the cores really run out, and always stays below the number of CPUs they keep
  (R1 #37: a full set stalls every layer). #57 question 1: subtracting the tool's cores from
  max_threads was devbox's cgroup quota; R5's server has no quota, so it only cost threads. Tools shorter than `min_tool_s` are left alone.
- With no other active session, the tool keeps every core and the experts their threads, as under
  static: nobody decodes while the only session waits for its own tool, so a split only slows the
  tool (run 2, 1 session: tool_aware +3% session time, tool +6.4%; #105). Same rule as the GPU side
  below; one decision event per such tool, unit `tool_alone`. `split_cores_alone: true` splits
  anyway (runs 1-4's behaviour). "Alone" is the run's number of concurrent sessions when the
  driver gives it (`expect_sessions`: --copies/traces with --parallel, else 1), so in a 4-session
  run with --stagger the first tool still splits although the others have not started yet (the
  driver pins a tool when it starts and cannot move it later). Without that number (unit tests,
  other callers): no other session between its first turn and on_session_end.
- Tool end: the cores go back; n and the core set are computed again from the tools still running,
  so overlapping tools of several sessions restore correctly.
- No core left (`overflow_tools`, R3): when the tools already running hold every spare core, a new
  tool gets none. `share_experts` (default, runs 1-5): it is not pinned, so it runs on every CPU,
  the experts' included. `share_tools`: it is pinned to the cores the running tools hold and shares
  them, so the experts keep theirs alone. If one of those tools ends first, its cores pass to the
  sharing tool instead of going back to the experts (the driver cannot move a running tool), and go
  back when the sharing tool ends. Decision units `tool_cores_shared` (physical cores it shares) and
  `tool_cores_handed` (cores passed on at a tool end).

- Lend idle cores (`lend_idle_cores`, R3, after X9): while no session is in a turn, nobody
  prefills or decodes, so the expert cores only hold sleeping threads. At the last turn end the
  running tools are moved onto every CPU of the expert set (CpuSide.lend_tools moves each tool's
  whole process tree, src/cpu/tool_cores.set_tree_affinity); at the next turn start, before the
  engine runs, they go back to the cores they were given (reclaim_tools). Decision units
  `tools_lent` and `tools_reclaimed` (value: tools moved). A static cpuset keeps its tool cores
  fixed, so it cannot do this; it is what event-driven scheduling adds.

tool_aware, GPU side (GpuSide, R2):
- Tool start (est_seconds >= min_offload_s, and at least one other session is active): offload_kv
  at once, then, on the scheduler's worker thread, grow the expert cache by
  floor(cache_growth * kv_mb / slot_mb) slots. With one session there is nobody to give the
  memory to, so the KV stays (R3's decision, #57). A session is active from its first
  on_turn_start until on_session_end (the driver calls it after the last turn).
- est_seconds - prefetch_lead_s after the start (a timer), or at tool end if that comes first:
  shrink by the same slots, then prefetch_kv(session). The engine still calls prefetch_kv(sid).wait()
  before every turn, so a late timer costs time, never correctness.

tool_aware without estimates (`use_estimates: false`, R1, run 4): a real agent does not know how long
a tool will run, so nothing reads est_seconds. The CPU side acts on every tool (min_tool_s is not
used; a 1-core tool keeps the expert threads when cores are left, #61). The GPU side waits: a timer
offloads the KV once the tool has run min_offload_s, if it is still running, and the KV comes back
when the tool ends (no early timer). Bringing it back costs the session a wait before its next turn:
the copy of the pages that hold tokens (at most 486 MiB, about 40 ms at 12 GB/s), on top of a floor
for allocating and zero-filling the whole reservation (R2, #78). bench/sched_overhead.py measures it
from the event logs (restore_ms).

tool_aware, HybriMoE's split (`cpu_experts_during_tool`, #85): `hss` (default) leaves HSS as it
is. `none`: while any session runs a tool of at least min_tool_s (every tool when its estimate
is unknown), every decode expert runs on the GPU (no CPU experts; src/scheduler/hss_switch.py);
when the last such tool ends, HSS decides again. Meant for tools that slow the CPU experts by
memory bandwidth, which separate cores do not fix (run 1, 16_svp). One decision event per switch:
unit `hss_cpu_experts`, value 0 (off) or 1 (back on). The switch is changed under the scheduler
lock, so two sessions' tool start and end cannot leave it in the wrong state. In every mode the
switch also counts the CPU and GPU experts inside tool windows (its `in_tool`). Without a switch
(mock engine) only the events are written.

Rules this file keeps (agreed in #41/#43):
- offload_kv is only called while the session is not decoding: under the scheduler lock, in
  on_tool_start (after on_turn_end) or by the reactive monitor after checking the session's state.
  on_turn_start marks the session as decoding under the same lock, before the engine runs it.
- Every method returns within ~1 ms; waits on Handles run on the worker thread.
- One "decision" event per action: value = the number set, unit says what.
"""
from __future__ import annotations

import queue
import re
import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from src.interfaces import CpuSide, EventLog, GpuSide, Scheduler

POLICIES = ("static", "reactive", "tool_aware")


@dataclass
class SchedulerConfig:
    scheduler_policy: str = "static"
    # tool_aware, CPU side
    min_tool_s: float = 0.5           # shorter tools: no core split
    split_cores_alone: bool = False   # true: split the cores also with no other active session
    min_expert_cores: int = 2         # physical cores the experts always keep
    # cores for a tool whose command says nothing (no -jN): this share of the expert set's
    # physical cores. Run 1b (#79): 1 core made `make test` take 115-122 s instead of 56-69 s.
    tool_core_fraction: float = 0.5
    min_expert_threads: int = 2
    tool_cores: Dict[str, int] = field(default_factory=dict)   # tool name -> cores, if not in cmd
    # a tool that finds no spare core: "share_experts" (unpinned, as runs 1-5) or "share_tools"
    # (pinned to the cores the running tools hold; module docstring)
    overflow_tools: str = "share_experts"
    # while no session is in a turn (nobody prefills or decodes), running tools may use every core
    # of the expert set; taken back at the next turn start (R3, module docstring)
    lend_idle_cores: bool = False
    # tool_aware, GPU side
    min_offload_s: float = 1.0        # shorter tools: KV stays on the GPU
    cache_growth: float = 1.0         # share of the freed KV memory turned into expert slots
    prefetch_lead_s: float = 0.5      # bring the KV back this long before the estimated end
    use_estimates: bool = True        # false: never read est_seconds (see the module docstring)
    slot_mb: float = 108.0            # used when GpuStatus.slot_mb is None
    # reactive
    poll_s: float = 0.1
    low_free_mb: Optional[float] = None    # below: shrink the cache, or offload an idle session;
                                           # default: one session's KV (kv_mb)
    high_free_mb: Optional[float] = None   # above: grow the cache; default: low + step x slot_mb
    reactive_hold_s: float = 3.0           # a level must last this long before the monitor acts
    reactive_step_slots: int = 2
    max_extra_slots: int = 64
    # HybriMoE's CPU/GPU split follows the expert thread count (src/scheduler/hss_cost.py);
    # used by tool_aware when tool_aware_cpu is on. Off for the ablation.
    thread_aware_hss: bool = True
    # tool_aware: "none" = no CPU experts while any tool runs (src/scheduler/hss_switch.py)
    cpu_experts_during_tool: str = "hss"

    @classmethod
    def from_dict(cls, cfg: dict) -> "SchedulerConfig":
        known = {f.name: f for f in fields(cls)}
        kw = {k: v for k, v in cfg.items() if k in known}
        for k, v in kw.items():                    # a typo in a queue config fails here, clearly
            default = getattr(cls, k, None) if not callable(getattr(cls, k, None)) else None
            if k in ("low_free_mb", "high_free_mb"):
                if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
                    raise ValueError(f"{k} must be a number >= 0, got {v!r}")
            elif isinstance(default, bool):
                if not isinstance(v, bool):
                    raise ValueError(f"{k} must be true or false, got {v!r}")
            elif isinstance(default, (int, float)):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                    raise ValueError(f"{k} must be a number >= 0, got {v!r}")
        out = cls(**kw)
        if out.overflow_tools not in ("share_experts", "share_tools"):
            raise ValueError("overflow_tools must be share_experts or share_tools, "
                             f"got {out.overflow_tools!r}")
        if out.cpu_experts_during_tool not in ("hss", "none"):
            raise ValueError("cpu_experts_during_tool must be hss or none, "
                             f"got {out.cpu_experts_during_tool!r}")
        if out.scheduler_policy not in POLICIES:
            raise ValueError(f"scheduler_policy must be one of {POLICIES}, got {out.scheduler_policy!r}")
        return out


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

_JOBS = [re.compile(r"(?:^|\s)-j\s*(\d+)"),              # make -j8, make -j 8
         re.compile(r"(?:^|\s)--jobs[=\s](\d+)"),           # make --jobs=8
         re.compile(r"\bpytest\b[^&;|]*?\s-n\s*(\d+)")]     # pytest -n 8 (xdist), not head -n 5


def tool_cores_wanted(cmd: str, tool_name: str, table: Dict[str, int], default: int = 1) -> int:
    """Cores a tool asks for: the largest -jN / --jobs N / -n N in the command (a command line can
    hold several steps), else the config table by tool name, else `default`."""
    found = [int(m.group(1)) for rx in _JOBS for m in rx.finditer(cmd or "")]
    if found:
        return max(1, max(found))
    return max(1, int(table.get(tool_name, default)))


def physical_groups(cpus: Sequence[int], sysfs: str = "/sys/devices/system/cpu") -> List[List[int]]:
    """CPUs grouped by physical core (hyperthread siblings together), in order of the first CPU.
    Without the Linux topology files every CPU is its own group."""
    groups: Dict[int, List[int]] = {}
    for c in sorted(set(cpus)):
        sib = Path(sysfs) / f"cpu{c}" / "topology" / "core_cpus_list"
        if not sib.exists():
            sib = Path(sysfs) / f"cpu{c}" / "topology" / "thread_siblings_list"
        key = c
        try:
            text = sib.read_text().strip()
            first = text.replace("-", ",").split(",")[0]
            key = int(first)
        except (OSError, ValueError):
            pass
        groups.setdefault(key, []).append(c)
    return [groups[k] for k in sorted(groups, key=lambda k: groups[k][0])]


class _Worker:
    """One background thread running jobs in order (GPU calls that wait on Handles)."""

    def __init__(self, log: EventLog):
        self.log = log
        self.q: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue()
        self.t = threading.Thread(target=self._run, name="scheduler-worker", daemon=True)
        self.t.start()

    def _run(self):
        while True:
            job = self.q.get()
            if job is None:
                return
            try:
                job()
            except Exception as e:            # keep the worker alive; the error is in the log
                self.log.emit("sched", "gpu_error", value=None)
                print(f"[scheduler] job failed: {e!r}", file=__import__("sys").stderr)

    def put(self, job: Callable[[], None]) -> None:
        self.q.put(job)

    def drain(self, timeout: float = 10.0) -> None:
        """Wait until every job queued so far has run (tests, close)."""
        done = threading.Event()
        self.q.put(done.set)
        done.wait(timeout)

    def stop(self) -> None:
        self.q.put(None)
        self.t.join(5)


def _wait(h, what: str) -> bool:
    h.wait()
    err = h.error()
    if err is not None:
        print(f"[scheduler] {what} failed: {err!r}", file=__import__("sys").stderr)
        return False
    return True


# --------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------

class _Base(Scheduler):
    def __init__(self, cfg: SchedulerConfig, log: EventLog, cpu: Optional[CpuSide] = None,
                 gpu: Optional[GpuSide] = None, kv_mb: float = 0.0):
        self.cfg, self.log, self.cpu, self.gpu, self.kv_mb = cfg, log, cpu, gpu, float(kv_mb)
        self._lock = threading.Lock()
        self._decoding: set = set()
        self._active: set = set()                 # sessions between first turn and session end
        self._last_turn_end: Dict[int, float] = {}
        self._run_sessions: Optional[int] = None  # concurrent sessions in the run, from the driver

    def expect_sessions(self, n: int) -> None:
        """Not in src/interfaces.py: the driver tells how many sessions run at the same time."""
        self._run_sessions = int(n)

    def _decision(self, session: Optional[int], value=None, unit: Optional[str] = None) -> None:
        self.log.emit("sched", "decision", session=session, value=value, unit=unit)

    def on_turn_start(self, session_id: int) -> None:
        with self._lock:
            self._decoding.add(session_id)
            self._active.add(session_id)

    def on_session_end(self, session_id: int) -> None:
        """Not in src/interfaces.py: the driver calls it when the scheduler has it."""
        with self._lock:
            self._active.discard(session_id)
            self._decoding.discard(session_id)
            self._last_turn_end.pop(session_id, None)

    def on_turn_end(self, session_id: int) -> None:
        with self._lock:
            self._decoding.discard(session_id)
            self._last_turn_end[session_id] = time.monotonic()

    def close(self) -> None:
        pass


class StaticPolicy(_Base):
    """HybriMoE as it is: no mechanism is used; tools run with no core limit."""

    def on_tool_start(self, session_id, tool_name, est_seconds, cmd: str = ""):
        self._decision(session_id, 0, "static")
        return None

    def on_tool_end(self, session_id, exit_code):
        return None


class ToolAwarePolicy(_Base):
    def __init__(self, cfg, log, cpu=None, gpu=None, kv_mb=0.0,
                 core_groups: Optional[List[List[int]]] = None, cpu_switch=None):
        super().__init__(cfg, log, cpu, gpu, kv_mb)
        self._worker = _Worker(log)
        # HybriMoE's split: sessions whose tool holds "no CPU experts" (cpu_experts_during_tool)
        self._switch = cpu_switch
        self._no_cpu: set = set()                 # tools that turned the CPU experts off
        self._in_tool: set = set()                # every running tool (for the switch's counts)
        # CPU side
        self._tool_groups: Dict[int, List[List[int]]] = {}       # session -> physical cores held
        self._sharing: Dict[int, set] = {}                        # session -> CPUs it shares (overflow)
        if cpu is not None:
            st = cpu.get_cpu_status()
            self._max_threads = st.max_threads
            self._all_cpus = sorted(st.expert_cores)
            self._groups = core_groups if core_groups is not None else physical_groups(self._all_cpus)
        # GPU side
        self._extra: Dict[int, int] = {}                          # session -> slots added
        self._offloaded: set = set()
        self._timers: Dict[int, threading.Timer] = {}
        self._slots = gpu.get_gpu_status().cache_slots if gpu is not None else 0

    # ---- CPU ----------------------------------------------------------------
    def _free_groups(self) -> List[List[int]]:
        held = {c for gs in self._tool_groups.values() for g in gs for c in g}
        return [g for g in self._groups if not (set(g) & held)]

    def _apply_cpu(self, session_id: int) -> None:
        held = sum(len(gs) for gs in self._tool_groups.values())
        expert_cpus = [c for g in self._free_groups() for c in g]
        if held == 0:
            n = self._max_threads              # no tool: HybriMoE's own pool, as it started
        else:
            n = min(self._max_threads, len(expert_cpus) - 1)    # below the CPUs kept (#57 q1)
            n = max(1, min(max(n, self.cfg.min_expert_threads), len(expert_cpus) - 1,
                           self._max_threads))     # never above the pool (cpu_infer 2: one thread)
        self.cpu.set_expert_threads(n, expert_cpus)
        self._decision(session_id, n, "expert_threads")

    def _cpu_tool_start(self, session_id, tool_name, est_seconds, cmd) -> Optional[List[int]]:
        """est_seconds None: no estimate (use_estimates false), every tool counts."""
        if self.cpu is None or (est_seconds is not None and est_seconds < self.cfg.min_tool_s):
            return None
        alone = (self._run_sessions <= 1 if self._run_sessions is not None
                 else not (self._active - {session_id}))
        if alone and not self.cfg.split_cores_alone:
            self._decision(session_id, 0, "tool_alone")      # nobody decodes meanwhile: no split
            return None
        free = self._free_groups()
        spare = len(free) - self.cfg.min_expert_cores
        default = max(1, round(self.cfg.tool_core_fraction * len(self._groups)))
        k = min(tool_cores_wanted(cmd, tool_name, self.cfg.tool_cores, default), spare)
        if k < 1:
            held = [g for gs in self._tool_groups.values() for g in gs]
            if self.cfg.overflow_tools == "share_tools" and held:
                cores = sorted(c for g in held for c in g)   # share the tools' cores, not the experts'
                self._sharing[session_id] = set(cores)
                self._decision(session_id, len(held), "tool_cores_shared")
                return cores
            self._decision(session_id, 0, "tool_cores")      # no core to give: the tool shares
            return None
        mine = free[-k:]                                     # from the top of the set
        self._tool_groups[session_id] = mine
        self._apply_cpu(session_id)
        cores = sorted(c for g in mine for c in g)
        self._decision(session_id, len(mine), "tool_cores")
        return cores

    def _cpu_tool_end(self, session_id) -> None:
        self._sharing.pop(session_id, None)
        groups = self._tool_groups.pop(session_id, None)
        if groups is None:
            return
        # a tool pinned to these cores (overflow_tools share_tools) keeps them from the experts
        mine = {c for g in groups for c in g}
        heir = next((s for s, cpus in self._sharing.items() if cpus & mine), None)
        if heir is not None:
            self._tool_groups.setdefault(heir, []).extend(groups)
            self._decision(heir, len(groups), "tool_cores_handed")
            return
        self._apply_cpu(session_id)

    # ---- GPU ----------------------------------------------------------------
    def _slot_mb(self) -> float:
        mb = self.gpu.get_gpu_status().slot_mb
        return float(mb) if mb else self.cfg.slot_mb

    def _gpu_tool_start(self, session_id, est_seconds) -> None:
        """est_seconds None: called by the lazy timer once the tool has run min_offload_s; no early
        bring-back, the KV comes back at tool end."""
        if self.gpu is None or session_id in self._offloaded:
            return
        if est_seconds is not None and est_seconds < self.cfg.min_offload_s:
            return
        if not (self._active - {session_id}):     # one session: nobody uses the freed memory
            self._decision(session_id, 0, "kv_kept_mb")   # not counted as an offload
            return
        h = self.gpu.offload_kv(session_id)       # here, under the lock: the session is not decoding
        self._offloaded.add(session_id)
        self._decision(session_id, round(self.kv_mb), "kv_offload_mb")

        def grow():
            if not _wait(h, f"offload_kv({session_id})"):
                return
            extra = int(self.cfg.cache_growth * self.kv_mb // self._slot_mb())
            if extra <= 0:
                return
            with self._lock:
                if session_id not in self._offloaded:       # the tool already ended
                    return
                self._slots += extra
                self._extra[session_id] = extra
                target = self._slots
            if _wait(self.gpu.resize_expert_cache(target), f"resize_expert_cache({target})"):
                self._decision(session_id, target, "cache_slots")
            else:                                  # e.g. over the GPU budget: undo the count (R1, #58)
                with self._lock:
                    if self._extra.pop(session_id, None) is not None:
                        self._slots -= extra

        self._worker.put(grow)
        if est_seconds is None:
            return
        delay = est_seconds - self.cfg.prefetch_lead_s
        if delay > 0:
            t = threading.Timer(delay, self._bring_back, args=(session_id,))
            t.daemon = True
            self._timers[session_id] = t
            t.start()

    def _bring_back(self, session_id) -> None:
        """Shrink by the session's slots, then prefetch its KV (worker thread, in order)."""
        def back():
            with self._lock:
                if session_id not in self._offloaded:
                    return
                self._offloaded.discard(session_id)
                extra = self._extra.pop(session_id, 0)
                self._slots -= extra
                target = self._slots
            if extra:
                if _wait(self.gpu.resize_expert_cache(target), f"resize_expert_cache({target})"):
                    self._decision(session_id, target, "cache_slots")
            self.gpu.prefetch_kv(session_id)        # the engine waits on it before the next turn
            self._decision(session_id, round(self.kv_mb), "kv_prefetch_mb")
        self._worker.put(back)

    # ---- HybriMoE's split ---------------------------------------------------
    def _split_tool_start(self, session_id, est_seconds) -> None:
        # Everything under the lock: the switch is a plain bool, so setting it here costs nothing,
        # and no other session's start or end can come between the count and the switch (R1, #97).
        # The decision event is written under the lock too, so the log follows the switch's order
        # (R2, #97), like the other decisions in this file.
        with self._lock:
            if session_id in self._decoding:       # on_tool_start raises for this below
                return
            self._in_tool.add(session_id)
            if self._switch is not None:
                self._switch.set_in_tool(True)
            if self.cfg.cpu_experts_during_tool != "none":
                return
            known = est_seconds is not None and getattr(self.cfg, "use_estimates", True)
            if known and est_seconds < self.cfg.min_tool_s:
                return                             # a short tool leaves HSS alone, like the CPU side
            first = not self._no_cpu
            self._no_cpu.add(session_id)
            if first:
                if self._switch is not None:
                    self._switch.set_off(True)
                self._decision(session_id, 0, "hss_cpu_experts")

    def _split_tool_end(self, session_id) -> None:
        with self._lock:
            self._in_tool.discard(session_id)
            if self._switch is not None and not self._in_tool:
                self._switch.set_in_tool(False)
            if session_id not in self._no_cpu:
                return
            self._no_cpu.discard(session_id)
            if not self._no_cpu:
                if self._switch is not None:
                    self._switch.set_off(False)
                self._decision(session_id, 1, "hss_cpu_experts")

    # ---- lend idle cores ----------------------------------------------------
    def _lender(self):
        if not self.cfg.lend_idle_cores or self.cpu is None:
            return None
        if not hasattr(self.cpu, "lend_tools"):
            return None
        return self.cpu

    def on_turn_start(self, session_id: int) -> None:
        cpu = self._lender()
        with self._lock:
            first = not self._decoding
            self._decoding.add(session_id)
            self._active.add(session_id)
            if cpu is not None and first:
                n = cpu.reclaim_tools()             # before the engine takes the model
                if n:
                    self._decision(session_id, n, "tools_reclaimed")

    def on_turn_end(self, session_id: int) -> None:
        cpu = self._lender()
        with self._lock:
            self._decoding.discard(session_id)
            self._last_turn_end[session_id] = time.monotonic()
            if cpu is not None and not self._decoding:
                n = cpu.lend_tools(self._all_cpus)
                if n:
                    self._decision(session_id, n, "tools_lent")

    # ---- Scheduler ----------------------------------------------------------
    def on_tool_start(self, session_id, tool_name, est_seconds, cmd: str = ""):
        self._split_tool_start(session_id, est_seconds)
        with self._lock:
            if session_id in self._decoding:
                raise RuntimeError(f"on_tool_start({session_id}) during its turn")
            if not self.cfg.use_estimates:
                cores = self._cpu_tool_start(session_id, tool_name, None, cmd)
                self._offload_later(session_id)
                return cores
            cores = self._cpu_tool_start(session_id, tool_name, est_seconds, cmd)
            self._gpu_tool_start(session_id, est_seconds)
            return cores

    def _offload_later(self, session_id) -> None:
        """use_estimates false: offload once the tool has run min_offload_s (under the lock)."""
        if self.gpu is None:
            return
        t = threading.Timer(self.cfg.min_offload_s, lambda: self._offload_if_running(session_id, t))
        t.daemon = True
        self._timers[session_id] = t
        t.start()

    def _offload_if_running(self, session_id, t) -> None:
        with self._lock:
            if self._timers.get(session_id) is not t:     # the tool ended first (on_tool_end popped it)
                return
            del self._timers[session_id]
            self._gpu_tool_start(session_id, None)

    def on_tool_end(self, session_id, exit_code):
        self._split_tool_end(session_id)
        with self._lock:
            self._cpu_tool_end(session_id)
            t = self._timers.pop(session_id, None)
            if t is not None:
                t.cancel()
            offloaded = session_id in self._offloaded
        if offloaded:
            self._bring_back(session_id)

    def drain(self) -> None:
        self._worker.drain()

    def close(self) -> None:
        with self._lock:                            # a run that ends inside a tool
            if self._switch is not None and (self._no_cpu or self._in_tool):
                self._switch.set_off(False)
                self._switch.set_in_tool(False)
            self._no_cpu.clear()
            self._in_tool.clear()
        for t in list(self._timers.values()):
            t.cancel()
        self._worker.drain()
        self._worker.stop()


class ReactivePolicy(_Base):
    """VAMP-like: reacts to GPU free memory only, never to tool events."""

    def __init__(self, cfg, log, cpu=None, gpu=None, kv_mb=0.0, start: bool = True):
        super().__init__(cfg, log, cpu, gpu, kv_mb)
        if gpu is None:
            raise ValueError("reactive needs a GpuSide")
        st = gpu.get_gpu_status()
        self._base = st.cache_slots
        self._slot_mb = float(st.slot_mb) if st.slot_mb else cfg.slot_mb
        self.low_mb = cfg.low_free_mb if cfg.low_free_mb is not None else (self.kv_mb or 486.0)
        self.high_mb = (cfg.high_free_mb if cfg.high_free_mb is not None
                        else self.low_mb + cfg.reactive_step_slots * self._slot_mb)
        if self.high_mb <= self.low_mb:
            raise ValueError(f"high_free_mb ({self.high_mb}) must be above low_free_mb ({self.low_mb})")
        self._since: Dict[str, Optional[float]] = {"low": None, "high": None}
        self._offloaded: set = set()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, name="scheduler-reactive", daemon=True)
        if start:
            self._t.start()

    def on_turn_start(self, session_id):
        with self._lock:
            self._decoding.add(session_id)
            self._active.add(session_id)
            if session_id in self._offloaded:
                # the engine prefetches this KV right after; make room first. GpuSide runs jobs in
                # call order, so this shrink is done before the engine's prefetch_kv.
                self._offloaded.discard(session_id)
                st = self.gpu.get_gpu_status()
                short = self.kv_mb - st.free_mem_mb
                if short > 0:
                    k = int(-(-short // self._slot_mb))                 # ceil
                    target = max(self.gpu.min_slots, st.cache_slots - k)
                    if target < st.cache_slots:
                        self.gpu.resize_expert_cache(target)          # no wait: returns at once
                        self._decision(session_id, target, "cache_slots")

    def on_tool_start(self, session_id, tool_name, est_seconds, cmd: str = ""):
        return None

    def on_tool_end(self, session_id, exit_code):
        return None

    def _held(self, which: str, cond: bool, now: float) -> bool:
        """True once `cond` has held for reactive_hold_s (and then starts the clock again)."""
        if not cond:
            self._since[which] = None
            return False
        if self._since[which] is None:
            self._since[which] = now
        if now - self._since[which] >= self.cfg.reactive_hold_s:
            self._since[which] = None
            return True
        return False

    def step(self, now: Optional[float] = None) -> None:
        """One look at GPU memory and at most one action (the monitor calls it every poll_s)."""
        now = time.monotonic() if now is None else now
        st = self.gpu.get_gpu_status()
        c = self.cfg
        low = self._held("low", st.free_mem_mb < self.low_mb, now)
        high = self._held("high", st.free_mem_mb > self.high_mb
                          and st.cache_slots < self._base + c.max_extra_slots, now)
        if low:
            target = st.cache_slots - c.reactive_step_slots
            if target >= self.gpu.min_slots:
                self.gpu.resize_expert_cache(target).wait()
                self._decision(None, target, "cache_slots")
                return
            with self._lock:                          # cache at its minimum: offload an idle session
                idle = [s for s in self._last_turn_end
                        if s not in self._decoding and s not in self._offloaded]
                if not idle:
                    return
                victim = min(idle, key=lambda s: self._last_turn_end[s])   # longest idle
                self.gpu.offload_kv(victim)            # under the lock: victim is not decoding
                self._offloaded.add(victim)
            self._decision(victim, round(self.kv_mb), "kv_offload_mb")
        elif high:
            target = st.cache_slots + c.reactive_step_slots
            self.gpu.resize_expert_cache(target).wait()
            self._decision(None, target, "cache_slots")

    def _loop(self):
        while not self._stop.wait(self.cfg.poll_s):
            try:
                self.step()
            except Exception as e:
                print(f"[scheduler] reactive step failed: {e!r}", file=__import__("sys").stderr)

    def close(self):
        self._stop.set()
        if self._t.is_alive():
            self._t.join(5)


def make_scheduler(cfg: dict, log: EventLog, cpu: Optional[CpuSide] = None,
                   gpu: Optional[GpuSide] = None, kv_mb: float = 0.0, **kw) -> _Base:
    """Build the policy named by cfg['scheduler_policy'] (default static)."""
    c = SchedulerConfig.from_dict(cfg or {})
    if c.scheduler_policy == "static":
        return StaticPolicy(c, log, cpu, gpu, kv_mb)
    if c.scheduler_policy == "reactive":
        return ReactivePolicy(c, log, cpu, gpu, kv_mb, **kw)
    return ToolAwarePolicy(c, log, cpu, gpu, kv_mb, **kw)
