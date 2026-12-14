"""CpuSide on HybriMoE's CPU expert pool (R1, issue #8).

    from ktransformers.operators.experts import KExpertsCPU    # our HybriMoE fork feat/thread-cap
    from src.cpu.cpu_side import HybrimoeCpuSide
    cpu = HybrimoeCpuSide(log, KExpertsCPU.CPU_INFER, cores=parse_cores("0-11,24-35"))
    cpu.set_expert_threads(4, parse_cores("0-11,24-35"))      # tool running: 4 compute threads
    n = cpu.current_threads()                                 # HSS, every MoE layer
    st = cpu.get_cpu_status()                                 # scheduler, per decision

`cpuinfer` is anything with the four calls added in feat/thread-cap (Python `CPUInfer` or the
pybind `cpuinfer_ext.CPUInfer`): set_active_threads(n), active_threads(), max_threads(),
set_cores("0-3,8") -> bool. See roles/R1-cpu/notes/week2_thread_cap.md.

Pass the model's own pool, `KExpertsCPU.CPU_INFER` (set when the model loads). All Python
`CPUInfer` objects share one backend, and a new `CPUInfer(n)` with a larger n than the model's
deletes the model's pool and builds another one, so never build a fresh one next to a loaded model.

- set_expert_threads stores the cap and returns (2 to 4 us); the pool uses it from the next MoE
  layer. It calls set_cores only when the set changes, because threads re-pin on that call.
- current_threads returns the cached cap: no call into C++, no OS call.
- get_cpu_status reads live load (src/cpu/cpu_status.py) over `load_cores` (default: every
  online CPU), so busy_cores counts tools and other users anywhere on the machine, minus our own
  process. mem_bw_gbs is None on devbox.
- run_tool runs the tool on `cores` with taskset (src/cpu/tool_cores.py). The driver emits
  tool_start / tool_end; this class emits expert_threads_set and cpu_status.

Feature flag `tool_aware_cpu` (docs/workflow.md, "Feature flags"; off by default):
- on: set_expert_threads changes the pool (cap and core set), run_tool limits tools to `cores`.
  This is core partitioning ("partitioned").
- off: the calls are still checked (same ValueErrors) and logged, but the pool stays at
  max_threads on the cores it started on, and tools run with no core limit. This is HybriMoE's
  behaviour ("shared"), so the ablation can run any scheduler policy with CPU partitioning off.
  The expert_threads_set event then carries the thread count really in use (max_threads).

    cpu = HybrimoeCpuSide.from_config(log, KExpertsCPU.CPU_INFER, {"tool_aware_cpu": True})

Keep n below the number of CPUs in `cores`: 24 threads on node 1's 24 logical CPUs took 10 ms per
layer instead of about 1 (week2_thread_cap.md, "Do not fill a node"). This is warned about, not
refused, so the scheduler stays in control.
"""
from __future__ import annotations

import os
import threading
import time
import warnings
from typing import Dict, Iterable, List, Optional

from src.cpu.cpu_status import CpuLoadReader
from src.cpu.tool_cores import (check_cores, format_cores, online_cpus, run_tool as _run_tool,
                                set_trees_affinity)
from src.interfaces import CpuSide, CpuStatus, EventLog


class HybrimoeCpuSide(CpuSide):
    def __init__(self, log: EventLog, cpuinfer, cores: Optional[Iterable[int]] = None,
                 load_cores: Optional[Iterable[int]] = None, tool_aware: bool = False,
                 within_affinity: bool = True):
        """cores: the CPU set the pool threads are on now (default: this process's set; the
        pool inherits it at start). Not applied here, only recorded.
        tool_aware: the tool_aware_cpu flag (see the module docstring).
        within_affinity: refuse expert or tool cores outside this process's own CPUs, so a run
        started on one NUMA node (bench/pin.sh) stays on it (src/cpu/tool_cores.py). False only for
        reference runs across nodes, never for paper data."""
        self.log, self.cpu, self.tool_aware = log, cpuinfer, bool(tool_aware)
        self.within_affinity = bool(within_affinity)
        self._max = int(cpuinfer.max_threads())
        self._threads = int(cpuinfer.active_threads())
        if cores is None:
            cores = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else online_cpus()
        self._cores: List[int] = sorted(set(cores))
        self._reader = CpuLoadReader(load_cores)
        # lend_tools / reclaim_tools: running tools (pid = session id) and the cores they were given
        self._tools_lock = threading.Lock()
        self._tools: Dict[int, Optional[List[int]]] = {}
        self._lent: Optional[List[int]] = None

    @classmethod
    def from_config(cls, log: EventLog, cpuinfer, cfg: dict, **kw) -> "HybrimoeCpuSide":
        """Reads `tool_aware_cpu` (default False) from a run config dict."""
        flag = cfg.get("tool_aware_cpu", False)
        if not isinstance(flag, bool):
            raise ValueError(f"tool_aware_cpu must be true or false, got {flag!r}")
        return cls(log, cpuinfer, tool_aware=flag, **kw)

    def set_expert_threads(self, n: int, cores: List[int]) -> None:
        if not 1 <= n <= self._max:
            raise ValueError(f"n={n} outside 1..{self._max}")
        new = check_cores(cores, self.within_affinity)  # online, in the cpuset, on our node
        if not self.tool_aware:  # shared: checked and logged, pool untouched
            self.log.emit("cpu", "expert_threads_set", value=self._threads, unit="threads")
            return
        if n >= len(new):
            warnings.warn(f"{n} threads on {len(new)} CPUs: keep n below the CPUs in the set "
                          "(one busy CPU stalls the whole layer)")
        if new != self._cores:
            if not self.cpu.set_cores(format_cores(new)):
                raise ValueError(f"set_cores rejected {format_cores(new)!r}")
            self._cores = new
        self.cpu.set_active_threads(n)
        self._threads = n
        self.log.emit("cpu", "expert_threads_set", value=n, unit="threads")

    def current_threads(self) -> int:
        return self._threads

    def get_cpu_status(self) -> CpuStatus:
        st = CpuStatus(active_threads=self._threads, max_threads=self._max,
                       expert_cores=list(self._cores), busy_cores=self._reader.busy_cores(),
                       mem_bw_gbs=self._reader.mem_bw_gbs())
        self.log.emit("cpu", "cpu_status", value=st.busy_cores, unit="busy_cores")
        return st

    def run_tool(self, cmd: str, cwd: str, cores: Optional[List[int]],
                 timeout_s: float) -> int:
        if cores is not None and not self.tool_aware:
            check_cores(cores, self.within_affinity)  # flag off: checked like on, then not applied
            cores = None
        if not self.tool_aware:
            return _run_tool(cmd, cwd, cores, timeout_s, within_affinity=self.within_affinity)

        def started(proc) -> None:
            # the move happens under _tools_lock, so a reclaim_tools() of a turn that starts now
            # waits for it and then moves this tool back too (R1 on #200: otherwise the tool could
            # end up on the lent cores for a whole turn)
            with self._tools_lock:
                self._tools[proc.pid] = None if cores is None else list(cores)
                if self._lent is not None and cores is not None:   # nobody decodes: every core
                    set_trees_affinity({proc.pid: self._lent})

        def ended(proc) -> None:
            with self._tools_lock:
                self._tools.pop(proc.pid, None)

        return _run_tool(cmd, cwd, cores, timeout_s, within_affinity=self.within_affinity,
                         on_start=started, on_end=ended)

    # Not in src/interfaces.py (R3, lend_idle_cores): move running tools while they run.
    def lend_tools(self, cores: List[int]) -> int:
        """Nobody decodes: every running tool that was limited may use `cores` (the expert set and
        its own). Returns the tools moved. Idle expert threads sleep after 50 ms (R1, week 1), so
        they do not compete."""
        cores = check_cores(cores, self.within_affinity)
        t0 = time.perf_counter()
        with self._tools_lock:
            self._lent = list(cores)
            targets = {pid: cores for pid, own in self._tools.items() if own is not None}
            set_trees_affinity(targets)
        self.log.emit("cpu", "tools_lent", value=len(targets), unit="tools")
        self.log.emit("cpu", "tools_move_ms", value=round((time.perf_counter() - t0) * 1000, 2), unit="ms")
        return len(targets)

    def reclaim_tools(self) -> int:
        """A turn starts: every lent tool goes back to the cores it was given at its start."""
        t0 = time.perf_counter()
        with self._tools_lock:
            was = self._lent
            self._lent = None
            if was is None:
                return 0
            targets = {pid: own for pid, own in self._tools.items() if own is not None}
            set_trees_affinity(targets)                    # one /proc scan per pass for all tools
        # on the turn's critical path (before the engine takes the model): logged to check it
        self.log.emit("cpu", "tools_reclaimed", value=len(targets), unit="tools")
        self.log.emit("cpu", "tools_move_ms", value=round((time.perf_counter() - t0) * 1000, 2), unit="ms")
        return len(targets)
