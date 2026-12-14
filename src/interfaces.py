"""Interfaces between the driver, engine, scheduler, CPU side and GPU side.

Owner: R3 (see docs/workflow.md, section 2). Change this file only through a PR
that mentions every affected owner, and update the mocks in the same PR.

v1 (issue #4), with R1's and R2's answers from PR #32.

Who calls what:
    driver    -> Scheduler  (on_turn_*, on_tool_*)
    driver    -> CpuSide.run_tool  (starts a tool on the cores the scheduler chose)
    engine    -> GpuSide.register_session / release_session  (when a session's KV cache is created / the session ends)
    engine    -> GpuSide.prefetch_kv(sid).wait()  (before every turn: never decode with the KV offloaded)
    scheduler -> CpuSide / GpuSide (commands and status)
    HSS       -> CpuSide.current_threads()  (every MoE layer, must be cheap)
CPU and GPU sides never call the scheduler.

Errors: wrong arguments (n above the pool, too few slots, an unknown session) raise
ValueError at the call. Failures of background work go through Handle.error() and a
"gpu_error" event.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Protocol, TextIO

# --------------------------------------------------------------------------
# Event log (docs/workflow.md, section 2.2)
# --------------------------------------------------------------------------

EVENTS = {
    # driver. tool_end: value = exit code (124 = timeout)
    "turn_start", "turn_end", "tool_start", "tool_end",
    # engine (written by the driver after turn_end). turn_stats: one per unit, where the turn's time
    # went (src/driver/engine.py TurnStats): lock_wait_s, wait_kv_s, prefill_s, prefill_tokens,
    # decode_s, decode_tokens, step_ms_p50, step_ms_p90, step_ms_max
    "turn_stats",
    # scheduler. decision: one per action; value = the number set (threads or slots), unit says which
    "decision",
    # cpu side. expert_threads_set: value = n. tools_lent / tools_reclaimed: value = tools moved,
    # tools_move_ms: how long that move took (lend_idle_cores, src/cpu/cpu_side.py)
    "expert_threads_set", "cpu_status", "tools_lent", "tools_reclaimed", "tools_move_ms",
    # gpu side. *_done: value = MB moved or slots. gpu_error: an async call failed (see Handle.error)
    "cache_resize_start", "cache_resize_done",
    "kv_offload_start", "kv_offload_done",
    "kv_prefetch_start", "kv_prefetch_done", "gpu_status", "gpu_error",
}


class EventLog:
    """One JSON object per line. Safe to call from several threads.

    One file per run: EventLog.open("logs/<date>_<name>.jsonl"). Logs stay on the
    machine (workflow section 13); R4's scripts turn them into CSVs in results/.
    The callee writes the event, not the caller (workflow section 2.1).
    """

    def __init__(self, out: TextIO = sys.stdout):
        self.out = out
        self._lock = threading.Lock()
        # called with each record after it is written, in the emitting thread (e.g. the driver's
        # Nsight capture window, src/driver/profile_window.py)
        self.listeners: List[Callable[[dict], None]] = []

    @classmethod
    def open(cls, path: str) -> "EventLog":
        return cls(open(path, "a", buffering=1))

    def emit(self, src: str, event: str, session: Optional[int] = None,
             value: Optional[float] = None, unit: Optional[str] = None) -> None:
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}: add it to EVENTS first")
        rec = {"t": time.time(), "src": src, "session": session, "event": event}
        if value is not None:
            rec["value"], rec["unit"] = value, unit
        line = json.dumps(rec) + "\n"
        with self._lock:
            self.out.write(line)
            self.out.flush()
        for f in self.listeners:
            f(rec)


# --------------------------------------------------------------------------
# Status records
# --------------------------------------------------------------------------

@dataclass
class CpuStatus:
    """active_threads: compute threads allowed to work now (the runtime cap).
    max_threads: compute threads in the pool built at start (cpu_infer - 1; with
    cpu_infer=10 there are 9, roles/R1-cpu/notes/cpu_backend.md). The scheduler uses it
    as the upper bound, and computes active = max - cores held by running tools, so
    overlapping tools of several sessions restore correctly.
    mem_bw_gbs: None when it cannot be measured (perf counters not allowed)."""
    active_threads: int
    max_threads: int
    expert_cores: List[int] = field(default_factory=list)
    busy_cores: int = 0
    mem_bw_gbs: Optional[float] = None


@dataclass
class GpuStatus:
    """cache_slots: experts kept on the GPU per MoE layer (like --cache_size).
    hit_rate: decode steps only; a hit = an expert the token needs is already in the GPU
    cache when the layer starts. Average over MoE layers since the previous
    get_gpu_status() call. With several readers, use the running totals instead:
    rate over your own window = d(cache_hits) / d(cache_lookups).
    slot_mb: GPU memory of one more slot (one expert in every MoE layer), so the
    scheduler can turn freed KV memory into extra slots. None until R2 has measured it
    (about 105 MiB on DeepSeek-V2-Lite, PR #32)."""
    free_mem_mb: float
    cache_slots: int
    hit_rate: float
    pending_copies: int
    cache_hits: int = 0
    cache_lookups: int = 0
    slot_mb: Optional[float] = None


class Handle(Protocol):
    """A receipt for work that continues in the background.

    Async calls (resize_expert_cache, offload_kv, prefetch_kv) start the work, for
    example a copy on its own CUDA stream, and return a Handle at once, so the decode
    loop never waits. The caller uses the Handle later:

        h = gpu.offload_kv(3)        # returns immediately, copy runs in the background
        ...                          # decoding of other sessions goes on
        if h.done():                 # non-blocking check, never waits
            ...
        h.wait(timeout=2.0)          # block until finished (or 2 s pass)
        if h.error() is not None:    # did it fail?
            ...                      # e.g. keep the cache small

    Rules for implementers (R2):
    - done(): True once the work finished, successfully or not. Must not block.
    - wait(timeout=None): block until done() is True. With a timeout, return after
      `timeout` seconds even if not finished (then done() is still False). Never raises.
    - error(): None while running or after success; the exception after a failure
      (for example torch.cuda.OutOfMemoryError). Also log a "gpu_error" event.
      Wrong arguments are not reported here: they raise ValueError at the call.
    - Safe to call from any thread, any number of times.
    - Idempotent calls: calling offload_kv twice for the same session may return the
      same Handle as the first call, or an already-done one.
    One way to build it on CUDA: record a torch.cuda.Event on the copy stream;
    done() = event.query(), wait() = event.synchronize() (with a polling loop for timeout)."""

    def done(self) -> bool: ...
    def wait(self, timeout: Optional[float] = None) -> None: ...
    def error(self) -> Optional[BaseException]: ...


# --------------------------------------------------------------------------
# Interfaces
# --------------------------------------------------------------------------

class Scheduler(ABC):
    """Called by the driver. Every method returns within ~1 ms: anything slow
    (waiting on a Handle, a timer for prefetch) runs on the scheduler's own thread.

    Policies (config `scheduler_policy`): static (do nothing = HybriMoE),
    reactive (act only when GPU memory runs out, VAMP-like), tool_aware (act on tool events).
    Each decision is logged as a "decision" event."""

    @abstractmethod
    def on_turn_start(self, session_id: int) -> None: ...
    @abstractmethod
    def on_turn_end(self, session_id: int) -> None: ...

    @abstractmethod
    def on_tool_start(self, session_id: int, tool_name: str, est_seconds: float) -> Optional[List[int]]:
        """Return the CPU cores the tool may use, or None for no limit (static policy).
        The driver passes them to CpuSide.run_tool. An implementation may also accept a keyword
        `cmd: str` (the tool's command line, e.g. to read make -jN); the driver passes it only to
        implementations whose signature has it, so three-argument ones keep working."""

    @abstractmethod
    def on_tool_end(self, session_id: int, exit_code: int) -> None: ...


class CpuSide(ABC):
    """Owned by R1."""

    @abstractmethod
    def set_expert_threads(self, n: int, cores: List[int]) -> None:
        """Use n compute threads (1 <= n <= max_threads, else ValueError) on the CPU set
        `cores`. `cores` is a set the threads share, not one core per thread (R1's pinning
        result, PR #28). Only stores the new cap and returns at once; the pool reads it at
        the start of the next MoE layer (about 1 ms later). Nothing to wait for, so no Handle."""

    @abstractmethod
    def current_threads(self) -> int:
        """Compute threads in use. Read by HSS every MoE layer, so it must not query the
        OS. Changes as soon as set_expert_threads is called (at most one layer ahead of
        the pool, which is fine for HSS)."""

    @abstractmethod
    def get_cpu_status(self) -> CpuStatus: ...

    @abstractmethod
    def run_tool(self, cmd: str, cwd: str, cores: Optional[List[int]],
                 timeout_s: float) -> int:
        """Run a tool (shell command) limited to `cores` (None = no limit), wait for it,
        return its exit code (124 on timeout). Called by the driver. The implementation
        lives in src/cpu/tool_cores.py; the driver only uses this method."""


class GpuSide(ABC):
    """Owned by R2. Async calls must not block the decode loop and must be idempotent.

    Per-session KV (PR #32): HybriMoE keeps the KV in a StaticCache object
    (ktransformers/models/custom_cache.py); for DeepSeek-V2-Lite one GPU tensor per layer,
    key_cache[layer] of shape (max_pages, 64, 1, 576), value_cache unused. Today
    prefill_and_generate creates a new one per call, so nothing survives a turn.
    Rules:
    - The engine (R3) creates one StaticCache per session with a fixed maximum length,
      keeps it across turns, prefills only the new tokens, and registers it here.
    - The engine keeps the StaticCache object, not its tensors: offload frees
      key_cache[layer] on the GPU, prefetch puts new tensors in.
    - A session is never decoded while its KV is offloaded: the engine calls
      prefetch_kv(sid).wait() before every turn (idempotent, free if already on the GPU).
    - use_cuda_graph stays off: a captured graph needs the KV tensors at fixed addresses."""

    @property
    @abstractmethod
    def min_slots(self) -> int:
        """Smallest allowed cache size: the model's num_experts_per_tok (6 for
        DeepSeek-V2-Lite, 2 for Mixtral). Fewer slots evict experts still in use."""

    @abstractmethod
    def register_session(self, session_id: int, kv_cache: Any) -> None:
        """Called by the engine when it creates this session's StaticCache."""

    @abstractmethod
    def release_session(self, session_id: int) -> None:
        """Called by the engine when the session ends: free its pinned host buffer."""

    @abstractmethod
    def resize_expert_cache(self, slots: int) -> Handle:
        """Experts kept on the GPU per MoE layer, slots >= min_slots (else ValueError).
        Applied between layers."""

    @abstractmethod
    def offload_kv(self, session_id: int) -> Handle:
        """Move this session's KV to pinned host memory. Unknown session: ValueError."""

    @abstractmethod
    def prefetch_kv(self, session_id: int) -> Handle:
        """Move it back to the GPU. Unknown session: ValueError."""

    @abstractmethod
    def get_gpu_status(self) -> GpuStatus: ...


# --------------------------------------------------------------------------
# Mocks, one per interface: log only (MockCpuSide.run_tool really runs the
# command, without core limits), so each role can develop before the others exist
# --------------------------------------------------------------------------

class _DoneHandle:
    def done(self) -> bool:
        return True

    def wait(self, timeout: Optional[float] = None) -> None:
        return None

    def error(self) -> Optional[BaseException]:
        return None


class MockScheduler(Scheduler):
    """Static policy that only logs: lets the driver run before the real scheduler exists."""

    def __init__(self, log: EventLog):
        self.log = log

    def on_turn_start(self, session_id: int) -> None:
        return None

    def on_turn_end(self, session_id: int) -> None:
        return None

    def on_tool_start(self, session_id: int, tool_name: str, est_seconds: float) -> Optional[List[int]]:
        self.log.emit("sched", "decision", session=session_id)
        return None

    def on_tool_end(self, session_id: int, exit_code: int) -> None:
        return None


class MockCpuSide(CpuSide):
    def __init__(self, log: EventLog, max_threads: int = 9):
        self.log, self.max = log, max_threads
        self.threads, self.cores = max_threads, list(range(max_threads))

    def set_expert_threads(self, n: int, cores: List[int]) -> None:
        if not 1 <= n <= self.max:
            raise ValueError(f"n={n} outside 1..{self.max}")
        self.threads, self.cores = n, list(cores)
        self.log.emit("cpu", "expert_threads_set", value=n, unit="threads")

    def current_threads(self) -> int:
        return self.threads

    def get_cpu_status(self) -> CpuStatus:
        return CpuStatus(active_threads=self.threads, max_threads=self.max,
                         expert_cores=self.cores)

    def run_tool(self, cmd: str, cwd: str, cores: Optional[List[int]],
                 timeout_s: float) -> int:
        import subprocess
        # shell=True on purpose: trace commands are shell strings written by the team
        # ("make -j8 && pytest -q"), not outside input.
        try:
            return subprocess.run(cmd, shell=True, cwd=cwd, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            return 124


class MockGpuSide(GpuSide):
    def __init__(self, log: EventLog, slots: int = 16, min_slots: int = 6):
        self.log, self.slots, self._min = log, slots, min_slots
        self.sessions, self.offloaded = set(), set()

    @property
    def min_slots(self) -> int:
        return self._min

    def register_session(self, session_id: int, kv_cache: Any) -> None:
        self.sessions.add(session_id)

    def release_session(self, session_id: int) -> None:
        self.sessions.discard(session_id)
        self.offloaded.discard(session_id)

    def _check(self, session_id: int) -> None:
        if session_id not in self.sessions:
            raise ValueError(f"session {session_id} was never registered")

    def resize_expert_cache(self, slots: int) -> Handle:
        if slots < self._min:
            raise ValueError(f"slots must be >= {self._min}")
        self.log.emit("gpu", "cache_resize_start", value=slots, unit="slots")
        self.slots = slots
        self.log.emit("gpu", "cache_resize_done", value=slots, unit="slots")
        return _DoneHandle()

    def offload_kv(self, session_id: int) -> Handle:
        self._check(session_id)
        if session_id not in self.offloaded:
            self.log.emit("gpu", "kv_offload_start", session=session_id)
            self.offloaded.add(session_id)
            self.log.emit("gpu", "kv_offload_done", session=session_id)
        return _DoneHandle()

    def prefetch_kv(self, session_id: int) -> Handle:
        self._check(session_id)
        if session_id in self.offloaded:
            self.log.emit("gpu", "kv_prefetch_start", session=session_id)
            self.offloaded.discard(session_id)
            self.log.emit("gpu", "kv_prefetch_done", session=session_id)
        return _DoneHandle()

    def get_gpu_status(self) -> GpuStatus:
        return GpuStatus(free_mem_mb=0.0, cache_slots=self.slots,
                         hit_rate=0.0, pending_copies=0)
