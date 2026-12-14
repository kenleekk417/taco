"""HybriMoE engine for the driver (R3, issue #5): one model, many sessions, KV kept across turns.

    # golden test through the engine (same stdin/stdout as scripts/generate_tokens.py)
    GENERATE_CMD="python -m src.driver.engine golden" pytest tests/test_golden.py
    # check that keeping the KV across turns predicts like prefilling everything again
    python -m src.driver.engine check-reuse --all_experts_on_gpu < tests/golden/prompts.jsonl
    # whole-step CUDA graph against eager decoding, teacher-forced logits (src/gpu/tf_logits.py)
    python -m src.driver.engine tf-logits --experts cpu --full_graph --max_seq_len 2048 < tests/golden/prompts.jsonl

Model flags are the ones of scripts/generate_tokens.py (--gguf_path, --cache_size, --cpu_infer, ...),
plus --max_seq_len and --no_kv_reuse.

Two parts:
- `Engine` keeps the sessions: token ids, one StaticCache each, the GpuSide calls (src/interfaces.py),
  and one lock, so only one session runs on the model at a time. HybriMoE runs batch size 1, so
  sessions take turns; while one waits for a tool another can generate. No torch here, so it is
  tested with a fake backend (tests/test_engine.py).
- `HybriMoEBackend` runs the model. Loading is scripts/generate_tokens.load_model (R4, used for the
  golden outputs). Generation follows HybriMoE's prefill_and_generate (util/utils.py at
  our HybriMoE fork main), greedy, with two changes: the StaticCache comes from the caller and
  outlives the call, and prefill starts at the position where the cached tokens end.

How a later turn is prefilled (KV reuse):
- The session keeps the token ids the model has seen or produced. The last generated token has no
  KV yet (HybriMoE stops before feeding it back), so it goes first in the next prefill.
- The new tokens are the chat template of the whole conversation minus the template of the
  conversation up to the last reply: B[len(A):]. A and B must agree on the shared part, else
  ValueError. The reply itself is kept as the model's token ids, not tokenized again from text.
- If the reply did not end with the end-of-turn token (max_new_tokens reached), it is added.
- --no_kv_reuse prefills the same token ids from position 0 instead: the "no reuse" baseline.
  Original HybriMoE (re-tokenize the text every turn) can differ from both in the reply tokens of
  earlier turns.

check-reuse (teacher-forced). Comparing generated tokens cannot work with hybrid experts: the
tokens follow the expert-cache state that earlier generations left, and a decode step runs some
experts on the CPU (GGUF Q4_K) while a prefill runs all of them on the GPU (Marlin), so the KV
written while decoding is not bit-equal to a fresh prefill of the same tokens (R4 on PR #43).
So per prompt: session R generates turn 1 and turn 2 with KV reuse (turn 2 prefills only the new
tokens). A fresh cache then prefills R's whole history from position 0 and is fed R's turn-2
reply token by token; at each step its top-1 must equal R's token. Feeding the same tokens keeps
one small difference from steering both runs apart. A wrong cached length or position shows up
as a low match. --all_experts_on_gpu (from src/gpu/check_gpu_side.py, R2) runs every expert on
the GPU and adds the expert outputs in a fixed order, case 2 of the check rules proposed in #41.

StaticCache bookkeeping: HybriMoE's StaticCache counts every decode step twice in past_tokens
(update() adds 1 and prefill_and_generate's change_seq_length(1) adds 1 more). The first turn
never reads it, but the prefill attention of a later turn does (get_usable_length), so the
backend sets past_tokens to the real cached length before each prefill.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

from src.interfaces import GpuSide

REPO_ROOT = Path(__file__).resolve().parents[2]
Message = Dict[str, str]


class ContextFull(ValueError):
    """The session would need more tokens than its StaticCache holds (--max_seq_len)."""


class Backend(Protocol):
    """What Engine needs from the model. HybriMoEBackend is the real one."""
    end_of_turn_id: int

    def chat_ids(self, messages: List[Message], add_generation_prompt: bool) -> List[int]: ...

    def new_cache(self, max_len: int) -> Any: ...

    def generate(self, cache: Any, new_ids: List[int], start: int, max_new_tokens: int,
                 history: List[int], forced: Optional[List[int]] = None) -> List[int]:
        """Prefill new_ids at positions start, start+1, ... (cache[0:start] already holds the KV of
        history[0:start]), then decode greedily. Returns the generated ids; the last one has no KV.
        With `forced`: feed forced[0], forced[1], ... instead of the model's own choices and return
        the model's top-1 before each of them (len(forced) ids, no stop at end of turn)."""
        ...

    def reset_cache(self, cache: Any) -> None: ...

    def decode(self, ids: List[int]) -> str: ...


@dataclass
class EngineConfig:
    max_seq_len: int = 16384      # StaticCache length per session: 31 KB/token for DeepSeek-V2-Lite
    max_new_tokens: int = 256
    kv_reuse: bool = True
    lock_order: str = "os"        # "os": threading.Lock (whoever the OS wakes first); "fifo": FairLock


class FairLock:
    """A lock handed out in the order it was asked for (a ticket lock), for --lock_order fifo.

    threading.Lock promises no order: on release, whichever waiting thread the OS runs first takes
    it. Replaying the 4-session runs of 11/27-12/03 (#174 X5), 12-42% of the model's grants skipped
    a turn that had been waiting longer, and in 13 of 15 static_cpu2 runs one turn waited over 300 s
    while the other sessions kept getting the model.

    Each acquire takes a ticket and waits until that ticket is served; release serves the next one.
    Not reentrant, like threading.Lock. Engine.generate takes the lock twice (a short check, then
    the turn, with the KV prefetch in between), so a session whose prefetch takes longer can fall
    behind one that arrived later; the prefetch is 26-91 ms (#92) against turns of 25-120 s."""

    def __init__(self) -> None:
        self._cv = threading.Condition(threading.Lock())
        self._next = 0        # next ticket to hand out
        self._serving = 0     # the ticket that may hold the lock

    def acquire(self) -> bool:
        with self._cv:
            ticket = self._next
            self._next += 1
            while ticket != self._serving:
                self._cv.wait()
        return True

    def release(self) -> None:
        with self._cv:
            if self._serving >= self._next:
                raise RuntimeError("release of an unlocked FairLock")
            self._serving += 1
            self._cv.notify_all()

    def waiting(self) -> int:
        """Threads waiting for the lock (not counting the holder)."""
        with self._cv:
            return max(0, self._next - self._serving - 1)

    def __enter__(self) -> "FairLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def make_model_lock(order: str):
    if order == "os":
        return threading.Lock()
    if order == "fifo":
        return FairLock()
    raise ValueError(f"lock_order must be 'os' or 'fifo', got {order!r}")


@dataclass
class TurnStats:
    """One turn. Where the time between the driver's turn_start and turn_end goes:
    lock_wait_s (another session's turn on the model) + wait_kv_s (this session's KV coming back)
    + generate_s; generate_s = prefill_s (new tokens, up to the first generated token) + decode_s
    (the other generated tokens, one model step each). prefill_s, decode_s and step_ms are None
    when the backend does not time them (the mock)."""
    session_id: int
    prefill_tokens: int
    generated_tokens: int
    cached_before: int
    wait_kv_s: float
    generate_s: float
    lock_wait_s: float = 0.0
    prefill_s: Optional[float] = None
    decode_s: Optional[float] = None
    step_ms: Optional[List[float]] = None     # one per decode step, in order
    # More units for the turn_stats events (R3): the decoding thread's scheduler counters over
    # generate() (sched_*: Linux only) and, with --phase_times, the main thread's decode phases
    # (ph_*: HybriMoE only). Empty when neither is available.
    extra: Dict[str, float] = field(default_factory=dict)


def sched_snapshot() -> Optional[Dict[str, float]]:
    """This thread's scheduler counters and the process's CPU time, or None off Linux.
    /proc/thread-self/schedstat: time on a CPU, time runnable but waiting for one (ns), slices;
    status: voluntary and involuntary context switches (involuntary = preempted)."""
    try:
        with open("/proc/thread-self/schedstat") as f:
            run_ns, wait_ns, slices = (int(x) for x in f.read().split()[:3])
        sw = {}
        with open("/proc/thread-self/status") as f:
            for line in f:
                if line.startswith(("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches")):
                    k, v = line.split(":")
                    sw[k] = int(v)
        rss_kb = 0
        with open("/proc/self/status") as f:                  # the whole process: a leak shows as growth
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
    except (OSError, ValueError):
        return None
    t = os.times()
    return dict(run=run_ns / 1e9, wait=wait_ns / 1e9, slices=slices,
                vcsw=sw.get("voluntary_ctxt_switches", 0), ivcsw=sw.get("nonvoluntary_ctxt_switches", 0),
                proc_cpu=t.user + t.system, rss_mb=rss_kb / 1024)


def sched_delta(a: Optional[Dict[str, float]], b: Optional[Dict[str, float]], wall: float) -> Dict[str, float]:
    """turn_stats units from two snapshots around generate(): the decoding thread's time on a CPU
    and waiting for one, its slices and switches, and the process's CPU time per second of wall
    (how many CPUs the whole engine, expert threads included, kept busy)."""
    if a is None or b is None:
        return {}
    out = {"sched_run_s": b["run"] - a["run"], "sched_wait_s": b["wait"] - a["wait"],
           "sched_slices": b["slices"] - a["slices"], "sched_vcsw": b["vcsw"] - a["vcsw"],
           "sched_ivcsw": b["ivcsw"] - a["ivcsw"]}
    if wall > 0:
        out["proc_cpus_busy"] = (b["proc_cpu"] - a["proc_cpu"]) / wall
    if b.get("rss_mb"):
        out["proc_rss_mb"] = b["rss_mb"]                      # resident memory after the turn
    return out


@dataclass
class _Session:
    cache: Any
    messages: List[Message] = field(default_factory=list)   # conversation incl. the last reply
    ids: List[int] = field(default_factory=list)            # every token seen or produced
    cached: int = 0                                          # ids[:cached] have KV in the cache


class Engine:
    """generate(session_id, messages) -> (text, token_ids) for the driver (src/driver/driver.py).

    `messages` is the whole conversation so far, ending with a user message; the driver appends
    the returned reply before the next call. A session's history may only grow."""

    def __init__(self, backend: Backend, config: Optional[EngineConfig] = None,
                 gpu: Optional[GpuSide] = None):
        self.backend = backend
        self.config = config or EngineConfig()
        self.gpu = gpu
        self._lock = make_model_lock(self.config.lock_order)   # one turn on the model at a time
        self._sessions: Dict[int, _Session] = {}
        self.stats: List[TurnStats] = []
        self.last_stats: Dict[int, TurnStats] = {}   # per session, for the driver's turn_stats events

    # ---- session lifetime ---------------------------------------------------
    def _new_session(self, session_id: int) -> _Session:
        s = _Session(cache=self.backend.new_cache(self.config.max_seq_len))
        self._sessions[session_id] = s
        if self.gpu is not None:
            self.gpu.register_session(session_id, s.cache)
        return s

    def end_session(self, session_id: int) -> None:
        """Drop the session's KV (the driver calls this after the last turn)."""
        with self._lock:
            if self._sessions.pop(session_id, None) is not None and self.gpu is not None:
                self.gpu.release_session(session_id)

    def sessions(self) -> List[int]:
        with self._lock:
            return sorted(self._sessions)

    # ---- one turn -----------------------------------------------------------
    def _tokens_to_add(self, s: _Session, messages: List[Message]) -> List[int]:
        """Token ids to append to s.ids for this call."""
        if not s.messages:
            return self.backend.chat_ids(messages, add_generation_prompt=True)
        n = len(s.messages)
        if messages[:n] != s.messages:
            raise ValueError("a session's earlier messages changed; only appending is supported")
        if len(messages) == n:
            raise ValueError("no new message since the last reply")
        before = self.backend.chat_ids(s.messages, add_generation_prompt=False)
        after = self.backend.chat_ids(messages, add_generation_prompt=True)
        if after[:len(before)] != before:
            raise ValueError("chat template output for the earlier turns changed when a message was "
                             "added; cannot prefill only the new tokens")
        closing = [] if s.ids and s.ids[-1] == self.backend.end_of_turn_id else [self.backend.end_of_turn_id]
        return closing + after[len(before):]

    def _prefetch(self, session_id: int) -> None:
        if self.gpu is None:
            return
        h = self.gpu.prefetch_kv(session_id)     # idempotent
        h.wait()
        if h.error() is not None:
            raise RuntimeError(f"prefetch_kv({session_id}) failed") from h.error()

    def generate(self, session_id: int, messages: List[Message]) -> Tuple[str, List[int]]:
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("messages must end with a user message")
        t0 = time.perf_counter()
        with self._lock:                # waits while another session's turn holds it: lock_wait_s
            tq = time.perf_counter()
            known = session_id in self._sessions
        if known:
            # Wait for this session's KV before taking the lock, so the other sessions keep the
            # model meanwhile (R1, #43). Safe: the driver calls on_turn_start first, so the
            # scheduler does not offload this session again.
            self._prefetch(session_id)
        ta = time.perf_counter()
        with self._lock:
            tb = time.perf_counter()
            s = self._sessions.get(session_id) or self._new_session(session_id)
            ids = s.ids + self._tokens_to_add(s, messages)
            need = len(ids) + self.config.max_new_tokens
            if need > self.config.max_seq_len:
                raise ContextFull(f"session {session_id} needs {need} tokens "
                                  f"(history {len(ids)} + max_new_tokens {self.config.max_new_tokens}), "
                                  f"max_seq_len is {self.config.max_seq_len}")
            # before every turn (#32), again under the lock: free when the KV is already on the
            # GPU, and an offloaded KV is never decoded whatever happened in between
            self._prefetch(session_id)
            t1 = time.perf_counter()
            start = s.cached if self.config.kv_reuse else 0
            if start == 0 and s.cached:
                self.backend.reset_cache(s.cache)
            s0 = sched_snapshot()
            gen = self.backend.generate(s.cache, ids[start:], start, self.config.max_new_tokens, ids)
            t2 = time.perf_counter()
            extra = sched_delta(s0, sched_snapshot(), t2 - t1)
            extra.update(getattr(self.backend, "last_phases", None) or {})
            extra.update(getattr(self.backend, "last_extra", None) or {})
            if not gen:
                raise RuntimeError("backend generated no token")
            text = self.backend.decode(gen)
            timing = getattr(self.backend, "last_timing", None)   # (prefill_s, [step_ms]) or None
            prefill_s, step_ms = timing if timing is not None else (None, None)
            st = TurnStats(session_id, len(ids) - start, len(gen), start,
                           wait_kv_s=(ta - tq) + (t1 - tb), generate_s=t2 - t1,
                           lock_wait_s=(tq - t0) + (tb - ta),
                           prefill_s=prefill_s,
                           decode_s=None if step_ms is None else sum(step_ms) / 1000.0,
                           step_ms=step_ms, extra=extra)
            self.stats.append(st)
            self.last_stats[session_id] = st
            s.ids = ids + gen
            s.cached = len(s.ids) - 1
            s.messages = list(messages) + [{"role": "assistant", "content": text}]
            return text, list(gen)


# --------------------------------------------------------------------------
# The real model
# --------------------------------------------------------------------------

def _import_generate_tokens():
    scripts = str(REPO_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import generate_tokens  # noqa: E402  (scripts/ is not a package)
    return generate_tokens


class HybriMoEBackend:
    """DeepSeek-V2-Lite on HybriMoE. Needs a GPU and the HybriMoE build (scripts/setup_hybrimoe.md)."""

    def __init__(self, args: argparse.Namespace):
        import platform
        import torch
        from ktransformers.operators.flashinfer_wrapper import flashinfer_enabled
        from ktransformers.util.utils import get_compute_capability, get_device
        from ktransformers.util.vendors import GPUVendor, device_manager

        if getattr(args, "use_cuda_graph", False):
            raise ValueError("use_cuda_graph must stay off: offload replaces the KV tensors (GpuSide)")
        gt = _import_generate_tokens()
        self.torch = torch
        self.model, self.tokenizer, self.config = gt.load_model(args)   # greedy is forced there
        self.chunk = args.chunk_prefill_size
        self.device_map = self.model.gguf_loader.tensor_device_map
        dev = get_device("blk.0.self_attn", self.device_map)
        self.device = "cuda:0" if dev == "cuda" else dev
        self.end_of_turn_id = self.tokenizer.eos_token_id
        self.im_end = "<|im_end|>"
        cfg = self.config
        self.flashinfer = (platform.system() != "Windows"
                           and cfg.architectures[0] in ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM")
                           and flashinfer_enabled and get_compute_capability() >= 8
                           and device_manager.gpu_vendor == GPUVendor.NVIDIA)
        self.generation_config, _ = self.model._prepare_generation_config(None, do_sample=False)
        self.phase_times = bool(getattr(args, "phase_times", False))
        # SMT check (src/driver/smt_probe.py): (a) where the decoding thread ran and what its sibling did
        self._smt = None
        if getattr(args, "smt_probe", False):
            from src.driver.smt_probe import SmtProbe
            self._smt = SmtProbe()
        # (b) the decoding thread alone on one CPU, its sibling kept free or not; installed at the
        # first turn, when every engine thread exists
        self._pin = None
        if getattr(args, "pin_decode", None) is not None:
            from src.driver.smt_probe import DecodePin
            self._pin = DecodePin(args.pin_decode, bool(getattr(args, "reserve_sibling", False)),
                                  allow_outside=bool(getattr(args, "pin_outside", False)))
        self._pin_installed = False
        # After #186 (R3): who else runs during a turn (src/driver/thread_census.py), a per-turn re-pin of
        # threads born since the first turn, the decoding thread's nice value, and HSS's prefill split
        self._census = bool(getattr(args, "thread_census", False))
        self._repin = bool(getattr(args, "repin_each_turn", False))
        self._nice = getattr(args, "decode_nice", None)
        self._split = None
        self._want_split = bool(getattr(args, "prefill_split", False))
        self._gc_off = bool(getattr(args, "gc_off", False))
        self._gc_frozen = False
        self._gc_timer = None
        self._pinned_cpu = None
        self._step_hook = None                    # called by _generate after the prefill and every step
        self.logit_sink = None                    # tf-logits: a list that gets each position's logits (CPU)
        self.last_extra = None
        # --full_graph: each session's decode step replayed from one CUDA graph (src/gpu/step_graphs.py)
        self._graphs = None
        if getattr(args, "full_graph", False):
            if self.flashinfer:
                raise ValueError("--full_graph is written for the Triton decode attention, not flashinfer MLA")
            if self.phase_times:
                raise ValueError("--full_graph and --phase_times exclude each other: a replay runs no Python")
            from src.gpu.step_graphs import torch_step_graphs
            self._graphs = torch_step_graphs(torch, self.model,
                                             log=lambda m: print(f"[engine] {m}", file=sys.stderr))
            print("[engine] whole-step CUDA graph per session (every routed expert on the CPU)", file=sys.stderr)
        self._phases = None                       # src/gpu/decode_phases.DecodePhases, at the first turn
        self.last_phases = None
        try:  # transformers==4.43
            self.warper = self.model._get_logits_warper(self.generation_config, device=self.device)
        except Exception:
            self.warper = self.model._get_logits_warper(self.generation_config)
        # prefill uses flash_attn_func either way (DeepSeek-V2-Chat-gpu.yaml: absorb_for_prefill off)
        print(f"[engine] decode attention: {'flashinfer MLA' if self.flashinfer else 'Triton'}; "
              "prefill: flash_attn_func", file=sys.stderr)

    def chat_ids(self, messages, add_generation_prompt):
        return [int(t) for t in self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=True)]

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def new_cache(self, max_len):
        from ktransformers.models.custom_cache import StaticCache
        return StaticCache(config=self.model.config, max_batch_size=1, max_cache_len=max_len,
                           device=self.device_map, dtype=self.model.dtype)

    def reset_cache(self, cache):
        cache.reset()

    @staticmethod
    def _set_cached_len(cache, n):
        # past_tokens drifts (decode counts twice); prefill attention reads it, so set the truth
        for layer in range(len(cache.past_tokens)):
            cache.past_tokens[layer] = n

    def _pick(self, history_t, logits):
        scores = self.warper(history_t, logits[:, -1, :])
        return self.torch.argmax(scores, dim=-1)

    def generate(self, cache, new_ids, start, max_new_tokens, history, forced=None):
        extra = {}
        if self._want_split and self._split is None:
            # at the first turn, so it wraps the driver's --experts placement (outermost)
            from ktransformers.operators.experts import KExpertsCache
            from src.gpu.expert_place import install_prefill_split
            self._split = install_prefill_split(KExpertsCache._instance)
        if self._pin is not None and not self._pin_installed:
            reserved = self._pin.install()
            self._pin_installed = True
            print(f"[engine] decoding thread on CPU {self._pin.cpu}; CPUs {sorted(reserved)} kept from "
                  f"every other thread" + ("; re-pinned every turn" if self._repin else ""), file=sys.stderr)
        tid = threading.get_native_id()
        extra["decode_tid"] = float(tid)          # joins per-thread perf counters to turns (bench/perf_main.sh)
        import gc
        if self._gc_off and not self._gc_frozen:
            gc.collect()
            gc.freeze()                           # the loaded model's objects: never scanned again
            self._gc_frozen = True
        if self._census and self._gc_timer is None:
            from src.driver.thread_census import GcTimer
            self._gc_timer = GcTimer()
            gc.callbacks.append(self._gc_timer)
        if self._census and self._pin is not None and self._pinned_cpu is None:
            from src.driver.thread_census import PinnedCpu
            self._pinned_cpu = PinnedCpu(self._pin.cpu, self._pin.topo.sibling(self._pin.cpu))
        old_nice = None
        if self._nice is not None:
            try:
                old_nice = os.getpriority(os.PRIO_PROCESS, tid)
                os.setpriority(os.PRIO_PROCESS, tid, int(self._nice))
                extra["decode_nice"] = float(os.getpriority(os.PRIO_PROCESS, tid))
            except OSError as e:                      # a negative value needs CAP_SYS_NICE
                print(f"[engine] --decode_nice {self._nice}: {e}; running at the default", file=sys.stderr)
                self._nice, old_nice = None, None
        before = None
        if self._census:
            from src.driver import thread_census
            before = thread_census.snapshot()
        if self._pin is not None:
            self._pin.enter(sweep=self._repin)
        hooks = []
        if self._repin and self._pin is not None:
            hooks.append(lambda: self._pin.sweep_new(skip={tid}))
        if self._pinned_cpu is not None:
            self._pinned_cpu.start()
            hooks.append(self._pinned_cpu.sample)
        self._step_hook = (lambda: [h() for h in hooks]) if hooks else None
        if self._gc_timer is not None:
            self._gc_timer.on = True
        if self._gc_off:
            gc.disable()
        try:
            return self._generate(cache, new_ids, start, max_new_tokens, history, forced)
        finally:
            if self._gc_off:
                gc.enable()
            self._step_hook = None
            if self._census:
                from src.driver import thread_census
                after = thread_census.snapshot()
                stats, names = thread_census.delta(before, after, tid,
                                                   self._pin.cpu if self._pin is not None else None,
                                                   thread_census.python_tids())
                extra.update(stats)
                self_run = after.get(tid, (0.0,))[0] - before.get(tid, (0.0,))[0]
                if self._pinned_cpu is not None:
                    extra.update(self._pinned_cpu.stop(self_run))
                if self._gc_timer is not None:
                    self._gc_timer.on = False
                    extra.update(self._gc_timer.take())
                if names and stats.get("census_pin_run_s", 0.0) > 0.1:
                    top = sorted(names.items(), key=lambda kv: -kv[1])[:5]
                    print("[census] threads allowed on the pinned CPU: " +
                          ", ".join(f"{n} {v:.2f}s" for n, v in top), file=sys.stderr)
            if self._pin is not None:
                self._pin.leave()
            if old_nice is not None:
                os.setpriority(os.PRIO_PROCESS, tid, old_nice)
            if self._split is not None:
                extra.update(self._split.take())
            self.last_extra = extra

    def _generate(self, cache, new_ids, start, max_new_tokens, history, forced=None):
        torch = self.torch
        from ktransformers.operators.flashinfer_wrapper import MLAWrapperSingleton
        from ktransformers.util.utils import get_all_used_cuda_device

        model, dev, cfg = self.model, self.device, self.config
        all_cuda = get_all_used_cuda_device(self.device_map)
        torch.cuda.set_device(dev)
        out: List[int] = []
        self.last_timing = None
        self.last_phases = None
        if self.phase_times and self._phases is None:
            # installed at the first turn, so after every other wrapper (all_experts_on_gpu, HSS cost)
            from src.gpu.decode_phases import DecodePhases
            self._phases = DecodePhases()
        step_ms: List[float] = []
        t_start = time.perf_counter()
        with torch.no_grad():
            inputs = torch.tensor([history], dtype=torch.long, device=dev)   # for the logits warper
            new_t = torch.tensor([new_ids], dtype=torch.long, device=dev)
            n = len(new_ids)
            positions = torch.arange(start, start + n, device=dev, dtype=torch.int32)
            self._set_cached_len(cache, start)
            # prefill, in chunks, starting after the cached tokens
            for c0 in range(0, n, self.chunk):
                c1 = min(c0 + self.chunk, n)
                cache.cur_idx = positions[c0:c1]
                embeds = model.model.embed_tokens(new_t[:, c0:c1].to("cpu")).to(dev)
                if self.flashinfer:
                    MLAWrapperSingleton.update_buffer(cache.max_pages)
                    MLAWrapperSingleton.need_plan_all()
                logits = model(inputs_embeds=embeds, cache_position=positions[c0:c1],
                               past_key_values=cache, return_dict=False,
                               use_cache=True)[0][:, -1, :].unsqueeze(0).clone().to(dev)
            nxt = self._pick(inputs, logits)
            if self.logit_sink is not None:
                self.logit_sink.append(logits[:, -1, :].float().cpu().squeeze(0))
            if self.flashinfer:
                MLAWrapperSingleton.reset_buffer()
            out.append(int(nxt))                # int() waits for the GPU: the prefill is done
            if self._step_hook is not None:
                self._step_hook()               # --repin_each_turn / --thread_census (generate())
            t_prev = time.perf_counter()
            prefill_s = t_prev - t_start
            if self._phases is not None:
                self._phases.reset()            # decode steps only
            if self._smt is not None:
                self._smt.start()
            pos = start + n                     # position of the token just generated
            steps = len(forced) if forced is not None else max_new_tokens
            # like prefill_and_generate: the prefill token is not checked for end of turn
            for i in range(1, steps):
                fed = (torch.tensor([[forced[i - 1]]], dtype=torch.long, device=dev)
                       if forced is not None else nxt.view(1, 1))
                inputs = torch.cat((inputs, fed), dim=-1)
                cache_position = torch.tensor([pos], device=dev, dtype=torch.int32)
                position_ids = cache_position.unsqueeze(0)
                if self.flashinfer:
                    MLAWrapperSingleton.plan_all(None, None, None, position_ids.squeeze(1) + 1,
                                                 cfg.num_attention_heads, cfg.kv_lora_rank,
                                                 cfg.qk_rope_head_dim, cache.page_size,
                                                 model.model.layers[0].self_attn.softmax_scale,
                                                 torch.bfloat16, torch.bfloat16)
                embeds = model.model.embed_tokens(fed.to("cpu")).to(dev)
                if self._graphs is not None:
                    logits = self._graphs.step(cache, embeds, cache_position)
                else:
                    logits = model(inputs_embeds=embeds, position_ids=position_ids,
                                   cache_position=cache_position, past_key_values=cache,
                                   return_dict=False, use_cache=True)[0]
                for d in all_cuda:
                    torch.cuda.synchronize(d)
                nxt = self._pick(inputs, logits)
                if self.logit_sink is not None:   # a copy: a graph's logits buffer is reused next step
                    self.logit_sink.append(logits[:, -1, :].float().cpu().squeeze(0))
                out.append(int(nxt))
                t_now = time.perf_counter()
                step_ms.append((t_now - t_prev) * 1000.0)
                if self._smt is not None:
                    self._smt.step(step_ms[-1])
                if self._step_hook is not None:
                    self._step_hook()               # its time counts to the next step: a real cost
                t_prev = t_now
                pos += 1
                if forced is None and self._is_end(out[-1]):
                    break
            self._set_cached_len(cache, start + n + len(out) - 1)
        self.last_timing = (prefill_s, step_ms)
        if self._phases is not None and step_ms:
            ph = self._phases.per_token(sum(step_ms) / 1000.0, len(step_ms))
            self.last_phases = {f"ph_{k}_ms": v for k, v in ph.items()}
            self.last_phases.update({f"ph_{k}": v for k, v in self._phases.percentiles().items()})
        if self._smt is not None and step_ms:
            self.last_phases = dict(self.last_phases or {}, **self._smt.summary())
        if self._graphs is not None:
            self.last_phases = dict(self.last_phases or {}, **self._graphs.stats.take())
        return out

    def _is_end(self, tok):
        return tok == self.end_of_turn_id or self.tokenizer.decode([tok]) == self.im_end


def all_experts_on_gpu() -> None:
    """Every expert on the GPU, outputs added in a fixed order: the result no longer depends on what
    is cached. The two hooks of src/gpu/check_gpu_side.py (R2), applied to the loaded model's cache;
    to be replaced by R2's importable version (discussion in #41)."""
    from ktransformers.operators.experts import KExpertsCache
    cache = KExpertsCache._instance
    if cache is None:
        raise RuntimeError("no KExpertsCache: load the model with DeepSeek-V2-Chat-gpu.yaml first")
    calc, get = cache.calc_experts, cache.get_experts_weights

    def on_gpu(load_idxs, unload_idxs, org_indexes, generate, id_counts):
        calc(load_idxs, unload_idxs, org_indexes, generate, id_counts)   # still counted
        return [], load_idxs + unload_idxs, org_indexes

    def in_fixed_order(expert_idxs, layer_idx, loading_lock, prefill=False):
        weights, order = get(expert_idxs, layer_idx, loading_lock, prefill)
        return weights, sorted(order)

    cache.calc_experts, cache.get_experts_weights = on_gpu, in_fixed_order


def kv_mb_per_session(config, max_seq_len: int) -> float:
    """GPU memory of one session's StaticCache (MLA): pages of 64 tokens x layers x
    (kv_lora_rank + qk_rope_head_dim) bfloat16 values. 16384 tokens = 486 MiB on DeepSeek-V2-Lite,
    which R4 measured (#43). An offload frees all of it, not only the tokens in use."""
    pages = (max_seq_len + 63) // 64
    width = config.kv_lora_rank + config.qk_rope_head_dim
    return pages * 64 * width * 2 * config.num_hidden_layers / 2 ** 20


def load_engine(args: argparse.Namespace, gpu: Optional[GpuSide] = None) -> Engine:
    cfg = EngineConfig(max_seq_len=args.max_seq_len, max_new_tokens=args.max_new_tokens,
                       kv_reuse=not args.no_kv_reuse, lock_order=getattr(args, "lock_order", "os"))
    return Engine(HybriMoEBackend(args), cfg, gpu)


def add_engine_args(p: argparse.ArgumentParser) -> None:
    _import_generate_tokens().add_model_args(p)      # --gguf_path, --cache_size, --max_new_tokens, ...
    p.add_argument("--max_seq_len", type=int, default=EngineConfig.max_seq_len,
                   help="StaticCache length per session (tokens); 16384 = 486 MiB for DeepSeek-V2-Lite")
    p.add_argument("--phase_times", action="store_true",
                   help="time the main thread's decode phases per turn (src/gpu/decode_phases.py) into turn_stats")
    p.add_argument("--smt_probe", action="store_true",
                   help="per decode step: the decoding thread's CPU and its hyperthread sibling's load, "
                        "into turn_stats smt_* (src/driver/smt_probe.py)")
    p.add_argument("--pin_decode", type=int, default=None, metavar="CPU",
                   help="run each turn's decoding on CPU only, every other thread off it. --policy static; any "
                        "other policy needs --pin_outside and a CORES that leaves CPU out (checked at start)")
    p.add_argument("--reserve_sibling", action="store_true",
                   help="with --pin_decode: also keep every other thread off CPU's hyperthread sibling")
    p.add_argument("--pin_outside", action="store_true",
                   help="with --pin_decode: CPU may be outside the job's CORES. Run with CORES leaving out CPU "
                        "and its sibling, so the experts, the tools and TACO's core groups never use them, "
                        "and the decoding thread has that physical core to itself (any --policy)")
    p.add_argument("--lock_order", choices=["os", "fifo"], default="os",
                   help="who gets the model next when several sessions wait: os = threading.Lock (default, "
                        "what every run before 12/04 used), fifo = in the order they asked (FairLock, #174 X5)")
    p.add_argument("--full_graph", action="store_true",
                   help="decode each session's step as one CUDA graph (src/gpu/step_graphs.py): every routed "
                        "expert on the CPU, so the driver needs --experts cpu; not with --phase_times")
    p.add_argument("--thread_census", action="store_true",
                   help="per turn: CPU time of the other threads, of the other Python threads (a bound on GIL "
                        "holding) and of threads allowed on the pinned CPU, into turn_stats census_* "
                        "(src/driver/thread_census.py)")
    p.add_argument("--repin_each_turn", action="store_true",
                   help="with --pin_decode: move every other thread off the pinned CPU at every turn, not only "
                        "at the first (threads born later inherit the decoding thread's CPU)")
    p.add_argument("--decode_nice", type=int, default=None, metavar="N",
                   help="the decoding thread's nice value during a turn (negative needs CAP_SYS_NICE; "
                        "without it the engine says so and runs at the default)")
    p.add_argument("--gc_off", action="store_true",
                   help="freeze the loaded objects at the first turn (gc.freeze) and keep Python's garbage "
                        "collector off during every turn, on between turns")
    p.add_argument("--prefill_split", action="store_true",
                   help="per turn: HSS's prefill experts, cached or not and run on CPU or GPU, into turn_stats "
                        "pf_* (src/gpu/expert_place.py PrefillSplit)")
    p.add_argument("--no_kv_reuse", action="store_true",
                   help="prefill the whole conversation every turn instead of only the new tokens")


# --------------------------------------------------------------------------
# CLI: golden outputs and the reuse check
# --------------------------------------------------------------------------

FOLLOW_UP = "Summarize your answer in two sentences."


def _match(a: List[int], b: List[int]) -> float:
    """Share of positions with the same token; a length difference counts as mismatches."""
    return sum(x == y for x, y in zip(a, b)) / max(len(a), len(b), 1)


def check_reuse(engine: Engine, prompts, follow_up: str = FOLLOW_UP) -> List[dict]:
    """Teacher-forced reuse check (module docstring). One row per prompt."""
    rows = []
    be = engine.backend
    engine.config.kv_reuse = True
    for i, (pid, messages) in enumerate(prompts):
        sid = -1 - i                                   # ids the driver never uses
        text, _ = engine.generate(sid, messages)
        msgs = list(messages) + [{"role": "assistant", "content": text},
                                 {"role": "user", "content": follow_up}]
        _, reply = engine.generate(sid, msgs)
        st = engine.stats[-1]
        s = engine._sessions[sid]
        history = s.ids[:len(s.ids) - len(reply)]      # everything before turn 2's reply
        engine.end_session(sid)
        fresh = be.new_cache(engine.config.max_seq_len)
        top1 = be.generate(fresh, history, 0, len(reply), history, forced=reply)
        del fresh
        rows.append({"id": pid, "teacher_forced_match": _match(top1, reply),
                     "turn2_tokens": len(reply),
                     "turn2_prefill_tokens": {"reuse": st.prefill_tokens, "fresh": len(history)}})
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["golden", "check-reuse", "interleave", "tf-logits"],
                   help="golden: {id, token_ids} per prompt like generate_tokens.py; "
                        "check-reuse: 2 turns per prompt, KV reuse vs a fresh prefill, teacher-forced; "
                        "interleave: every prompt is a session, turn 1 of all of them, then turn 2 "
                        "(FOLLOW_UP) of all of them, one {id: '<prompt>/t<turn>', token_ids} per turn, so "
                        "sessions alternate on the model as in the driver (checks --full_graph's graph per session); "
                        "tf-logits: eager all-CPU against --full_graph and HSS fed the same tokens, logits compared "
                        "per position (src/gpu/tf_logits.py; needs --experts cpu --full_graph)")
    add_engine_args(p)
    p.add_argument("--experts", choices=["hss", "cpu"], default="hss",
                   help="golden / interleave: decode experts by HybriMoE's split or all on the CPU "
                        "(src/gpu/expert_place.py); --full_graph needs cpu")
    p.add_argument("--all_experts_on_gpu", action="store_true",
                   help="check-reuse: every expert on the GPU, fixed summation order (R2's hooks)")
    p.add_argument("--min_match", type=float, default=0.90,
                   help="check-reuse / tf-logits: lowest teacher-forced match that passes. Run 1 (#80): 94.0%% "
                        "with hybrid experts, 95.7%% with every expert on the GPU (prefill and decode "
                        "use different attention kernels); a wrong KV length or position gives < 50%%")
    args = p.parse_args(argv)
    gt = _import_generate_tokens()
    gt.check_args(args)
    prompts = gt.read_prompts(sys.stdin)
    out = gt.json_stdout()
    interleave_history: List[list] = []
    if args.full_graph and args.experts != "cpu":
        p.error("--full_graph runs every routed expert on the CPU: give --experts cpu too")
    if args.mode == "tf-logits" and not (args.full_graph and args.experts == "cpu"):
        p.error("tf-logits checks the whole-step graph: give --experts cpu --full_graph")
    engine = load_engine(args)
    undo_place = None
    if args.experts != "hss":
        from ktransformers.operators.experts import KExpertsCache
        from src.gpu.expert_place import install as place_experts
        undo_place = place_experts(KExpertsCache._instance, args.experts)
    if args.mode == "tf-logits":
        from src.gpu import tf_logits
        rows = tf_logits.run(engine, prompts, FOLLOW_UP, out, undo_place,
                             lambda: place_experts(KExpertsCache._instance, args.experts))
        g = [r for r in rows if r["run"] == "graph" and r.get("positions")]
        worst = min((r["top1_agree"] for r in g), default=0.0)
        print(f"[engine] tf-logits: worst graph top-1 agreement {worst:.1%} "
              f"(threshold {args.min_match:.0%})", file=sys.stderr)
        sys.exit(0 if g and worst >= args.min_match and sum(r.get("graph_replays", 0) for r in g) else 1)
    if args.mode == "interleave":
        for turn in (1, 2):
            for i, (pid, messages) in enumerate(prompts):
                msgs = messages if turn == 1 else interleave_history[i] + [{"role": "user", "content": FOLLOW_UP}]
                text, ids = engine.generate(i, msgs)
                if turn == 1:
                    interleave_history.append(list(messages) + [{"role": "assistant", "content": text}])
                out.write(json.dumps({"id": f"{pid}/t{turn}", "token_ids": ids}) + "\n")
        return
    if args.mode == "golden":
        for i, (pid, messages) in enumerate(prompts):
            _, ids = engine.generate(i, messages)
            engine.end_session(i)
            out.write(json.dumps({"id": pid, "token_ids": ids}) + "\n")
        return
    if args.all_experts_on_gpu:
        all_experts_on_gpu()
    rows = check_reuse(engine, prompts)
    for r in rows:
        out.write(json.dumps(r) + "\n")
    worst = min(r["teacher_forced_match"] for r in rows) if rows else 0.0
    print(f"[engine] check-reuse: worst teacher-forced turn-2 match {worst:.1%} "
          f"(threshold {args.min_match:.0%})", file=sys.stderr)
    sys.exit(0 if worst >= args.min_match else 1)


if __name__ == "__main__":
    main()
