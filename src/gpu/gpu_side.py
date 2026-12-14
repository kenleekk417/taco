"""GpuSide on HybriMoE's expert cache and per-session KV (R2, issue #10).

    from src.gpu.gpu_side import HybrimoeGpuSide            # after the model is loaded
    gpu = HybrimoeGpuSide.from_config(log, {"tool_aware_gpu": True, "overlap_copies": True},
                                      min_slots=config.num_experts_per_tok)
    gpu.register_session(sid, static_cache)     # engine: the session's StaticCache exists
    gpu.offload_kv(sid)                         # scheduler: the session waits for a tool
    gpu.resize_expert_cache(24)                 #   ... and its memory holds 8 more slots
    gpu.resize_expert_cache(16)                 # scheduler: shortly before the tool returns
    gpu.prefetch_kv(sid)
    h = gpu.prefetch_kv(sid); h.wait()          # engine: before every turn; then check h.error()
    st = gpu.get_gpu_status()

Nothing in our HybriMoE fork changes. This module works on the KExpertsCache object from outside
(the attributes in _CACHE_ATTRS; the constructor fails if one is missing) and wraps three methods:
KExpertsMarlin.forward (a lock), KExpertsCache.get_expert_place and calc_experts (hit counters).

Background work. The three async calls put a job on one worker thread and return a Handle at
once. Jobs run in the order of the calls. A failure is kept in Handle.error() and logged as
"gpu_error"; the state is then as before the job (cache not resized, KV where it was).

Expert cache (resize_expert_cache).
- HybriMoE allocates all GPU slots in one block at start, so nothing can be released. Here the
  slots are regrouped into levels: level k is the k-th slot of every MoE layer, one GPU
  allocation (gate, up and down of all layers; 108 MiB on DeepSeek-V2-Lite). At construction the
  start block is replaced by one allocation per level and the same experts are loaded again, so
  the cache holds what it held before (same tokens as without this module).
- Grow: allocate the new levels, then add their slots to the free lists. They fill as experts
  miss; nothing is evicted while a layer has a free slot.
- Shrink: per layer, evict the experts with the lowest score until `slots` are left, copy
  experts that sit in a level being removed into a free lower slot (GPU to GPU), wait until the
  GPU has finished everything queued so far, then free the levels.
- "Between layers": the decode thread holds a lock while one MoE layer runs
  (KExpertsMarlin.forward); the worker takes the same lock to change the slot lists.

KV (offload_kv / prefetch_kv), for the MLA StaticCache of DeepSeek-V2/V3 (one tensor per layer
in key_cache, value_cache unused; roles/R2-gpu/notes/gpu_cache.md section 6).
- Offload: copy the used pages of every layer into one pinned host buffer (allocated at the
  session's first offload, kept until release_session), wait for the copy, then free the GPU
  tensors. Prefetch: allocate new GPU tensors, copy the pages back, put them into key_cache.
- A layer below `merge_below_mb` (default 1 MiB) is not copied alone: all layers are gathered
  into one GPU tensor and cross PCIe in one copy (small copies in both directions at once were
  slower than one direction on devbox, issue #38).
- A copy is queued `copy_chunk_mb` (default 4 MiB) at a time, and the worker waits for each chunk
  before it queues the next. With a whole KV queued at once, kernels submitted afterwards ran
  only when the copy was over, on its own stream or not (laptop, src/gpu/bench_kv_move.py).
- The used pages come from StaticCache.past_tokens. HybriMoE counts a decoded token twice
  there, so this can copy more pages than needed, never fewer.

Feature flags (docs/workflow.md, "Feature flags"; both off by default):
- tool_aware_gpu off: the calls check their arguments (same ValueErrors) and log, but the KV
  stays on the GPU and the cache keeps its size. The cache is left as HybriMoE built it (no
  levels, no lock); only the hit counters are installed. Events then carry what really
  happened: 0 MB moved, the unchanged slot count.
- overlap_copies on: KV copies run on two streams of their own, one per direction. Off: on the
  default stream, in line with the model's kernels.

Streams. The worker orders its work against its own current stream, which is the device's
default stream: an offload waits for it before reading the KV, and a shrink copies slots on it
and frees memory after an event on it. This is the model's stream as long as the engine decodes
on the default stream (HybriMoE does). An engine that decodes inside `torch.cuda.stream(...)`
would break that ordering.

Not here: the engine (R3) decides when a session is decoded; a session must not be decoded while
its KV is offloaded. The 6.9 GB of expert weights that HybriMoE leaves on the GPU after loading
are a separate fix in our HybriMoE fork; release_leftover_weights() below does the same from
outside for tests on a small GPU.
"""
from __future__ import annotations

import gc
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from src.interfaces import EventLog, GpuSide, GpuStatus, Handle

MIB = 2 ** 20
_ROUND = 2 * MIB  # PyTorch's CUDA allocator rounds allocations of 10 MiB and more up to 2 MiB

# What this module reads or changes in KExpertsCache (ktransformers/operators/experts.py).
_CACHE_ATTRS = (
    "devices_usage", "load_size", "slots2layer", "free_memory_slots", "loaded_experts_idx",
    "gate_memory", "up_memory", "down_memory", "gate_views", "up_views", "down_views",
    "gate_storage", "up_storage", "down_storage", "gate_shape", "up_shape", "down_shape",
    "dtype", "expert_num_per_layer", "copy_stream", "prefetch_stream", "score_aware_cache",
    "get_expert_place", "calc_experts", "unload_expert_weights",
)

# Held by the decode thread while one MoE layer runs, and by the worker while it changes the
# slot lists. One lock for the process: KExpertsCache is a singleton.
_LAYER_LOCK = threading.Lock()


def _install_layer_lock() -> None:
    from ktransformers.operators.experts import KExpertsMarlin

    if getattr(KExpertsMarlin, "_taco_layer_lock", False):
        return
    orig = KExpertsMarlin.forward

    def forward(self, *args, **kwargs):
        with _LAYER_LOCK:
            return orig(self, *args, **kwargs)

    KExpertsMarlin.forward = forward
    KExpertsMarlin._taco_layer_lock = True


def _wait_event(event, poll_s: float = 0.0002) -> None:
    """Block this thread (not the GPU, not other threads) until a CUDA event has happened."""
    while not event.query():
        time.sleep(poll_s)


def release_leftover_weights() -> float:
    """Free the expert weights HybriMoE leaves on the GPU after loading; returns MiB freed.

    KLinearMarlin.load keeps the packed weight in `weight` and `marlin_q_w`; move() clears only
    `marlin_q_w` (operators/linear.py), so every expert stays on the GPU although nothing reads
    it (gpu_cache.md, section 10). Needs the torch.zeros fix in KLinearMarlin.forward
    (ntu-pp-final-project #40), otherwise reusing this memory can give NaN outputs."""
    import torch
    from ktransformers.operators.linear import KLinearMarlin

    freed = 0
    for obj in gc.get_objects():
        try:
            if (isinstance(obj, KLinearMarlin) and getattr(obj, "marlin_q_w", 0) is None
                    and torch.is_tensor(getattr(obj, "weight", None)) and obj.weight.is_cuda):
                freed += obj.weight.numel() * obj.weight.element_size()
                obj.weight = None
        except Exception:  # objects that fail isinstance/getattr are not ours
            continue
    gc.collect()
    torch.cuda.empty_cache()
    return freed / MIB


# --------------------------------------------------------------------------
# Handle and worker thread
# --------------------------------------------------------------------------

class _Job:
    """The Handle of src/interfaces.py. Without `fn` it is already done."""

    def __init__(self, fn: Optional[Callable[[], None]] = None, session: Optional[int] = None):
        self.fn, self.session = fn, session
        self._done = threading.Event()
        self._error: Optional[BaseException] = None
        if fn is None:
            self._done.set()

    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: Optional[float] = None) -> None:
        self._done.wait(timeout)

    def error(self) -> Optional[BaseException]:
        return self._error


class _Worker:
    """One thread that runs the jobs in the order they were submitted."""

    def __init__(self, on_error: Callable[[_Job, BaseException], None]):
        self.on_error = on_error
        self.pending = 0  # jobs submitted and not finished
        self._count_lock = threading.Lock()
        self._queue: "queue.Queue[Optional[_Job]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="gpu-side", daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[[], None], session: Optional[int] = None) -> _Job:
        job = _Job(fn, session)
        with self._count_lock:
            self.pending += 1
        self._queue.put(job)
        return job

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        import torch

        while True:
            job = self._queue.get()
            if job is None:
                return
            try:
                with torch.no_grad():  # grad mode is per thread; the model's thread has it off
                    job.fn()
            except BaseException as e:  # noqa: BLE001  (kept for Handle.error(), never raised here)
                job._error = e
                self.on_error(job, e)
            finally:
                job.fn = None
                with self._count_lock:
                    self.pending -= 1
                job._done.set()


# --------------------------------------------------------------------------
# Expert cache: slots in levels that can be added and released
# --------------------------------------------------------------------------

class _SlotPool:
    def __init__(self, cache):
        import torch

        if len(cache.devices_usage) != 1:
            raise NotImplementedError("the expert cache is on several GPUs; only one is supported")
        self.torch, self.cache = torch, cache
        self.dev = next(iter(cache.devices_usage))
        self.layers: List[int] = list(cache.devices_usage[self.dev])
        sizes = {cache.load_size[layer] for layer in self.layers}
        if len(sizes) != 1:
            raise NotImplementedError(f"layers have different cache sizes: {sorted(sizes)}")
        self.slots = sizes.pop()
        self.expert_bytes = cache.dtype.itemsize * cache.gate_shape.numel()
        self.level_bytes = 3 * len(self.layers) * self.expert_bytes
        # index[k][layer] = position of level k's slot of that layer in the cache's slot lists
        per_layer = {layer: [i for i in range(len(cache.gate_memory[self.dev]))
                             if cache.slots2layer[i] == layer] for layer in self.layers}
        self.index: List[Dict[int, int]] = [{layer: per_layer[layer][k] for layer in self.layers}
                                            for k in range(self.slots)]
        self.storage: List[Any] = [None] * self.slots  # one GPU allocation per level
        self._regroup()

    def _slot_lists(self):
        c = self.cache
        return ((c.gate_memory[self.dev], c.gate_views[self.dev], c.gate_shape),
                (c.up_memory[self.dev], c.up_views[self.dev], c.up_shape),
                (c.down_memory[self.dev], c.down_views[self.dev], c.down_shape))

    def _carve(self, k: int, storage) -> list:
        """Cut level k's allocation into one slot per layer and matrix. Returns the list entries
        to set, as (list, position, value); setting them is quick and done under the lock."""
        torch, c, size = self.torch, self.cache, self.expert_bytes
        todo = []
        for j, layer in enumerate(self.layers):
            i = self.index[k][layer]
            for m, (memory, views, shape) in enumerate(self._slot_lists()):
                part = storage[(3 * j + m) * size:(3 * j + m + 1) * size]
                todo.append((memory, i, part))
                todo.append((views, i, torch.as_tensor(part, dtype=c.dtype, device=self.dev).view(shape)))
        return todo

    def _clear(self, k: int) -> None:
        """Drop every reference to level k's memory."""
        for layer in self.layers:
            for memory, views, _ in self._slot_lists():
                memory[self.index[k][layer]] = views[self.index[k][layer]] = None
        self.storage[k] = None

    def _add_level_index(self) -> None:
        """Positions for one more level, at the end of the cache's slot lists."""
        c, idx = self.cache, {}
        for layer in self.layers:
            i = len(c.gate_memory[self.dev])
            for memory, views, _ in self._slot_lists():
                memory.append(None)
                views.append(None)
            c.slots2layer.extend([-1] * (i + 1 - len(c.slots2layer)))
            c.slots2layer[i] = layer
            idx[layer] = i
        self.index.append(idx)
        self.storage.append(None)

    def _regroup(self) -> None:
        """Replace HybriMoE's one start allocation by one per level, with the same experts in
        the same slots. The old block is freed first, so no extra memory is needed."""
        torch, c = self.torch, self.cache
        torch.cuda.synchronize()
        with _LAYER_LOCK:
            for k in range(self.slots):
                self._clear(k)
            torch.cuda.empty_cache()
            for k in range(self.slots):
                self.storage[k] = torch.UntypedStorage(self.level_bytes, device=self.dev)
                for lst, i, value in self._carve(k, self.storage[k]):
                    lst[i] = value
            with torch.cuda.stream(c.copy_stream):
                for layer in self.layers:
                    for uid, i in c.loaded_experts_idx[self.dev][layer].items():
                        c.gate_memory[self.dev][i].copy_(c.gate_storage[uid], non_blocking=True)
                        c.up_memory[self.dev][i].copy_(c.up_storage[uid], non_blocking=True)
                        c.down_memory[self.dev][i].copy_(c.down_storage[uid], non_blocking=True)
            torch.cuda.current_stream().wait_stream(c.copy_stream)  # the model waits for the reload

    def resize(self, target: int) -> None:
        if target > self.slots:
            self._grow(target)
        elif target < self.slots:
            self._shrink(target)

    def _grow(self, target: int) -> None:
        torch, c = self.torch, self.cache
        # Allocate everything first: if the GPU is full this raises and nothing has changed.
        new = [torch.UntypedStorage(self.level_bytes, device=self.dev) for _ in range(target - self.slots)]
        while len(self.index) < target:
            self._add_level_index()  # appends unused entries only; the decode thread never reads them
        todo = [self._carve(self.slots + n, st) for n, st in enumerate(new)]
        with _LAYER_LOCK:
            for n, st in enumerate(new):
                k = self.slots + n
                self.storage[k] = st
                for lst, i, value in todo[n]:
                    lst[i] = value
                for layer in self.layers:
                    c.free_memory_slots[self.dev][layer].append(self.index[k][layer])
            for layer in self.layers:
                c.load_size[layer] = target
            self.slots = target

    def _shrink(self, target: int) -> None:
        torch, c, dev = self.torch, self.cache, self.dev
        scores = c.score_aware_cache.priority_scores.tolist()  # waits for the GPU: before the lock
        with _LAYER_LOCK:
            # Loads that HybriMoE started on its own streams must finish before a slot is copied.
            cur = torch.cuda.current_stream()
            cur.wait_stream(c.copy_stream)
            cur.wait_stream(c.prefetch_stream)
            for layer in self.layers:
                loaded = c.loaded_experts_idx[dev][layer]  # expert uid -> slot position
                for uid in sorted(loaded, key=scores.__getitem__)[:max(0, len(loaded) - target)]:
                    c.unload_expert_weights(uid, dev, layer)
                keep = {self.index[k][layer] for k in range(target)}
                free = [i for i in c.free_memory_slots[dev][layer] if i in keep]
                for uid, i in list(loaded.items()):
                    if i not in keep:  # its level goes away: move it to a free slot that stays
                        j = free.pop(0)
                        for _, views, _ in self._slot_lists():
                            views[j].copy_(views[i])
                        loaded[uid] = j
                c.free_memory_slots[dev][layer] = free
                c.load_size[layer] = target
            old, self.slots = self.slots, target
            queued = torch.cuda.Event()
            queued.record()
        # Kernels queued up to here (the last layers, the copies above) may still read the old
        # slots. Free them only after the GPU has run all of that.
        _wait_event(queued)
        with _LAYER_LOCK:
            for k in range(target, old):
                self._clear(k)
        torch.cuda.empty_cache()

    def problems(self) -> List[str]:
        """Check the slot lists against each other and every loaded expert against the host
        copy of its weights. Empty list = all good. For tests; call it while nothing decodes."""
        torch, c, dev, out = self.torch, self.cache, self.dev, []
        torch.cuda.synchronize()
        for k in range(self.slots, len(self.index)):  # levels removed by a shrink
            entries = [lst[self.index[k][layer]] for layer in self.layers
                       for memory, views, _ in self._slot_lists() for lst in (memory, views)]
            if self.storage[k] is not None or any(e is not None for e in entries):
                out.append(f"level {k} is above the cache size but still holds GPU memory")
        for layer in self.layers:
            loaded, free = c.loaded_experts_idx[dev][layer], c.free_memory_slots[dev][layer]
            want = sorted(self.index[k][layer] for k in range(self.slots))
            if sorted(list(loaded.values()) + list(free)) != want:
                out.append(f"layer {layer}: loaded + free slots are not levels 0..{self.slots - 1}")
                continue
            if c.load_size[layer] != self.slots:
                out.append(f"layer {layer}: load_size {c.load_size[layer]}, expected {self.slots}")
            for uid, i in loaded.items():
                for name, host, (_, views, shape) in zip(("gate", "up", "down"),
                                                        (c.gate_storage, c.up_storage, c.down_storage),
                                                        self._slot_lists()):
                    ref = torch.as_tensor(host[uid], dtype=c.dtype, device="cpu").view(shape)
                    if not torch.equal(views[i].cpu(), ref):
                        out.append(f"layer {layer}: expert {uid} {name} in slot {i} differs from the host copy")
        return out


# --------------------------------------------------------------------------
# KV of one session
# --------------------------------------------------------------------------

class _Session:
    def __init__(self, kv: Any):
        self.kv = kv
        self.on_gpu = True
        self.host = None           # pinned, flat, room for every page of every layer
        self.pages = 0             # pages per layer that are in `host`
        self.shape = self.dtype = self.device = None  # of one layer's GPU tensor, set at offload
        self.want_gpu = True       # where the last call asked for it
        self.handle: _Job = _Job()  # Handle of that call
        self.timing = (0.0, 0.0)   # last move: seconds in the copy, seconds in the whole job


def _used_pages(kv) -> int:
    tokens = min(max(kv.past_tokens), kv.max_cache_len)
    return min(kv.max_pages, -(-tokens // kv.page_size))


# --------------------------------------------------------------------------
# GpuSide
# --------------------------------------------------------------------------

class HybrimoeGpuSide(GpuSide):
    def __init__(self, log: EventLog, cache=None, min_slots: int = 6, tool_aware: bool = False,
                 overlap_copies: bool = False, mem_budget_mb: Optional[float] = None,
                 merge_below_mb: float = 1.0, copy_chunk_mb: float = 4.0, strict_budget: bool = False):
        """Create it after the model is loaded and before the first decode.

        cache: the KExpertsCache (default: HybriMoE's singleton).
        min_slots: the model's num_experts_per_tok (6 for DeepSeek-V2-Lite).
        tool_aware, overlap_copies: the flags tool_aware_gpu and overlap_copies (module docstring).
        mem_budget_mb: pretend the GPU has only this much memory for this process. free_mem_mb is
            then at most budget - memory PyTorch has allocated, and a cache growth beyond it fails.
            For Fig. 5b and for GPUs much larger than the model (None = the real GPU).
        strict_budget: what a prefetch_kv does that would go over the budget. False (default): it
            goes ahead, because the engine cannot decode without the KV and the budget is our own
            limit, and it logs a "gpu_status" event with unit "over_budget_mib" and the MiB over as
            value, so the run's summary shows that its condition was broken. True: it fails in its
            Handle and the KV stays on the host (for tests: catches a prefetch before a shrink).
        merge_below_mb: KV layers smaller than this are copied merged (0 = never merge).
        copy_chunk_mb: KV copies are queued this much at a time (0 = everything at once)."""
        if cache is None:
            from ktransformers.operators.experts import KExpertsCache
            cache = KExpertsCache._instance
            if cache is None:
                raise RuntimeError("KExpertsCache does not exist yet: load the model first")
        missing = [a for a in _CACHE_ATTRS if not hasattr(cache, a)]
        if missing:
            raise RuntimeError(f"KExpertsCache has no {', '.join(missing)}: this HybriMoE differs "
                               "from the one src/gpu/gpu_side.py was written for (our HybriMoE fork f485e64)")
        self.log, self.cache = log, cache
        self.tool_aware, self.overlap = bool(tool_aware), bool(overlap_copies)
        self.mem_budget_mb, self.merge_below = mem_budget_mb, merge_below_mb * MIB
        self.chunk, self.strict_budget = int(copy_chunk_mb * MIB), bool(strict_budget)
        self._min, self._max = int(min_slots), int(cache.expert_num_per_layer)
        self._sessions: Dict[int, _Session] = {}
        self._call_lock = threading.Lock()  # the public calls may come from several threads
        self._counts = self._install_counters()  # [hits, lookups]: decode steps only, running totals
        self._seen, self._rate = tuple(self._counts), 0.0

        layers = next(iter(cache.devices_usage.values()))
        level_bytes = 3 * len(layers) * cache.dtype.itemsize * cache.gate_shape.numel()
        self.slot_mb = -(-level_bytes // _ROUND) * _ROUND / MIB
        self._want_slots = int(cache.load_size[layers[0]])
        self._resize_handle = _Job()
        self._pool: Optional[_SlotPool] = None
        self._worker: Optional[_Worker] = None
        self._d2h = self._h2d = None
        if self.tool_aware:
            import torch
            _install_layer_lock()
            self._pool = _SlotPool(cache)
            self._worker = _Worker(self._job_failed)
            if self.overlap:
                self._d2h, self._h2d = torch.cuda.Stream(), torch.cuda.Stream()

    @classmethod
    def from_config(cls, log: EventLog, cfg: dict, **kw) -> "HybrimoeGpuSide":
        """Reads `tool_aware_gpu` and `overlap_copies` (default false) and the optional
        `gpu_mem_budget_mb`, `gpu_copy_chunk_mb` and `gpu_strict_budget` from a run config dict."""
        flags = {}
        for name in ("tool_aware_gpu", "overlap_copies"):
            flags[name] = cfg.get(name, False)
            if not isinstance(flags[name], bool):
                raise ValueError(f"{name} must be true or false, got {flags[name]!r}")
        budget = cfg.get("gpu_mem_budget_mb")
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0):
            raise ValueError(f"gpu_mem_budget_mb must be a positive number, got {budget!r}")
        chunk = cfg.get("gpu_copy_chunk_mb")  # optional tuning knob, see copy_chunk_mb
        if chunk is not None:
            if isinstance(chunk, bool) or not isinstance(chunk, (int, float)) or chunk < 0:
                raise ValueError(f"gpu_copy_chunk_mb must be 0 or a positive number, got {chunk!r}")
            kw["copy_chunk_mb"] = chunk
        strict = cfg.get("gpu_strict_budget", False)
        if not isinstance(strict, bool):
            raise ValueError(f"gpu_strict_budget must be true or false, got {strict!r}")
        kw.setdefault("strict_budget", strict)
        return cls(log, tool_aware=flags["tool_aware_gpu"], overlap_copies=flags["overlap_copies"],
                   mem_budget_mb=budget, **kw)

    def close(self) -> None:
        """Finish the queued jobs and stop the worker thread."""
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    # ---- status -----------------------------------------------------------

    def _install_counters(self) -> list:
        """Count hits like roles/R2-gpu/notes/hit_rate.py: a lookup = one expert a MoE layer
        needs in a decode step; a hit = it is in the GPU cache when the layer starts.
        Returns the [hits, lookups] list. The cache is wrapped once: a second HybrimoeGpuSide
        on the same cache (several in one sweep process) shares the list."""
        cache = self.cache
        counts = getattr(cache, "_taco_counts", None)
        if counts is not None:
            return counts
        counts, last = [0, 0], {}
        place, calc = cache.get_expert_place, cache.calc_experts

        def get_expert_place(expert_idxs, layer_idx):
            res = place(expert_idxs, layer_idx)
            last["v"] = (len(res[0]), len(res[1]))  # cached, not cached
            return res

        def calc_experts(load_idxs, unload_idxs, org_indexes, generate, id_counts):
            hit, miss = last.pop("v", (0, 0))
            if generate:
                counts[0] += hit
                counts[1] += hit + miss
            return calc(load_idxs, unload_idxs, org_indexes, generate, id_counts)

        cache.get_expert_place, cache.calc_experts = get_expert_place, calc_experts
        cache._taco_counts = counts
        return counts

    def _memory(self):
        """(free on the GPU, allocated by PyTorch, reserved by PyTorch), in bytes."""
        import torch
        return torch.cuda.mem_get_info()[0], torch.cuda.memory_allocated(), torch.cuda.memory_reserved()

    def _free_mb(self) -> float:
        free, allocated, reserved = self._memory()
        # Memory PyTorch has freed but still holds (reserved - allocated) is free for us too.
        free_mb = (free + reserved - allocated) / MIB
        if self.mem_budget_mb is not None:
            free_mb = min(free_mb, self.mem_budget_mb - allocated / MIB)
        return max(free_mb, 0.0)

    @property
    def min_slots(self) -> int:
        return self._min

    def get_gpu_status(self) -> GpuStatus:
        hits, lookups = self._counts
        if lookups > self._seen[1]:  # no decode step since the last call: keep the last rate
            self._rate = (hits - self._seen[0]) / (lookups - self._seen[1])
        self._seen = (hits, lookups)
        slots = self._pool.slots if self._pool is not None else self._want_slots
        st = GpuStatus(free_mem_mb=self._free_mb(), cache_slots=slots, hit_rate=self._rate,
                       pending_copies=self._worker.pending if self._worker is not None else 0,
                       cache_hits=hits, cache_lookups=lookups, slot_mb=self.slot_mb)
        self.log.emit("gpu", "gpu_status", value=st.free_mem_mb, unit="MB")
        return st

    def _job_failed(self, job: _Job, error: BaseException) -> None:
        self.log.emit("gpu", "gpu_error", session=job.session)

    # ---- expert cache -----------------------------------------------------

    def resize_expert_cache(self, slots: int) -> Handle:
        if not self._min <= slots <= self._max:
            raise ValueError(f"slots={slots} outside {self._min}..{self._max}")
        with self._call_lock:
            if slots == self._want_slots:
                return self._resize_handle  # the same request again
            if not self.tool_aware:  # checked and logged, the cache keeps its size
                self.log.emit("gpu", "cache_resize_start", value=slots, unit="slots")
                self.log.emit("gpu", "cache_resize_done", value=self._want_slots, unit="slots")
                return _Job()
            self._want_slots = slots
            self._resize_handle = self._worker.submit(lambda: self._resize(slots))
            return self._resize_handle

    def _resize(self, slots: int) -> None:
        pool = self._pool
        self.log.emit("gpu", "cache_resize_start", value=slots, unit="slots")
        try:
            need_mb = (slots - pool.slots) * self.slot_mb
            if self.mem_budget_mb is not None and need_mb > self._free_mb():
                raise RuntimeError(f"{need_mb:.0f} MiB for {slots} slots is over the GPU memory budget "
                                   f"({self._free_mb():.0f} MiB free)")
            pool.resize(slots)
        finally:
            with self._call_lock:
                if self._want_slots == slots:  # no newer request: the next call compares with the truth
                    self._want_slots = pool.slots
            self.log.emit("gpu", "cache_resize_done", value=pool.slots, unit="slots")

    # ---- KV ----------------------------------------------------------------

    def register_session(self, session_id: int, kv_cache: Any) -> None:
        with self._call_lock:
            old = self._sessions.get(session_id)
            if old is not None:
                if old.kv is kv_cache:
                    return
                raise ValueError(f"session {session_id} is already registered with another KV cache")
            needs = ("key_cache", "past_tokens", "page_size", "max_pages", "max_cache_len")
            if self.tool_aware and not (getattr(kv_cache, "is_MLA", False)
                                        and all(hasattr(kv_cache, a) for a in needs)):
                raise ValueError("kv_cache must be HybriMoE's StaticCache of an MLA model (DeepSeek-V2/V3)")
            self._sessions[session_id] = _Session(kv_cache)

    def release_session(self, session_id: int) -> None:
        with self._call_lock:
            s = self._sessions.pop(session_id, None)
            if s is not None and self._worker is not None:
                # After the jobs already queued for this session: drop its pinned buffer.
                self._worker.submit(lambda: setattr(s, "host", None), session_id)

    def _move(self, session_id: int, to_gpu: bool) -> Handle:
        name = "kv_prefetch" if to_gpu else "kv_offload"
        with self._call_lock:
            s = self._sessions.get(session_id)
            if s is None:
                raise ValueError(f"session {session_id} was never registered")
            if s.want_gpu == to_gpu and s.handle.error() is None:
                return s.handle  # already there or on its way: the Handle of that call
            # (after a failed move the same call tries again)
            s.want_gpu = to_gpu
            if not self.tool_aware:  # checked and logged, the KV stays on the GPU
                self.log.emit("gpu", name + "_start", session=session_id)
                self.log.emit("gpu", name + "_done", session=session_id, value=0.0, unit="MB")
                s.handle = _Job()
            else:
                job = self._prefetch if to_gpu else self._offload
                s.handle = self._worker.submit(lambda: job(session_id, s), session_id)
            return s.handle

    def offload_kv(self, session_id: int) -> Handle:
        return self._move(session_id, to_gpu=False)

    def prefetch_kv(self, session_id: int) -> Handle:
        return self._move(session_id, to_gpu=True)

    def _host_view(self, s: _Session):
        """The first `pages` pages of every layer: one contiguous piece of the pinned buffer."""
        layers, per_page = len(s.kv.key_cache), s.shape[1:].numel()
        return s.host[:layers * s.pages * per_page].view(layers, s.pages, *s.shape[1:])

    def _copy(self, stream, pairs) -> None:
        """Copy every (dst, src) pair between host and GPU on `stream`; returns when all of it
        has arrived. At most `copy_chunk_mb` is queued at a time: this thread waits for each
        chunk before it queues the next, so the model's kernels get the GPU in between. Queued
        all at once, the copies ran before every kernel submitted after them, also on another
        stream, and the compute stood still for the whole copy (src/gpu/bench_kv_move.py)."""
        queued = 0
        for dst, src in pairs:
            d, s = dst.reshape(-1), src.reshape(-1)  # views: both sides are contiguous
            step = max(1, self.chunk // s.element_size()) if self.chunk else max(1, s.numel())
            for i in range(0, s.numel(), step):
                d[i:i + step].copy_(s[i:i + step], non_blocking=True)
                queued += min(step, s.numel() - i) * s.element_size()
                if self.chunk and queued >= self.chunk:
                    stream.synchronize()  # blocks this worker thread only
                    queued = 0
        stream.synchronize()

    def _offload(self, sid: int, s: _Session) -> None:
        import torch
        if not s.on_gpu:
            return
        self.log.emit("gpu", "kv_offload_start", session=sid)
        t_job = t_copy = t_copied = time.perf_counter()
        keys = s.kv.key_cache
        s.shape, s.dtype, s.device = keys[0].shape, keys[0].dtype, keys[0].device
        s.pages = _used_pages(s.kv)
        if s.host is None:
            s.host = torch.empty(len(keys) * s.shape.numel(), dtype=s.dtype, pin_memory=True)
        host = self._host_view(s)
        if s.pages:
            model = torch.cuda.current_stream()
            stream = self._d2h if self._d2h is not None else model
            if stream != model:
                stream.wait_stream(model)  # the model's kernels wrote the KV: read it after them
            merged, t_copy = None, time.perf_counter()
            with torch.cuda.stream(stream):
                if host[0].numel() * host.element_size() < self.merge_below:
                    merged = torch.stack([k[:s.pages] for k in keys])
                    self._copy(stream, [(host, merged)])
                else:
                    self._copy(stream, [(host[layer], k[:s.pages]) for layer, k in enumerate(keys)])
            # _copy returned, so every copy has finished: only now may the GPU tensors be freed
            t_copied = time.perf_counter()
            del merged
        for layer in range(len(keys)):
            keys[layer] = None
        s.on_gpu = False
        del keys
        torch.cuda.empty_cache()
        s.timing = (t_copied - t_copy, time.perf_counter() - t_job)
        self.log.emit("gpu", "kv_offload_done", session=sid,
                      value=host.numel() * host.element_size() / MIB, unit="MB")

    def _prefetch(self, sid: int, s: _Session) -> None:
        import torch
        if s.on_gpu:
            return
        self.log.emit("gpu", "kv_prefetch_start", session=sid)
        t_job = time.perf_counter()
        keys, host = s.kv.key_cache, self._host_view(s)
        over_mb = 0.0
        if self.mem_budget_mb is not None:
            need_mb = len(keys) * s.shape.numel() * host.element_size() / MIB  # the whole reservation
            over_mb = torch.cuda.memory_allocated() / MIB + need_mb - self.mem_budget_mb
            if over_mb > 0 and self.strict_budget:
                raise RuntimeError(f"prefetch of session {sid} needs {need_mb:.0f} MiB and would go "
                                   f"{over_mb:.0f} MiB over the GPU memory budget (shrink the cache first)")
        # Zeros like a new StaticCache. If the GPU is full this raises and the KV stays on the host.
        new = [torch.zeros(s.shape, dtype=s.dtype, device=s.device) for _ in keys]
        if over_mb > 0:  # the budget is our own limit, not the GPU's: go on, but leave a trace
            self.log.emit("gpu", "gpu_status", session=sid, value=round(over_mb, 1), unit="over_budget_mib")
        t_copy = t_copied = time.perf_counter()
        if s.pages:
            model = torch.cuda.current_stream()
            stream = self._h2d if self._h2d is not None else model
            if stream != model:
                stream.wait_stream(model)  # the zero fill above ran on the model's stream
            with torch.cuda.stream(stream):
                if host[0].numel() * host.element_size() < self.merge_below:
                    merged = torch.empty(host.shape, dtype=s.dtype, device=s.device)
                    self._copy(stream, [(merged, host)])
                    for layer, k in enumerate(new):
                        k[:s.pages].copy_(merged[layer])
                    stream.synchronize()
                else:
                    self._copy(stream, [(k[:s.pages], host[layer]) for layer, k in enumerate(new)])
            # the Handle is done only when the KV is complete on the GPU
            t_copied = time.perf_counter()
        for layer, k in enumerate(new):
            keys[layer] = k
        s.on_gpu = True
        s.timing = (t_copied - t_copy, time.perf_counter() - t_job)
        self.log.emit("gpu", "kv_prefetch_done", session=sid,
                      value=host.numel() * host.element_size() / MIB, unit="MB")
