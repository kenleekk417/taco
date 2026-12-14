"""The whole decode step as one CUDA graph per session, in the driver (R3, --full_graph).

What runs in the graph: embedding output -> every decoder layer (attention, norms, gate, shared
expert, and every routed expert on the CPU through ktransformers' capture branch, which hands the
CPU experts their input on the CUDA stream: src/gpu/full_graph.py) -> logits. A decode token then
costs one graph replay instead of ~5,200 kernel launches from Python. Sampling stays outside.

One graph per session, not one per turn. A graph holds the addresses of the session's KV cache
(StaticCache.key_cache, one tensor per layer) and of its own input buffers. Decode attention reads
the position from a GPU tensor (position_ids + 1 in the Triton kernel, cache_position for the KV
write), so the same graph is right for every later token and every later turn of that session.
A session gets its graph at its first decode step after the first one (the first one runs eagerly,
as in ktransformers' own runner), and keeps it. If the KV tensors were replaced since (the GPU
side's offload and prefetch allocate new ones), the address check fails and the step is captured
again, so a stale graph is never replayed. Capturing per turn would also be correct but repeats a
full Python forward pass every turn for nothing.

A capture that fails turns graphs off for the rest of the run (the step runs eagerly); `stats`
counts replays, captures and failures, and the engine logs them per turn.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class Stats:
    def __init__(self) -> None:
        self.replays = self.captures = self.eager = 0
        self.failures = 0
        self.capture_s = 0.0

    def take(self) -> Dict[str, float]:
        out = dict(graph_replays=self.replays, graph_captures=self.captures, graph_eager=self.eager,
                   graph_failures=self.failures, graph_capture_s=round(self.capture_s, 4))
        self.replays = self.captures = self.eager = 0
        self.capture_s = 0.0
        return out


class _Graph:
    def __init__(self, graph, emb, cpos, logits, ptr):
        self.graph, self.emb, self.cpos, self.logits, self.ptr = graph, emb, cpos, logits, ptr


def kv_ptr(cache) -> int:
    """Address of the session's first KV tensor: changes when the GPU side replaces the KV."""
    return cache.key_cache[0].data_ptr()


class StepGraphs:
    """`forward(emb, position_ids, cache_position, cache)` runs the model eagerly and returns logits;
    `new_graph()`, `capture(graph)` (a context manager), `sync()` and `clock()` are torch's unless a
    test passes stand-ins."""

    def __init__(self, forward: Callable, new_graph: Callable, capture: Callable, sync: Callable,
                 clock: Callable[[], float], log: Callable[[str], None] = lambda m: None):
        self.forward, self.new_graph, self.capture, self.sync, self.clock = forward, new_graph, capture, sync, clock
        self.log = log
        self.graphs: Dict[int, _Graph] = {}
        self.seen: set = set()           # sessions (caches) that already ran their eager first step
        self.off = False
        self.stats = Stats()

    def step(self, cache, emb, cache_position) -> Any:
        key = id(cache)
        g = self.graphs.get(key)
        if g is not None and g.ptr == kv_ptr(cache):
            g.emb.copy_(emb)
            g.cpos.copy_(cache_position)
            g.graph.replay()
            self.stats.replays += 1
            return g.logits
        if self.off or key not in self.seen:
            self.seen.add(key)
            self.stats.eager += 1
            return self.forward(emb, cache_position.unsqueeze(0), cache_position, cache)
        return self._capture_and_run(key, cache, emb, cache_position)

    def _capture_and_run(self, key, cache, emb, cache_position):
        t0 = self.clock()
        emb_buf, cpos_buf = emb.clone(), cache_position.clone()
        pos_buf = cpos_buf.unsqueeze(0)                 # a view: position_ids follow cache_position
        graph = self.new_graph()
        try:
            self.sync()
            with self.capture(graph):
                logits = self.forward(emb_buf, pos_buf, cpos_buf, cache)
            self.sync()
        except Exception as e:                          # noqa: BLE001  (any capture error: run eagerly)
            self.off = True
            self.stats.failures += 1
            self.graphs.pop(key, None)
            self.log(f"whole-step graph capture failed, eager from now on: {type(e).__name__}: {e}")
            self.stats.eager += 1
            return self.forward(emb, cache_position.unsqueeze(0), cache_position, cache)
        self.graphs[key] = g = _Graph(graph, emb_buf, cpos_buf, logits, kv_ptr(cache))
        self.stats.captures += 1
        self.stats.capture_s += self.clock() - t0
        g.graph.replay()                                # a capture computes nothing: run this step
        self.stats.replays += 1
        return g.logits

    def drop(self, cache) -> None:
        """Forget a session's graph (its cache is gone)."""
        self.graphs.pop(id(cache), None)
        self.seen.discard(id(cache))


def torch_step_graphs(torch, model, log=lambda m: None) -> StepGraphs:
    """StepGraphs on the real model; installs src/gpu/full_graph.py's patches first."""
    import contextlib
    import time

    from src.gpu.full_graph import install
    install()
    stream = torch.cuda.Stream()

    def forward(emb, position_ids, cache_position, cache):
        return model(inputs_embeds=emb, position_ids=position_ids, cache_position=cache_position,
                     past_key_values=cache, return_dict=False, use_cache=True)[0]

    @contextlib.contextmanager
    def capture(graph):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, stream=stream):
            yield
        torch.cuda.current_stream().wait_stream(stream)

    return StepGraphs(forward, torch.cuda.CUDAGraph, capture, torch.cuda.synchronize, time.perf_counter, log)
