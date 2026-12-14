"""CUDA graphs for everything outside the MoE, HybriMoE's split (HSS) kept (R3, bench/tool_slowdown.py
--layer_graphs).

ktransformers' --use_cuda_graph captures the whole decode step, which only works with every routed
expert on the CPU (scripts/setup_hybrimoe.md item 12): HSS and the expert cache decide per token and
layer which experts run where and which are loaded, so they cannot be captured. Here each decoder
layer is cut in two for a decode step (one token):

    graphed  input_layernorm -> self_attn (MLA, KV cache write) -> + residual -> post_attention_layernorm
             (the whole layer when its mlp is not an MoE: DeepSeek-V2-Lite's layer 0 is dense)
    eager    the MoE: gate, HSS, expert loads, CPU and GPU experts, + residual

so a decode token replays one graph per layer instead of launching the ~190 attention and norm
kernels of each layer from Python, and the MoE runs exactly as today. Prefill is never changed.

How a layer gets its graph. At its first decode step on a KV cache, the layer runs eagerly (the
real output), then the same inputs are captured into a graph (capture runs no kernel, so the KV
cache is not written twice). Later steps copy hidden_states, position_ids, cache_position and the
attention mask into the graph's input buffers and replay it. The graph holds the KV cache's
addresses, so a new cache (every generate() call makes a new StaticCache) means a new capture;
the driver's KV offload, which replaces the cache tensors, is not supported (tool_slowdown only).

StaticCache.update also counts tokens in Python (past_tokens); a replay does not run Python, so
the count is advanced by hand after each replay, and restored after a capture.

A layer whose capture fails runs eagerly from then on; `stats` counts replays, eager decode
steps, captures and failures, so a run shows whether the graphs were really used.
"""
from __future__ import annotations

import contextlib
import sys
import time
from typing import Callable, Dict, List, Optional


class Stats:
    def __init__(self) -> None:
        self.replays = 0          # decode layer-steps run from a graph
        self.eager = 0            # decode layer-steps run eagerly (first step on a cache, failures)
        self.captures = 0
        self.capture_s = 0.0      # time spent capturing (inside the decode timer: subtract it)
        self.failures: List[str] = []

    def reset(self) -> None:
        self.replays = self.eager = self.captures = 0
        self.capture_s = 0.0

    def summary(self) -> Dict[str, object]:
        return dict(graph_replays=self.replays, graph_eager=self.eager, graph_captures=self.captures,
                    graph_failures=len(self.failures), graph_capture_s=round(self.capture_s, 4))


def _is_moe(mlp) -> bool:
    return "MoE" in type(mlp).__name__


class LayerGraph:
    """The decode-step graph of one decoder layer. `new_graph()` and `capture(graph)` are torch's
    (torch.cuda.CUDAGraph and torch.cuda.graph) unless a test passes others."""

    def __init__(self, layer, idx: int, stats: Stats, new_graph: Callable, capture: Callable):
        self.layer, self.idx, self.stats = layer, idx, stats
        self.new_graph, self.capture = new_graph, capture
        self.orig = layer.forward
        self._own = vars(layer).get("forward")     # an instance forward someone else installed
        self.whole = not _is_moe(layer.mlp)
        self.key = None
        self.graph = None
        self.inp: Dict[str, object] = {}
        self.out = None
        self.disabled = False
        layer.forward = self.forward

    def undo(self) -> None:
        if self._own is not None:
            self.layer.forward = self._own
        else:
            del self.layer.forward                  # back to the class's own method
        self.graph = None

    def _part(self, h, mask, pos, cpos, pkv):
        """What the graph holds: the layer up to the MoE input (or the whole layer)."""
        L = self.layer
        residual = h
        x = L.input_layernorm(h)
        a = L.self_attn(hidden_states=x, attention_mask=mask, position_ids=pos, past_key_value=pkv,
                        output_attentions=False, use_cache=True, cache_position=cpos)[0]
        h = residual + a
        if self.whole:
            return h + L.mlp(L.post_attention_layernorm(h)), h
        return h, L.post_attention_layernorm(h)

    def _cache_key(self, pkv, mask):
        try:
            ptr = pkv.key_cache[self.idx].data_ptr()
        except (AttributeError, IndexError, TypeError):
            ptr = None
        return (id(pkv), ptr, None if mask is None else tuple(mask.shape))

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, **kwargs):
        eager = (self.disabled or kwargs or output_attentions or past_key_value is None
                 or position_ids is None or cache_position is None or hidden_states.dim() != 3
                 or hidden_states.shape[1] != 1)
        if eager:
            if hidden_states.dim() == 3 and hidden_states.shape[1] == 1:
                self.stats.eager += 1
            return self.orig(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                             past_key_value=past_key_value, output_attentions=output_attentions,
                             use_cache=use_cache, cache_position=cache_position, **kwargs)
        key = self._cache_key(past_key_value, attention_mask)
        if self.graph is None or key != self.key:
            out = self.orig(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_value=past_key_value, output_attentions=False, use_cache=use_cache,
                            cache_position=cache_position)
            self.stats.eager += 1
            self._capture(hidden_states, attention_mask, position_ids, cache_position, past_key_value, key)
            return out
        inp = self.inp
        inp["h"].copy_(hidden_states)
        inp["pos"].copy_(position_ids)
        inp["cpos"].copy_(cache_position)
        if inp["mask"] is not None:
            inp["mask"].copy_(attention_mask)
        self.graph.replay()
        past_key_value.past_tokens[self.idx] += cache_position.numel()     # what update() counts
        self.stats.replays += 1
        first, second = self.out
        if self.whole:
            h = first.clone()                       # the graph's buffer is overwritten next step
        else:
            h = first + self.layer.mlp(second)      # the MoE, eagerly (HSS, cache, CPU experts)
        return (h, past_key_value) if use_cache else (h,)

    def _capture(self, h, mask, pos, cpos, pkv, key) -> None:
        self.graph, self.out, self.key = None, None, None
        inp = dict(h=h.clone(), pos=pos.clone(), cpos=cpos.clone(),
                   mask=None if mask is None else mask.clone())
        saved = list(pkv.past_tokens) if hasattr(pkv, "past_tokens") else None
        g = self.new_graph()
        t0 = time.perf_counter()
        try:
            with self.capture(g):
                out = self._part(inp["h"], inp["mask"], inp["pos"], inp["cpos"], pkv)
        except Exception as e:                      # this layer stays eager
            self.disabled = True
            msg = f"layer {self.idx}: {type(e).__name__}: {e}"
            self.stats.failures.append(msg)
            print(f"[layer_graphs] capture failed, eager from now on: {msg}", file=sys.stderr)
            return
        finally:
            self.stats.capture_s += time.perf_counter() - t0
            if saved is not None:
                pkv.past_tokens[:] = saved          # capture ran update()'s Python once
        if hasattr(g, "record"):                    # tests' stand-in for a graph (no GPU)
            g.record(lambda: self._part(inp["h"], inp["mask"], inp["pos"], inp["cpos"], pkv), out, pkv)
        self.graph, self.inp, self.out, self.key = g, inp, out, key
        self.stats.captures += 1


class LayerGraphs:
    def __init__(self, model, new_graph: Optional[Callable] = None, capture: Optional[Callable] = None):
        if new_graph is None or capture is None:
            import torch
            new_graph = new_graph or torch.cuda.CUDAGraph
            capture = capture or cuda_capture
        self.stats = Stats()
        layers = model.model.layers
        self.layers = [LayerGraph(layer, i, self.stats, new_graph, capture) for i, layer in enumerate(layers)]

    def undo(self) -> None:
        for lg in self.layers:
            lg.undo()



@contextlib.contextmanager
def cuda_capture(graph):
    """torch.cuda.graph without its gc.collect() and empty_cache(): 27 captures per generate() call
    would otherwise add seconds to the decode time. Captured on a side stream, as torch.cuda.graph
    does; thread_local, so the expert threads' work on other threads does not break the capture."""
    import torch
    cur = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            yield graph
        finally:
            graph.capture_end()
    cur.wait_stream(side)
