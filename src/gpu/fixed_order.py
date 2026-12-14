"""Make HybriMoE's tokens independent of the expert cache, for mechanism checks (R2).

    from src.gpu.fixed_order import all_experts_on_gpu
    undo = all_experts_on_gpu()        # after the model is loaded
    ...                                # run A (without the mechanism) and run B (with it)
    undo()

Why. With the hybrid rule file the tokens of a prompt depend on what the GPU expert cache holds:
1. HSS sends cached experts to the GPU and some uncached ones to the CPU, and the two are
   quantized differently (Marlin 4-bit on the GPU, the GGUF's Q4_K on the CPU);
2. HybriMoE adds the expert outputs in the order "cached first, then loaded", and in bfloat16
   the order of a sum changes the last bits and, once in a while, a token.
So two runs that leave the cache in different states (a resize, another session in between,
another order of work) can give different tokens although nothing is wrong. Seen on the laptop
and on devbox (ntu-pp-final-project #41, #43): at --cache_size 16 two sessions of the same prompt
differed in 8 of 10 prompts.

What it does. Two wrappers on the KExpertsCache object, nothing in our HybriMoE fork changes:
- calc_experts: every expert of a decode step runs on the GPU, as in prefill (uncached ones are
  loaded first; HybriMoE does that itself);
- get_experts_weights: the experts are returned, and therefore added, in ascending expert id.
With both, a run with a mechanism (cache resize, KV moves, several sessions at once) must give
100% the same tokens as the same run without it. `src/gpu/check_gpu_side.py` check 4 uses this.

Speed measurements: `all_experts_on_gpu(cache, fixed_order=False)` installs only the first
wrapper. The second one changes more than the sum: HybriMoE's decode loop computes the experts in
the order get_experts_weights returns and waits for each one's copy just before it uses it, so
with "cached first" the GPU computes the cached experts while the misses are still copying. In
ascending id a miss with a low id comes first, and the GPU waits for its copy with nothing else
to do. That costs more the smaller the cache, so a speed comparison across cache sizes must not
use it (R1's review of #91). bench/sweep.py's `all_gpu` variant uses fixed_order=False; its
tokens then depend on the cache state again, which a speed sweep does not mind.

Limits.
- Only for checks and measurements: decode is slower (every miss is loaded) and it is not a
  policy of the system.
- It removes the cache-state effect, not every rounding difference: a KV written token by token
  in decode and the KV a prefill of the same tokens computes are not bit-identical, so "KV reuse"
  against "prefill everything again" can still differ (#43).
- The cache needs at least num_experts_per_tok slots, like always.
"""
from __future__ import annotations

from typing import Callable

_NAMES = ("calc_experts", "get_experts_weights")


def all_experts_on_gpu(cache=None, fixed_order: bool = True) -> Callable[[], None]:
    """Install the two wrappers on `cache` (default: HybriMoE's KExpertsCache singleton); with
    fixed_order=False only the first one, so HybriMoE's own order "cached first, then loaded"
    stays (for speed measurements, see the module docstring).
    Returns a function that removes them again. Wrappers that are already there, like the hit
    counters of HybrimoeGpuSide, keep working: they are still called. So create the GpuSide
    first; the returned function puts back what was there when this was called."""
    if cache is None:
        from ktransformers.operators.experts import KExpertsCache
        cache = KExpertsCache._instance
        if cache is None:
            raise RuntimeError("KExpertsCache does not exist yet: load the model first")
    if getattr(cache, "_taco_fixed_order", False):
        raise RuntimeError("all_experts_on_gpu is already installed on this cache")
    names = _NAMES if fixed_order else _NAMES[:1]
    before = {name: vars(cache).get(name) for name in names}  # None = the class's own method
    calc, get = cache.calc_experts, cache.get_experts_weights

    def calc_experts(load_idxs, unload_idxs, org_indexes, generate, id_counts):
        calc(load_idxs, unload_idxs, org_indexes, generate, id_counts)  # for the counters only
        return [], load_idxs + unload_idxs, org_indexes

    def get_experts_weights(expert_idxs, layer_idx, loading_lock, prefill=False):
        weights, order = get(expert_idxs, layer_idx, loading_lock, prefill)
        return weights, sorted(order)

    cache.calc_experts = calc_experts
    if fixed_order:
        cache.get_experts_weights = get_experts_weights
    cache._taco_fixed_order = True

    def undo() -> None:
        for name, old in before.items():
            if old is None:
                delattr(cache, name)
            else:
                setattr(cache, name, old)
        cache._taco_fixed_order = False

    return undo
