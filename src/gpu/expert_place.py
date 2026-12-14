"""Every decode expert on one side (R3): HybriMoE's split (HSS) replaced per decode step.

`cpu` is KTransformers' placement (every routed expert on the CPU, the GPU only for attention, norms
and the shared expert); `gpu` is what src/scheduler/hss_switch.py does while a tool runs. Prefill
is unchanged. Used by bench/tool_slowdown.py --experts (one session) and the driver's --experts
(the 4-session setting), so both measure the same thing.
"""
from __future__ import annotations

from typing import Callable, Optional


def place_all(mode: str, load_idxs: list, unload_idxs: list, org_indexes):
    """HSS's (cpu, gpu, order) answer for one decode step replaced by every expert of the step on
    one side (load_idxs = the cached experts, unload_idxs = the others, as HSS gets them)."""
    if mode not in ("cpu", "gpu"):
        raise ValueError(f"mode must be cpu or gpu, got {mode!r}")
    every = list(load_idxs) + list(unload_idxs)
    return (every, [], org_indexes) if mode == "cpu" else ([], every, org_indexes)


def install(cache, mode: str, on_place: Optional[Callable[[tuple, tuple], None]] = None) -> Callable[[], None]:
    """Wrap `cache.calc_experts` (HybriMoE's KExpertsCache) so decode steps use place_all(mode).
    `on_place(old, new)` sees HSS's answer and the one sent. Returns undo()."""
    place_all(mode, [], [], [])                       # check the mode before touching the cache
    before = vars(cache).get("calc_experts")          # None = the class's own method
    calc = cache.calc_experts

    def calc_experts(load_idxs, unload_idxs, org_indexes, generate, id_counts):
        res = calc(load_idxs, unload_idxs, org_indexes, generate, id_counts)
        if not generate:
            return res
        new = place_all(mode, load_idxs, unload_idxs, org_indexes)
        if on_place is not None:
            on_place(res, new)
        return new

    cache.calc_experts = calc_experts

    def undo() -> None:
        if before is None:
            if "calc_experts" in vars(cache):
                delattr(cache, "calc_experts")
        else:
            cache.calc_experts = before
    return undo


class PrefillSplit:
    """--prefill_split (R3, after #186): where HSS puts a prefill's experts. Prefill is never replaced
    by install(), but with every decode expert on the CPU the GPU cache is only filled by prefill, so
    a prefill may find fewer experts cached. Per prefill step and MoE layer, `calc_experts(generate=False)`
    gets the routed experts split into cached (load_idxs) and not cached (unload_idxs), and answers
    (cpu, gpu, order). take() returns the sums since the last call, for turn_stats:
    pf_cached / pf_uncached (routed experts found in the GPU cache or not) and pf_cpu / pf_gpu (where
    HSS ran them)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.cached = self.uncached = self.cpu = self.gpu = 0

    def take(self) -> dict:
        out = dict(pf_cached=float(self.cached), pf_uncached=float(self.uncached),
                   pf_cpu=float(self.cpu), pf_gpu=float(self.gpu))
        self.reset()
        return out


def install_prefill_split(cache) -> PrefillSplit:
    """Wrap `cache.calc_experts` (outermost: install it after install()) to count prefill splits."""
    split = PrefillSplit()
    calc = cache.calc_experts

    def calc_experts(load_idxs, unload_idxs, org_indexes, generate, id_counts):
        res = calc(load_idxs, unload_idxs, org_indexes, generate, id_counts)
        if not generate:
            split.cached += len(load_idxs)
            split.uncached += len(unload_idxs)
            split.cpu += len(res[0])
            split.gpu += len(res[1])
        return res

    cache.calc_experts = calc_experts
    return split
