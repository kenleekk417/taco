"""Switch HybriMoE's decode split to "no CPU experts" while a tool runs (R3, #85).

    from src.scheduler.hss_switch import CpuExpertSwitch
    switch = CpuExpertSwitch(KExpertsCache._instance)   # after the model and the GpuSide exist
    switch.set_off(True)      # from now on, every decode expert runs on the GPU
    switch.set_off(False)     # HSS decides again
    switch.undo()

Why. HybriMoE's HSS sends one decode expert per layer to the CPU even when all six are cached
(fixed costs: GPU 0.5 each, CPU 1 each plus 0.79 once; the 4th expert goes to the CPU, so
16.7% at 64 slots, (1 + p0) / 6 in general, #85). A memory-bandwidth tool makes that CPU expert
2.5 times slower even on separate cores (run 1, 16_svp), and the whole layer waits for it.
While such a tool runs, ToolAwarePolicy can turn the CPU share off; the cache growth of the GPU
side then makes the extra GPU experts cheaper (fewer loads).

How. One wrapper on KExpertsCache.calc_experts, nothing in our HybriMoE fork changes. It always
calls the method it replaces (HSS, and the hit counters of HybrimoeGpuSide, which must be
installed first), and when `off` it returns every expert of a decode step for the GPU, as
HybriMoE itself does in prefill (uncached ones are loaded first). Unlike src/gpu/fixed_order.py
it keeps HybriMoE's summation order: this is the measured system, not a check. Prefill is never
changed.

Thread safety: the decode thread reads `off`, a plain bool, once per MoE layer; the scheduler
sets it from another thread. A change takes effect from the next MoE layer.

`counts` = [CPU experts, GPU experts] over all decode layer-steps since install, as sent;
`tool_counts` the same for the layer-steps while `in_tool` is set (the scheduler sets it while any
session runs a tool, in every mode), so a run shows the CPU share inside and outside tools. In
`hss` mode the switch is only a counter: `off` stays False.
"""
from __future__ import annotations

from typing import List


class CpuExpertSwitch:
    def __init__(self, cache=None):
        if cache is None:
            from ktransformers.operators.experts import KExpertsCache
            cache = KExpertsCache._instance
            if cache is None:
                raise RuntimeError("KExpertsCache does not exist yet: load the model first")
        if getattr(cache, "_taco_cpu_switch", False):
            raise RuntimeError("a CpuExpertSwitch is already installed on this cache")
        self.cache = cache
        self.off = False
        self.in_tool = False
        self.counts: List[int] = [0, 0]
        self.tool_counts: List[int] = [0, 0]
        self._before = vars(cache).get("calc_experts")      # None = the class's own method
        calc = cache.calc_experts

        def calc_experts(load_idxs, unload_idxs, org_indexes, generate, id_counts):
            res = calc(load_idxs, unload_idxs, org_indexes, generate, id_counts)
            if generate and self.off:
                res = ([], load_idxs + unload_idxs, org_indexes)
            if generate:
                self.counts[0] += len(res[0])
                self.counts[1] += len(res[1])
                if self.in_tool:
                    self.tool_counts[0] += len(res[0])
                    self.tool_counts[1] += len(res[1])
            return res

        cache.calc_experts = calc_experts
        cache._taco_cpu_switch = True

    def set_off(self, off: bool) -> None:
        self.off = bool(off)

    def set_in_tool(self, in_tool: bool) -> None:
        self.in_tool = bool(in_tool)

    def undo(self) -> None:
        if self._before is None:
            if "calc_experts" in vars(self.cache):
                delattr(self.cache, "calc_experts")
        else:
            self.cache.calc_experts = self._before
        self.cache._taco_cpu_switch = False
        self.off = self.in_tool = False
