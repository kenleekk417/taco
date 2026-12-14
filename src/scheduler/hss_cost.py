"""Thread-aware CPU cost for HybriMoE's expert split (HSS), installed from outside.
Written by R1 (`backup/r1-scheduler`, suggestion 1 in #58).

HybriMoE's KExpertsCache.HSS splits each layer's experts between CPU and GPU with
model_cpu_time(token_num) = (1 * token_num, 0.79), a constant that assumes the CPU is free. When
the scheduler gives cores to a tool, the CPU is slower, but HSS keeps sending it the same work.

    from src.scheduler.hss_cost import install_thread_aware_cost
    undo = install_thread_aware_cost(cache, cpu_side, CpuCostModel.load("src/cpu/cost_table.json"))

With every thread in use the result is exactly HybriMoE's (so outputs and the golden test do not
change with the policy off). With fewer threads, HybriMoE's coefficient and intercept are scaled
by the measured slowdown cost(threads) / cost(max_threads) from R1's thread-scaling table, so HSS
moves work to the GPU as the CPU shrinks. cpu.current_threads() is a cached int, cheap enough for
every MoE layer. Nothing in our HybriMoE fork changes.
"""
from __future__ import annotations

from typing import Callable


def install_thread_aware_cost(cache, cpu, model, max_threads: int = None) -> Callable[[], None]:
    """Replace cache.model_cpu_time on this instance; returns a function that puts it back."""
    orig = cache.model_cpu_time
    full = max_threads or cpu.get_cpu_status().max_threads
    c_full, i_full = model.cpu_time(1, full)

    def model_cpu_time(token_num):
        t, i = orig(token_num)
        n = cpu.current_threads()
        if n >= full:
            return t, i
        c, ic = model.cpu_time(1, n)
        return t * (c / c_full), i * (ic / i_full if i_full > 0 else 1.0)

    cache.model_cpu_time = model_cpu_time

    def undo() -> None:
        if cache.__dict__.get("model_cpu_time") is model_cpu_time:
            del cache.model_cpu_time
    return undo
