"""Thread-aware CPU cost model for HybriMoE's HSS (R1 hands this to R3, issue #7).

Drop-in for KExpertsCache.model_cpu_time(token_num), which returns (time_ms, intercept_ms).
The difference: the result depends on how many expert threads the CPU side currently has
(CpuStatus from get_cpu_status()), instead of assuming a dedicated CPU.

    from src.cpu.cost_model import CpuCostModel
    model = CpuCostModel.load("src/cpu/cost_table.json")
    t, intercept = model.cpu_time(token_num=1, threads=cpu_side.get_cpu_status().active_threads)

cost_table.json is produced by fit_cost_model.py from a thread-scaling run on devbox.
Between measured thread counts the values are interpolated linearly; outside they are clamped.
"""
import json
from bisect import bisect_left


class CpuCostModel:
    def __init__(self, table):
        rows = sorted((int(p), v["coef_ms_per_expert_token"], v["intercept_ms"]) for p, v in table.items())
        if not rows:
            raise ValueError("empty cost table")
        self.threads = [r[0] for r in rows]
        self.coef = [r[1] for r in rows]
        self.intercept = [r[2] for r in rows]

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["by_compute_threads"])

    def _interp(self, values, threads):
        if threads <= self.threads[0]:
            return values[0]
        if threads >= self.threads[-1]:
            return values[-1]
        i = bisect_left(self.threads, threads)
        p0, p1 = self.threads[i - 1], self.threads[i]
        w = (threads - p0) / (p1 - p0)
        return values[i - 1] * (1 - w) + values[i] * w

    def cpu_time(self, token_num, threads):
        """(time_ms, intercept_ms) for one expert with token_num tokens, like HybriMoE's model_cpu_time."""
        if threads < 1:
            raise ValueError("threads must be >= 1")
        return self._interp(self.coef, threads) * token_num, self._interp(self.intercept, threads)
