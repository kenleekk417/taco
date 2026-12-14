#!/usr/bin/env python
"""Fit the thread-aware CPU cost model from the thread-scaling CSV (R1 to R3, issue #7).

HybriMoE's HSS (experts.py line 1136) charges, per CPU expert,
    model_cpu_time(token_num) -> (coef_ms * token_num, intercept_ms)
and adds the intercept once per layer. Today coef = 1 ms and intercept = 0.79 ms, fixed,
assuming a dedicated CPU. We measure layer time T(k experts, t tokens, p threads) and fit, for each p,
    T = c(p) * k * t + b(p)
so c(p) is the cost of one token on one expert and b(p) the per-layer overhead.

Usage:
  python src/cpu/fit_cost_model.py results/<date>_r1_thread_scaling.csv > src/cpu/cost_table.json
"""
import csv
import json
import sys
from collections import defaultdict
from statistics import median


def fit_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, 0.0
    c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b = my - c * mx
    ss_res = sum((y - (c * x + b)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys) or 1e-12
    return c, b, 1 - ss_res / ss_tot


def main(path):
    # median over runs for each (threads, experts, tokens)
    cells = defaultdict(list)
    meta = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("mode", "layer") != "layer":
                continue
            key = (int(r["compute_threads"]), int(r["experts"]), int(r["tokens"]))
            cells[key].append(float(r["us_per_layer"]) / 1000.0)  # ms
            meta.setdefault("host", r.get("host"))
    by_threads = defaultdict(list)
    for (p, k, t), vals in cells.items():
        by_threads[p].append((k * t, median(vals), len(vals)))
    table = {}
    for p in sorted(by_threads):
        pts = sorted(by_threads[p])
        c, b, r2 = fit_line([x for x, _, _ in pts], [y for _, y, _ in pts])
        table[str(p)] = {"coef_ms_per_expert_token": round(c, 4), "intercept_ms": round(max(b, 0.0), 4),
                         "r2": round(r2, 3), "points": len(pts)}
    json.dump({"source": path, "host": meta.get("host"), "model": "T_ms = coef * experts * tokens + intercept",
               "by_compute_threads": table}, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main(sys.argv[1])
