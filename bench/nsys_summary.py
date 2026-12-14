#!/usr/bin/env python
"""Summarize an Nsight Systems capture from its CSV traces, so the repo holds the whole picture (R3).

    python bench/nsys_summary.py <prefix>        # reads <prefix>_cuda_gpu_trace.csv[.gz] and
                                                 # <prefix>_nvtx_pushpop_trace.csv[.gz] (nsys stats)

Writes <prefix>_ranges.csv: one row per NVTX range (and `all`, the whole capture):
    wall_s            the range's length
    kernel_busy_s     time at least one kernel runs (union of kernel intervals)
    gpu_busy_frac     kernel_busy_s / wall_s: under 1 means the GPU waits for the host
    copy_s            time at least one memcpy runs (union); copy_h2d_s / copy_d2h_s per direction
    copy_overlap_s    copy time during which a kernel also runs (copies hidden behind compute)
    kernels, copies   counts; kernel_s_sum: summed kernel durations (over streams)
and <prefix>_top_kernels.csv: per range, the 15 kernels with the most total time (calls, total,
mean, p50, p99 in us). Column names of nsys CSVs changed between versions; they are matched loosely.
"""
from __future__ import annotations

import csv
import gzip
import io
import os
import statistics
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


def open_csv(path: str):
    for p in (path, path + ".gz"):
        if os.path.exists(p):
            raw = gzip.open(p, "rt", newline="") if p.endswith(".gz") else open(p, newline="")
            text = raw.read()
            raw.close()
            # nsys may print a title line before the header
            lines = text.splitlines()
            for i, line in enumerate(lines):
                if "Start" in line and ("Duration" in line or "End" in line):
                    return list(csv.DictReader(io.StringIO("\n".join(lines[i:]))))
            return []
    return None


def col(row: dict, *keys) -> Optional[str]:
    for k in row:
        kl = k.lower()
        if any(kl.startswith(x.lower()) for x in keys):
            return k
    return None


def union(iv: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def length(iv) -> float:
    return sum(b - a for a, b in iv)


def clip(iv, lo, hi):
    return [(max(a, lo), min(b, hi)) for a, b in iv if b > lo and a < hi]


def intersect(x, y) -> float:
    i = j = 0
    tot = 0.0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if b > a:
            tot += b - a
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return tot


def load_gpu(rows: List[dict]):
    """(kernels, copies) as lists of (start_s, end_s, name, kind); kind for copies is h2d/d2h/other."""
    if not rows:
        return [], []
    r0 = rows[0]
    ks, kd, kn = col(r0, "Start"), col(r0, "Duration"), col(r0, "Name")
    if not (ks and kd and kn):
        raise SystemExit(f"gpu trace: no Start/Duration/Name columns in {list(r0)}")
    kernels, copies = [], []
    for r in rows:
        try:
            s, d = float(r[ks]) / 1e9, float(r[kd]) / 1e9
        except (TypeError, ValueError):
            continue
        name = r[kn] or ""
        low = name.lower()
        if "memcpy" in low or "memset" in low:
            kind = "h2d" if ("htod" in low or "host-to-device" in low) else (
                "d2h" if ("dtoh" in low or "device-to-host" in low) else "other")
            copies.append((s, s + d, name, kind))
        else:
            kernels.append((s, s + d, name, "kernel"))
    return kernels, copies


def load_ranges(rows: Optional[List[dict]]) -> List[Tuple[str, float, float]]:
    if not rows:
        return []
    r0 = rows[0]
    s, e, n = col(r0, "Start"), col(r0, "End"), col(r0, "Name")
    out = []
    for r in rows:
        try:
            out.append((r[n], float(r[s]) / 1e9, float(r[e]) / 1e9))
        except (TypeError, ValueError, KeyError):
            continue
    return out


def summarize(kernels, copies, ranges):
    if kernels or copies:
        t0 = min(x[0] for x in kernels + copies)
        t1 = max(x[1] for x in kernels + copies)
    else:
        t0 = t1 = 0.0
    rows, tops = [], []
    for name, lo, hi in [("all", t0, t1)] + list(ranges):
        k = [x for x in kernels if x[1] > lo and x[0] < hi]
        c = [x for x in copies if x[1] > lo and x[0] < hi]
        ku = union(clip([(a, b) for a, b, _, _ in k], lo, hi))
        cu = union(clip([(a, b) for a, b, _, _ in c], lo, hi))
        wall = hi - lo
        rows.append(dict(range=name, wall_s=round(wall, 4), kernel_busy_s=round(length(ku), 4),
                         gpu_busy_frac=round(length(ku) / wall, 4) if wall > 0 else "",
                         kernel_s_sum=round(sum(min(b, hi) - max(a, lo) for a, b, _, _ in k), 4),
                         kernels=len(k), copies=len(c), copy_s=round(length(cu), 4),
                         copy_h2d_s=round(length(union(clip([(a, b) for a, b, _, t in c if t == "h2d"], lo, hi))), 4),
                         copy_d2h_s=round(length(union(clip([(a, b) for a, b, _, t in c if t == "d2h"], lo, hi))), 4),
                         copy_overlap_s=round(intersect(ku, cu), 4)))
        by = defaultdict(list)
        for a, b, n, _ in k:
            by[n].append((b - a) * 1e6)
        for n, xs in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:15]:
            s = sorted(xs)
            tops.append(dict(range=name, kernel=n[:160], calls=len(xs), total_ms=round(sum(xs) / 1e3, 3),
                             mean_us=round(statistics.fmean(xs), 2), p50_us=round(s[len(s) // 2], 2),
                             p99_us=round(s[min(len(s) - 1, int(0.99 * (len(s) - 1) + 0.5))], 2)))
    return rows, tops


def write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    prefix = argv[0]
    gpu = open_csv(prefix + "_cuda_gpu_trace.csv")
    if gpu is None:
        gpu = open_csv(prefix + "_gputrace.csv")
    if gpu is None:
        print(f"no GPU trace CSV for {prefix}", file=sys.stderr)
        return 1
    nv = open_csv(prefix + "_nvtx_pushpop_trace.csv")
    if nv is None:
        nv = open_csv(prefix + "_nvtxpptrace.csv")
    kernels, copies = load_gpu(gpu)
    rows, tops = summarize(kernels, copies, load_ranges(nv))
    write(prefix + "_ranges.csv", rows)
    write(prefix + "_top_kernels.csv", tops)
    for r in rows:
        print(", ".join(f"{k}={v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
