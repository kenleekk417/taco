#!/usr/bin/env python
"""Decode under Nsight Systems, one NVTX range per condition (R3): none, a memory-bound tool, a build.

    nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \\
        -o $RAW/decode python bench/nsys_decode.py --build-dir $T/c_build   (a copy outside $JOB_DIR)
    (bench/nsys_decode.sh does this and writes the `nsys stats` CSVs next to the report)

The model loads outside the capture: profiling starts (cudaProfilerStart) only after the load and a
warm-up generation, and stops after the last condition, so the report holds about `decode_tokens`
steps per condition and nothing else. Each condition is one generation of `--tokens` tokens (128:
about 25 s on R5's server) in an NVTX range named after it, with its tool started `--tool-warmup-s`
before and stopped after:
    none       no tool
    vm4        stress-ng --vm 4 (memory-bound), on this process's CPUs as HybriMoE today
    build_j10  build_c's make -j10 in a loop, on the same CPUs
What it answers (with nsys stats): GPU time against wall time per range (is decode host-bound),
whether kernels or copies get slower with a tool, and the time per expert kernel on the GPU.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
sys.path.insert(0, str(REPO / "scripts"))

PROMPT = ("Explain in detail how a CPU cache hierarchy works: L1, L2, L3, cache lines, associativity, "
          "replacement and write policies, with a worked example for each.")
TOOLS = {
    "none": None,
    "vm4": "stress-ng --vm 4 --vm-bytes 1G --timeout 3600s",
    "build_j10": "while :; do make -s -C {build_dir} clean >/dev/null 2>&1; make -s -C {build_dir} -j 10 >/dev/null 2>&1; done",
}


def conditions(names, build_dir):
    out = []
    for n in names:
        if n not in TOOLS:
            raise SystemExit(f"unknown condition {n!r} ({', '.join(TOOLS)})")
        cmd = TOOLS[n]
        if cmd and "{build_dir}" in cmd:
            if not build_dir:
                raise SystemExit(f"{n} needs --build-dir (a copy of bench/toy_repos/c_build)")
            cmd = cmd.format(build_dir=build_dir)
        out.append((n, cmd))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--conditions", default="none,vm4,build_j10")
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--cache-size", type=int, default=16)
    ap.add_argument("--cpu-infer", type=int, default=8)
    ap.add_argument("--tool-warmup-s", type=float, default=3.0)
    a = ap.parse_args(argv)
    conds = conditions([c for c in a.conditions.split(",") if c], a.build_dir)
    import torch
    import tool_slowdown as ts
    cfg = dict(cache_size=a.cache_size, prefetch_size=0, decode_tokens=a.tokens)
    engine = ts.HybriMoEEngine(cfg, a.cpu_infer)
    engine.generate(PROMPT)                              # warm-up, outside the capture
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        for name, cmd in conds:
            proc = ts.start_tool(cmd, "") if cmd else None
            try:
                if proc is not None:
                    time.sleep(a.tool_warmup_s)
                torch.cuda.nvtx.range_push(name)
                t0 = time.perf_counter()
                ids, prefill_s, decode_s = engine.generate(PROMPT)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                ts.check_output(ids)
                n = max(1, len(ids) - 1)
                print(f"{name}: {len(ids)} tokens, prefill {prefill_s:.2f} s, decode {decode_s:.2f} s, "
                      f"{1000 * decode_s / n:.1f} ms/token, range {time.perf_counter() - t0:.1f} s", flush=True)
            finally:
                if proc is not None:
                    ts.stop_tool(proc)
            time.sleep(2)
    finally:
        torch.cuda.profiler.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
