#!/usr/bin/env python
"""How fast HybrimoeGpuSide moves a session's KV (R2, issue #10). No model is loaded.

    source ~/hybrimoe-venv/bin/activate            # devbox: source $HOME/taco-work/hybrimoe_env.sh
    python src/gpu/bench_kv_move.py --out ~/r2-runs/kv_move.csv
    taskset -c 0-11,24-35 python src/gpu/bench_kv_move.py --out results/<date>_r2_kv_move.csv   # devbox

For each KV size (--tokens) the script builds a KV like DeepSeek-V2-Lite's StaticCache (27
tensors of shape (pages, 64, 1, 576), bfloat16, 31 KB per token, filled with random numbers) and
calls offload_kv and prefetch_kv through the real HybrimoeGpuSide, --reps times each. It answers:
- how long a session's KV takes to leave the GPU and to come back (the scheduler needs the second
  number: it is the lead time for prefetch_kv before a tool returns);
- the copy speed in GB/s, to compare with bench/pcie_bandwidth.py on the same
  machine (week 2 goal: at least 70% of it);
- what the flag overlap_copies changes while the GPU computes.

Two conditions (--load):
    idle   nothing else runs on the GPU
    busy   another thread runs matrix products on the model's stream and waits for each one,
           like a decode loop. compute_rel in the CSV is its speed while the KV moves, relative
           to its speed alone (1.0 = the copies cost the compute nothing).

Two times per move:
    ms, gbs            from the call until Handle.done(): what the scheduler waits for. Includes the
                       worker thread, the copy, and freeing or allocating the GPU tensors.
    copy_ms, copy_gbs  the copy alone, from its start until its CUDA event. This is the number to
                       compare with pcie_bandwidth.py.
The first offload of a session also allocates its pinned host buffer and is reported separately
(op first_offload). Sizes under 1 MiB per layer use the merged copy.

The expert cache is a tiny stand-in (the GpuSide needs one to exist); it is not measured.
GB = 1e9 bytes, like pcie_bandwidth.py.
"""
import argparse
import csv
import datetime
import io
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from src.gpu.gpu_side import MIB, HybrimoeGpuSide  # noqa: E402
from src.interfaces import EventLog  # noqa: E402

COLUMNS = ["commit", "machine", "config", "run", "time", "gpu", "cpu_affinity", "tokens", "kv_mib",
           "layer_mib", "overlap_copies", "chunk_mib", "load", "op", "ms", "gbs", "copy_ms", "copy_gbs",
           "compute_rel"]
LAYERS, PAGE, WIDTH = 27, 64, 576  # DeepSeek-V2-Lite: layers, tokens per page, kv_lora_rank + rope dim


def say(text: str) -> None:
    print(f"[kv_move] {text}", file=sys.stderr, flush=True)


def short_commit() -> str:
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def affinity() -> str:
    try:
        return ",".join(str(c) for c in sorted(os.sched_getaffinity(0)))
    except AttributeError:
        return "unknown"


def tiny_cache(torch):
    """A real KExpertsCache with 3 layers of 8 small experts, as in tests/test_gpu_side.py."""
    from ktransformers.operators import experts as ex

    ex.KScoreAwareCache._instance = ex.KExpertsCache._instance = None  # both are singletons
    cfg = SimpleNamespace(n_routed_experts=8, num_hidden_layers=4, hidden_size=8, moe_intermediate_size=8)
    ex.KScoreAwareCache(4, 8)
    cache = ex.KExpertsCache(cfg, load_size=[4] * 4, shape=torch.Size((16, 32)), prefetch_size=0,
                             dtype=torch.int32, devices_usage={"cuda:0": [1, 2, 3]})
    for uid in range(8, 32):
        w = [torch.zeros((16, 32), dtype=torch.int32) for _ in range(3)]
        cache.load_weights_to_storage(*w, uid, torch.int32)
    return cache


def make_kv(torch, tokens: int):
    """The parts of HybriMoE's StaticCache that the KV moves use, completely filled."""
    pages = -(-tokens // PAGE)
    kv = SimpleNamespace(is_MLA=True, page_size=PAGE, max_pages=pages, max_cache_len=pages * PAGE,
                         past_tokens=[pages * PAGE] * LAYERS, value_cache=[None] * LAYERS)
    kv.key_cache = [torch.randn((pages, PAGE, 1, WIDTH), device="cuda").to(torch.bfloat16)
                    for _ in range(LAYERS)]
    return kv


class Compute:
    """A stand-in for decoding: matrix products on the default stream, one wait per product."""

    def __init__(self, torch):
        self.torch, self.count = torch, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        torch = self.torch
        a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
        b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
        while not self._stop.is_set():
            (a @ b)[0, 0].item()  # .item() waits for the GPU, like the decode loop does per token
            self.count += 1

    def start(self) -> float:
        """Start and return the speed alone, in products per second."""
        self._thread.start()
        time.sleep(0.5)  # warm up
        n, t = self.count, time.perf_counter()
        time.sleep(1.0)
        return (self.count - n) / (time.perf_counter() - t)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def timed(side, to_gpu: bool, sid: int):
    """One move. Returns (seconds until the Handle is done, seconds in the copy alone)."""
    t = time.perf_counter()
    h = side.prefetch_kv(sid) if to_gpu else side.offload_kv(sid)
    h.wait(timeout=600)
    dt = time.perf_counter() - t
    if not h.done() or h.error() is not None:
        raise RuntimeError(f"KV move failed: {h.error()!r}")
    return dt, side._sessions[sid].timing[0]


def row(base: dict, run: int, op: str, size: int, t) -> dict:
    return dict(base, run=run, op=op, ms=f"{t[0] * 1e3:.2f}", gbs=f"{size / t[0] / 1e9:.2f}",
                copy_ms=f"{t[1] * 1e3:.2f}", copy_gbs=f"{size / t[1] / 1e9:.2f}")


def one_setting(torch, args, common: dict, load: str, chunk: float, overlap: bool) -> list:
    """All KV sizes for one (load, chunk size, overlap_copies). Returns the CSV rows."""
    rows = []
    side = HybrimoeGpuSide(EventLog(io.StringIO()), cache=tiny_cache(torch), min_slots=2,
                           tool_aware=True, overlap_copies=overlap, copy_chunk_mb=chunk)
    compute, alone = None, None
    if load == "busy":
        compute = Compute(torch)
        alone = compute.start()
    for sid, tokens in enumerate(args.tokens):
        kv = make_kv(torch, tokens)
        kept = [k.cpu() for k in kv.key_cache]
        size = sum(k.numel() * k.element_size() for k in kv.key_cache)
        side.register_session(sid, kv)
        torch.cuda.synchronize()
        first = timed(side, False, sid)  # allocates the pinned host buffer
        timed(side, True, sid)
        n0, t0 = (compute.count, time.perf_counter()) if compute else (0, 0.0)
        times = {"offload": [], "prefetch": []}
        for _ in range(args.reps):
            times["offload"].append(timed(side, False, sid))
            times["prefetch"].append(timed(side, True, sid))
        rel = (compute.count - n0) / (time.perf_counter() - t0) / alone if compute else None
        torch.cuda.synchronize()
        if not all(torch.equal(k.cpu(), r) for k, r in zip(kv.key_cache, kept)):
            sys.exit(f"KV differs after the moves ({tokens} tokens, chunk {chunk}, overlap {overlap}, {load})")
        side.release_session(sid)
        del kv, kept

        base = dict(common, tokens=tokens, kv_mib=f"{size / MIB:.1f}", layer_mib=f"{size / LAYERS / MIB:.2f}",
                    overlap_copies=overlap, chunk_mib=chunk, load=load,
                    compute_rel="" if rel is None else f"{rel:.3f}")
        rows.append(row(base, 0, "first_offload", size, first))
        text = []
        for op, ts in times.items():
            rows.extend(row(base, run, op, size, t) for run, t in enumerate(ts, 1))
            total = statistics.median(t[0] for t in ts)
            copy = statistics.median(t[1] for t in ts)
            text.append(f"{op} {total * 1e3:7.2f} ms (copy {size / copy / 1e9:5.2f} GB/s)")
        say(f"{load:<4} chunk {chunk:>4g} MiB overlap {str(overlap):<5} {tokens:>6} tokens {size / MIB:6.1f} MiB: "
            + ", ".join(text) + f", first offload {first[0] * 1e3:.0f} ms"
            + ("" if rel is None else f", compute at {rel:.0%} of its speed alone"))
    if compute:
        compute.stop()
    side.close()
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tokens", type=int, nargs="+", default=[512, 2048, 8192, 32768],
                   help="KV sizes in tokens (31 KB per token)")
    p.add_argument("--reps", type=int, default=5, help="offload + prefetch pairs per setting")
    p.add_argument("--load", nargs="+", choices=["idle", "busy"], default=["idle", "busy"])
    p.add_argument("--chunk_mb", type=float, nargs="+", default=[4.0],
                   help="copy_chunk_mb values to try (0 = a whole KV queued at once)")
    p.add_argument("--out", required=True, help="CSV to append to (results/<date>_r2_kv_move.csv on devbox)")
    p.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0])
    args = p.parse_args()

    import torch

    common = dict(commit=short_commit(), machine=args.machine, config="src/gpu/bench_kv_move.py",
                  time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                  gpu=torch.cuda.get_device_name(0), cpu_affinity=affinity())
    rows = []
    for load in args.load:
        for chunk in args.chunk_mb:
            for overlap in (False, True):
                rows += one_setting(torch, args, common, load, chunk, overlap)

    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    new = not os.path.exists(out) or os.path.getsize(out) == 0
    if not new:
        with open(out, newline="", encoding="utf-8") as f:
            if next(csv.reader(f), None) != COLUMNS:
                sys.exit(f"{out} has other columns: write to a new file")
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
    say(f"{len(rows)} rows appended to {out}; the KV was identical after every setting")


if __name__ == "__main__":
    main()
