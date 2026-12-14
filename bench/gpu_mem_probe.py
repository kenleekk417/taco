#!/usr/bin/env python
"""Run the driver and record the GPU memory it really used (R1; #58, #57 question 3).

    python bench/gpu_mem_probe.py <driver arguments>      # same arguments as python -m src.driver.driver

Checks the assumption behind the main comparison's budget (6300 MiB) and R2's slot formula (#57):
    slots = floor((budget - model - kv x sessions - margin) / slot)
with model about 2100 MiB, slot 108 MiB, kv 486 MiB per session (--max_seq_len 16384). After the run
it writes $JOB_DIR/gpu_mem.json (else ./gpu_mem.json) and prints one line:
  load_peak_allocated_mib  torch.cuda.max_memory_allocated() while the model loads (it peaks above the
                           steady state; the model must load inside the budget too)
  peak_allocated_mib       the same from the end of loading to the end of the run (counter reset there)
  margin_mib               peak - model - slot x cache_size - kv x sessions: what a turn needs on top
                           (the formula assumed 512). It grows with the tokens prefilled at once, about
                           0.11 MiB per token (R2, #65): 512 MiB covers about 4,500; with KV reuse a turn
                           prefills only its new tokens, a long first prompt or --no_kv_reuse may need more
  fits_budget              max(load peak, run peak) <= gpu_mem_budget_mb (--set, else --config), if set
cache_size defaults to 16 and kv to --max_seq_len 16384, as in the driver.
Without torch or a GPU (mock engine) the memory fields are null; the driver still runs.
"""
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
MODEL_MIB, SLOT_MIB = 2100.0, 108.0          # R2's numbers, #57 (our HybriMoE fork f41c006)
KV_BYTES_PER_TOKEN, KV_PAGE = 31104, 64      # DeepSeek-V2-Lite StaticCache: 486 MiB at 16384 tokens
DEFAULT_CACHE_SIZE, DEFAULT_MAX_SEQ_LEN = 16, 16384


def arg(argv, name, default=None):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def kv_mib(max_seq_len: int) -> float:
    """KV of one session in MiB, as the engine allocates it (whole 64-token pages)."""
    pages = (int(max_seq_len) + KV_PAGE - 1) // KV_PAGE
    return pages * KV_PAGE * KV_BYTES_PER_TOKEN / 2 ** 20


def budget(argv):
    """gpu_mem_budget_mb from --set (last wins, as in the driver), else from the --config file."""
    found = None
    for i, a in enumerate(argv):
        if a == "--set" and i + 1 < len(argv):
            m = re.fullmatch(r"gpu_mem_budget_mb=(\d+(?:\.\d+)?)", argv[i + 1].strip())
            if m:
                found = float(m.group(1))
    if found is not None:
        return found
    cfg = arg(argv, "--config")
    if cfg:
        try:
            text = Path(cfg).read_text(encoding="utf-8")       # YAML or JSON, as the driver reads it
            if cfg.endswith(".json"):
                data = json.loads(text)
            else:
                import yaml
                data = yaml.safe_load(text)
            v = (data or {}).get("gpu_mem_budget_mb")
            return float(v) if v is not None else None
        except Exception as e:                       # the driver reports a bad config itself
            print(f"[gpu_mem] could not read the budget from {cfg}: {e}", file=sys.stderr)
    return None


def main(argv):
    try:
        import torch
        gpu = torch.cuda.is_available()
    except ImportError:
        torch, gpu = None, False
    load = {}
    if gpu:
        torch.cuda.reset_peak_memory_stats()
        try:                                          # split the load peak from the run peak (R2, #65)
            import src.driver.engine as eng
            real_load = eng.load_engine

            def load_engine(*a, **k):
                e = real_load(*a, **k)
                load["allocated"] = torch.cuda.max_memory_allocated() / 2 ** 20
                load["reserved"] = torch.cuda.max_memory_reserved() / 2 ** 20
                torch.cuda.reset_peak_memory_stats()
                return e
            eng.load_engine = load_engine
        except Exception as e:
            print(f"[gpu_mem] load peak not separated: {e}", file=sys.stderr)
    from src.driver.driver import main as driver_main
    rc = driver_main(argv) or 0              # older drivers return None on success
    slots = int(arg(argv, "--cache_size", DEFAULT_CACHE_SIZE) or 0)
    sessions = int(arg(argv, "--copies", 1))
    kv = kv_mib(arg(argv, "--max_seq_len", DEFAULT_MAX_SEQ_LEN))
    out = {"rc": rc, "cache_size": slots, "sessions": sessions, "kv_mib_per_session": round(kv),
           "budget_mib": budget(argv), "load_peak_allocated_mib": None, "load_peak_reserved_mib": None,
           "peak_allocated_mib": None, "peak_reserved_mib": None, "margin_mib": None, "fits_budget": None}
    if gpu:
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        out.update(peak_allocated_mib=round(peak), peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20),
                   margin_mib=round(peak - MODEL_MIB - SLOT_MIB * slots - kv * sessions))
        if load:
            out.update(load_peak_allocated_mib=round(load["allocated"]), load_peak_reserved_mib=round(load["reserved"]))
        if out["budget_mib"] is not None:
            out["fits_budget"] = max(peak, load.get("allocated", 0.0)) <= out["budget_mib"]
    path = Path(os.environ.get("JOB_DIR", ".")) / "gpu_mem.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("[gpu_mem] " + ", ".join(f"{k}={v}" for k, v in out.items()), file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
