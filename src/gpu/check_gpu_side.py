#!/usr/bin/env python
"""Check HybrimoeGpuSide on the real model (R2, issue #10). Needs a GPU and HybriMoE.

    source ~/hybrimoe-venv/bin/activate            # devbox: source $HOME/taco-work/hybrimoe_env.sh
    export GGUF_PATH=... HYBRIMOE_DIR=...          # as for scripts/generate_tokens.py
    python scripts/generate_tokens.py < tests/golden/prompts.jsonl > ~/r2-runs/c16.jsonl
    python src/gpu/check_gpu_side.py --ref ~/r2-runs/c16.jsonl --free_weights

Loads the model once and prints one PASS/FAIL line per check:
1. regroup    the cache holds the same experts after the slots are regrouped into levels
2. no-op      growing and shrinking back before any decode changes nothing
3. KV         the first two prompts with the KV moved to the host and back before every model
              call (merged copy on the first prompt, one copy per layer on the second): the KV
              is identical after every round trip and the tokens match --ref 100%
4. resize     the third prompt is generated once quietly and --resize_runs times while another
              thread grows and shrinks the cache every 0.3 s. The tokens must be the same, and
              afterwards every slot must hold the weights of the expert it is listed for. For
              this check every expert runs on the GPU and the expert outputs are added in a
              fixed order. Normally the tokens depend on what is cached, in two ways: the CPU
              and GPU experts are quantized differently, and HybriMoE adds cached experts
              before loaded ones, which changes the rounding of the sum.
5. status     get_gpu_status after the runs
6. leak       --cycles times: offload, grow, shrink, prefetch; memory within 1% of the start
7. flag off   with tool_aware_gpu off the same calls change nothing

--ref must come from scripts/generate_tokens.py with the same --cache_size, in a fresh process.
--free_weights frees the 6.9 GB of expert weights HybriMoE leaves on the GPU; a 12 GB GPU needs
it to grow the cache (requires the torch.zeros fix of KLinearMarlin.forward in HybriMoE).
"""
import argparse
import collections
import io
import itertools
import json
import os
import sys
import threading
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import generate_tokens as gt  # noqa: E402  (R4's script: load_model, generate, read_prompts)
from src.gpu.fixed_order import all_experts_on_gpu  # noqa: E402
from src.gpu.gpu_side import MIB, HybrimoeGpuSide, release_leftover_weights  # noqa: E402
from src.interfaces import EventLog  # noqa: E402

ok = True


def say(text: str) -> None:
    print(f"[gpu_side] {text}", file=sys.stderr, flush=True)


def check(name: str, cond, info: str = "") -> None:
    global ok
    ok &= bool(cond)
    say(f"{'PASS' if cond else 'FAIL'} {name}  {info}")


def done(handle, what: str = "") -> None:
    handle.wait(timeout=300)
    if not handle.done() or handle.error() is not None:
        raise RuntimeError(f"{what or 'job'} failed: {handle.error()!r}")


def gpu_used() -> int:
    """Bytes in use on the whole GPU, like nvidia-smi (not only PyTorch's own count)."""
    import torch
    free, total = torch.cuda.mem_get_info()
    return total - free


def match(ref: dict, pid: str, ids: list) -> float:
    a = ref.get(pid, [])
    return sum(x == y for x, y in zip(a, ids)) / max(len(a), len(ids), 1)  # like compare_tokens.py


def mean_ms(log_text: str, name: str) -> str:
    """Mean time between the <name>_start and <name>_done events of the log."""
    start, spans = None, []
    for e in (json.loads(line) for line in log_text.splitlines()):
        if e["event"] == name + "_start":
            start = e["t"]
        elif e["event"] == name + "_done" and start is not None:
            spans.append(e["t"] - start)
            start = None
    return f"{name} {sum(spans) / len(spans) * 1e3:.2f} ms (n={len(spans)})" if spans else f"{name} -"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    gt.add_model_args(p)
    p.add_argument("--prompts", default=os.path.join(REPO, "tests", "golden", "prompts.jsonl"))
    p.add_argument("--ref", required=True, help="token file from generate_tokens.py, same --cache_size")
    p.add_argument("--free_weights", action="store_true", help="free HybriMoE's leftover expert weights first")
    p.add_argument("--grow", type=int, default=8, help="slots added in the resize check")
    p.add_argument("--cycles", type=int, default=1000, help="cycles of the leak check (0 = skip)")
    p.add_argument("--resize_runs", type=int, default=3, help="generations while the cache is resized")
    args = p.parse_args()
    gt.check_args(args)
    with open(args.prompts, encoding="utf-8") as f:
        prompts = gt.read_prompts(f)[:3]
    with open(os.path.expanduser(args.ref), encoding="utf-8") as f:
        ref = {r["id"]: r["token_ids"] for r in (json.loads(line) for line in f if line.strip())}

    import torch

    model, tokenizer, config = gt.load_model(args)
    if args.free_weights:
        say(f"freed {release_leftover_weights():.0f} MiB of leftover expert weights")
    torch.cuda.synchronize()
    base = args.cache_size
    big, small = base + args.grow, max(config.num_experts_per_tok, base - 4)

    # 1. regroup
    before = torch.cuda.memory_allocated()
    out = io.StringIO()
    side = HybrimoeGpuSide(EventLog(out), min_slots=config.num_experts_per_tok,
                           tool_aware=True, overlap_copies=True)
    pool = side._pool
    start = torch.cuda.memory_allocated()
    check("regroup: every slot holds its expert", pool.problems() == [], f"{base} slots x {len(pool.layers)} layers")
    check("regroup: no extra memory", abs(start - before) <= base * MIB,
          f"{before / MIB:.0f} -> {start / MIB:.0f} MiB allocated, one level = {pool.level_bytes / MIB:.2f} MiB")

    # 2. grow and shrink back before any decode
    t0 = time.perf_counter()
    done(side.resize_expert_cache(big), "grow")
    grown = torch.cuda.memory_allocated()
    done(side.resize_expert_cache(base), "shrink")
    check("no-op: grow allocates, shrink frees", abs(grown - start - args.grow * pool.level_bytes) <= args.grow * MIB
          and abs(torch.cuda.memory_allocated() - start) <= MIB and pool.problems() == [],
          f"+{(grown - start) / MIB:.0f} MiB for {args.grow} slots, "
          f"{(time.perf_counter() - t0) * 1e3:.0f} ms both ways")

    # 3. KV round trip before every model call
    stats, state = collections.Counter(), {"sid": 0, "kv": None}

    def before_model_call(module, call_args, call_kwargs):
        kv = call_kwargs.get("past_key_values")
        if kv is None or not getattr(kv, "is_MLA", False):
            return None
        if kv is not state["kv"]:  # prefill_and_generate makes a new StaticCache per prompt
            if state["kv"] is not None:
                side.release_session(state["sid"])
            state["sid"], state["kv"] = state["sid"] + 1, kv
            side.register_session(state["sid"], kv)
        kept = [k.clone() for k in kv.key_cache]
        done(side.offload_kv(state["sid"]), "offload")
        stats["left_on_gpu"] += sum(k is not None for k in kv.key_cache)
        done(side.prefetch_kv(state["sid"]), "prefetch")
        stats["different"] += sum(not torch.equal(a, b) for a, b in zip(kept, kv.key_cache))
        stats["round_trips"] += 1
        return None

    hook = model.register_forward_pre_hook(before_model_call, with_kwargs=True)
    worst = 1.0
    for n, (pid, messages) in enumerate(prompts[:2]):
        side.merge_below = MIB if n == 0 else 0  # merged copy, then one copy per layer
        ids, _, _ = gt.generate(model, tokenizer, config, messages, args)
        worst = min(worst, match(ref, pid, ids))
        say(f"{pid}: {len(ids)} tokens, {match(ref, pid, ids):.1%} match with --ref")
    hook.remove()
    side.merge_below = MIB
    torch.cuda.synchronize()
    after_kv = torch.cuda.memory_allocated()  # the model itself keeps some memory once it has decoded
    check("KV: identical after every round trip", stats["different"] == 0 and stats["left_on_gpu"] == 0,
          f"{stats['round_trips']} round trips")
    check("KV: tokens match --ref", worst == 1.0, f"worst {worst:.1%} (also covers checks 1 and 2)")
    say("KV timing: " + ", ".join(mean_ms(out.getvalue(), n) for n in ("kv_offload", "kv_prefetch")))

    # 4. resize while a prompt is generated
    stop, errors, flips = threading.Event(), [], collections.Counter()

    def flip():
        for slots in itertools.cycle((big, small)):
            if stop.is_set():
                return
            h = side.resize_expert_cache(slots)
            h.wait(timeout=300)
            flips["n"] += 1
            if h.error() is not None or not h.done():
                errors.append(repr(h.error()))
            stop.wait(0.3)

    # Every expert on the GPU and a fixed order of the sum (src/gpu/fixed_order.py): the tokens
    # then cannot depend on which experts are cached, so the runs must give the same tokens.
    undo = all_experts_on_gpu(side.cache)
    pid, messages = prompts[2]
    quiet, _, _ = gt.generate(model, tokenizer, config, messages, args)
    t = threading.Thread(target=flip)
    t.start()
    same = []
    try:
        for _ in range(args.resize_runs):
            ids, _, decode_s = gt.generate(model, tokenizer, config, messages, args)
            same.append(sum(a == b for a, b in zip(quiet, ids)) / max(len(quiet), len(ids), 1))
    finally:
        stop.set()
        t.join()
        undo()
    check("resize: no job failed", not errors, f"{flips['n']} resizes between {small} and {big} slots during "
          f"{args.resize_runs} x {len(ids)} tokens (last run {(len(ids) - 1) / decode_s:.2f} tok/s); {errors[:1]}")
    check("resize: same tokens as without resizing", min(same) == 1.0,
          f"{pid}, all experts on the GPU in a fixed order: " + ", ".join(f"{s:.1%}" for s in same))
    bad = pool.problems()
    check("resize: every slot holds its expert afterwards", bad == [], "; ".join(bad[:2]))
    done(side.resize_expert_cache(base), "back to the start size")
    held = sum(st.nbytes() for st in pool.storage if st is not None)
    check("resize: back at the start size", side.get_gpu_status().cache_slots == base
          and held == base * pool.level_bytes and pool.problems() == [],
          f"cache holds {held / MIB:.0f} MiB; PyTorch allocated {torch.cuda.memory_allocated() / MIB:.0f} MiB "
          f"(before this prompt {after_kv / MIB:.0f}, before any decode {start / MIB:.0f})")
    say("resize timing: " + mean_ms(out.getvalue(), "cache_resize"))

    # 5. status
    st = side.get_gpu_status()
    check("status", st.cache_slots == base and st.cache_lookups > 0 and 0 < st.cache_hits < st.cache_lookups
          and st.pending_copies == 0, str(st))

    # 6. leak: many cycles on a KV that is not used by the model
    if args.cycles:
        kv = type("KV", (), {})()
        kv.is_MLA, kv.page_size, kv.max_pages, kv.max_cache_len = True, 64, 16, 1024
        kv.key_cache = [torch.randn((16, 64, 1, 576), device="cuda").to(torch.bfloat16) for _ in range(27)]
        kv.past_tokens, kv.value_cache = [1024] * 27, [None] * 27
        kept = [k.cpu() for k in kv.key_cache]
        side.register_session(-1, kv)
        torch.cuda.synchronize()
        alloc0, used0 = torch.cuda.memory_allocated(), gpu_used()
        t0 = time.perf_counter()
        for _ in range(args.cycles):
            side.offload_kv(-1)
            side.resize_expert_cache(base + 2)
            side.resize_expert_cache(base)
            done(side.prefetch_kv(-1), "cycle")  # jobs run in order: the three before it are done too
        per_cycle = (time.perf_counter() - t0) / args.cycles
        torch.cuda.synchronize()
        alloc1, used1 = torch.cuda.memory_allocated(), gpu_used()
        check("leak: KV and cache intact", all(torch.equal(k.cpu(), r) for k, r in zip(kv.key_cache, kept))
              and pool.problems() == [], f"{args.cycles} cycles, {per_cycle * 1e3:.1f} ms each")
        check("leak: memory within 1% of the start", abs(alloc1 - alloc0) <= 0.01 * alloc0
              and abs(used1 - used0) <= 0.01 * used0,
              f"allocated {alloc0 / MIB:.0f} -> {alloc1 / MIB:.0f} MiB, "
              f"GPU used {used0 / MIB:.0f} -> {used1 / MIB:.0f} MiB")
        side.release_session(-1)
    side.close()

    # 7. flag off: same calls, nothing changes
    out_off = io.StringIO()
    off = HybrimoeGpuSide(EventLog(out_off), min_slots=config.num_experts_per_tok)
    kv = type("KV", (), {"key_cache": [torch.zeros(4, device="cuda")]})()
    off.register_session(1, kv)
    handles = [off.resize_expert_cache(big), off.offload_kv(1), off.prefetch_kv(1)]
    check("flag off: nothing changes", all(h.done() and h.error() is None for h in handles)
          and kv.key_cache[0] is not None and off.get_gpu_status().cache_slots == base
          and pool.problems() == [], f"{len(out_off.getvalue().splitlines())} events logged")

    say("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
