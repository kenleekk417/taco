#!/usr/bin/env python
"""Expert hit rate before and after the cache grows, on the same prompts (R2, issue #10).

    source ~/hybrimoe-venv/bin/activate            # server: source $WORK/hybrimoe_env.sh
    export GGUF_PATH=... HYBRIMOE_DIR=...          # as for scripts/generate_tokens.py
    python src/gpu/hit_rate_growth.py --out ~/r2-runs/hit_rate_growth.csv

One process. The model is loaded with --cache_size slots; then the golden prompts are generated
once per phase, and between phases HybrimoeGpuSide resizes the expert cache (default: the start
size, twice the start size, the start size again). Nothing else changes, so the difference
between the phases is what resize_expert_cache does to the hit rate.

Hit rate as in GpuStatus (src/interfaces.py): decode steps only; a hit = an expert the token
needs is in the GPU cache when the layer starts. Taken from the running totals cache_hits and
cache_lookups of get_gpu_status(), per prompt.

Reading the result:
- The slots added by a resize are empty and fill as experts miss, so the first prompts after a
  growth are lower than the later ones. The summary gives each phase as a whole and its second half.
- Compare with the cache fixed at that size from the start: 44.8% at 16 slots and 67.7% at 32
  on devbox (results/2026-11-22_r2_hit_rate.csv, issue #38).
- The tokens of a prompt differ between the phases: with the hybrid rule file the output depends
  on what is cached (src/gpu/fixed_order.py). The prompts are the same; that is the "same trace".

The hit rate depends on the model's routing, not on the machine (issue #50, rule 1), so a laptop
run counts. decode_tok_s in the CSV is for orientation only.

Memory over many resizes (--cycles N). tool_aware grows and shrinks the cache once per long tool
call, so a run does this dozens of times, with decoding in between. --cycles repeats the phases
after the first one N times (16, then N times 32 and 16) and the CSV has, per phase, what PyTorch
has allocated and reserved right after the resize. A leak shows as a rising line in the phases at
the start size. A few short prompts are enough for this:

    python src/gpu/hit_rate_growth.py --cycles 20 --n_prompts 2 --max_new_tokens 32 --out ...

(The first phase is measured before any decode and is some MiB lower than the later ones: the
model keeps a few buffers once it has decoded. Compare the phases after it.)
"""
import argparse
import csv
import datetime
import io
import os
import socket
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import generate_tokens as gt  # noqa: E402  (R4's script: load_model, generate, read_prompts)
from src.gpu.gpu_side import MIB, HybrimoeGpuSide  # noqa: E402
from src.interfaces import EventLog  # noqa: E402

COLUMNS = ["commit", "machine", "config", "run", "time", "hybrimoe", "gpu", "phase", "slots", "prompt",
           "hits", "lookups", "hit_rate", "tokens", "decode_tok_s", "allocated_mib", "reserved_mib"]


def say(text: str) -> None:
    print(f"[growth] {text}", file=sys.stderr, flush=True)


def short_commit(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def rate(hits: int, lookups: int) -> float:
    return hits / lookups if lookups else float("nan")


def phase_rates(per_prompt: list) -> tuple:
    """per_prompt: [(hits, lookups), ...] in the order generated. Returns (hits, lookups, hit rate
    over all prompts, hit rate over the second half), the second half being the later prompts
    (the larger part when the count is odd)."""
    hits, lookups = (sum(x) for x in zip(*per_prompt)) if per_prompt else (0, 0)
    late = per_prompt[len(per_prompt) // 2:]
    late_hits, late_lookups = (sum(x) for x in zip(*late)) if late else (0, 0)
    return hits, lookups, rate(hits, lookups), rate(late_hits, late_lookups)


def phase_sizes(slots: list, cycles: int) -> list:
    """The cache size of every phase: the first size once, then the rest repeated `cycles` times."""
    return list(slots[:1]) + list(slots[1:]) * cycles


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    gt.add_model_args(p)
    p.add_argument("--prompts", default=os.path.join(REPO, "tests", "golden", "prompts.jsonl"))
    p.add_argument("--n_prompts", type=int, default=0, help="use the first N prompts (0 = all)")
    p.add_argument("--slots", type=int, nargs="+",
                   help="cache size of each phase (default: cache_size, 2 x cache_size, cache_size)")
    p.add_argument("--cycles", type=int, default=1,
                   help="repeat the phases after the first one this many times (memory over many resizes)")
    p.add_argument("--out", required=True, help="CSV to append to")
    p.add_argument("--run", type=int, default=1, help="repetition number for the CSV")
    p.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0])
    args = p.parse_args()
    gt.check_args(args)
    if args.cycles < 1:
        sys.exit("--cycles must be at least 1")
    phases = phase_sizes(args.slots or [args.cache_size, 2 * args.cache_size, args.cache_size], args.cycles)
    with open(args.prompts, encoding="utf-8") as f:
        prompts = gt.read_prompts(f)
    if args.n_prompts:
        prompts = prompts[:args.n_prompts]

    import torch

    model, tokenizer, config = gt.load_model(args)
    side = HybrimoeGpuSide(EventLog(io.StringIO()), min_slots=config.num_experts_per_tok, tool_aware=True)
    hyb = os.environ.get("HYBRIMOE_DIR")
    common = dict(commit=short_commit(REPO), machine=args.machine,
                  config=os.path.relpath(args.prompts, REPO).replace(os.sep, "/"), run=args.run,
                  time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                  hybrimoe=short_commit(hyb) if hyb else "unknown", gpu=torch.cuda.get_device_name(0))
    rows, summary, at_start_size = [], [], []
    for phase, slots in enumerate(phases, 1):
        h = side.resize_expert_cache(slots)
        h.wait(timeout=600)
        if not h.done() or h.error() is not None:
            sys.exit(f"resize to {slots} slots failed: {h.error()!r}")
        st = side.get_gpu_status()
        if st.cache_slots != slots:
            sys.exit(f"the cache has {st.cache_slots} slots, expected {slots}")
        torch.cuda.synchronize()
        # reserved = allocated + the freed blocks PyTorch still holds; those decide what fits next
        allocated, reserved = torch.cuda.memory_allocated() / MIB, torch.cuda.memory_reserved() / MIB
        say(f"phase {phase}: {slots} slots, PyTorch has {allocated:.0f} MiB allocated, {reserved:.0f} MiB reserved")
        per_prompt = []
        for pid, messages in prompts:
            before = side.get_gpu_status()
            ids, _, decode_s = gt.generate(model, tokenizer, config, messages, args)
            after = side.get_gpu_status()
            hits, lookups = after.cache_hits - before.cache_hits, after.cache_lookups - before.cache_lookups
            per_prompt.append((hits, lookups))
            tps = (len(ids) - 1) / decode_s if decode_s > 0 and len(ids) > 1 else float("nan")
            rows.append(dict(common, phase=phase, slots=slots, prompt=pid, hits=hits, lookups=lookups,
                             hit_rate=f"{rate(hits, lookups):.4f}", tokens=len(ids), decode_tok_s=f"{tps:.2f}",
                             allocated_mib=f"{allocated:.0f}", reserved_mib=f"{reserved:.0f}"))
            say(f"phase {phase} ({slots} slots) {pid}: hit rate {rate(hits, lookups):.1%} ({hits}/{lookups})")
        hits, lookups, all_rate, late_rate = phase_rates(per_prompt)
        rows.append(dict(common, phase=phase, slots=slots, prompt="all", hits=hits, lookups=lookups,
                         hit_rate=f"{all_rate:.4f}", tokens="", decode_tok_s="",
                         allocated_mib=f"{allocated:.0f}", reserved_mib=f"{reserved:.0f}"))
        summary.append(f"phase {phase:>2}: {slots:>2} slots, {allocated:5.0f} MiB allocated, {reserved:5.0f} MiB reserved, "
                       f"hit rate {all_rate:.1%} over {len(per_prompt)} prompts, {late_rate:.1%} over the second half")
        if slots == phases[0]:
            at_start_size.append((allocated, reserved))
    side.close()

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
    for line in summary:
        say(line)
    if len(at_start_size) > 2:  # the first one is before any decode: compare the ones after it
        later = at_start_size[1:]
        say(f"at {phases[0]} slots after each shrink ({len(later)} times): allocated "
            f"{min(a for a, _ in later):.0f} to {max(a for a, _ in later):.0f} MiB, reserved "
            f"{min(r for _, r in later):.0f} to {max(r for _, r in later):.0f} MiB "
            f"(first {later[0][0]:.0f} / {later[0][1]:.0f}, last {later[-1][0]:.0f} / {later[-1][1]:.0f})")
    say(f"{len(rows)} rows appended to {out}")


if __name__ == "__main__":
    main()
