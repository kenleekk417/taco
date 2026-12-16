#!/usr/bin/env python
"""Per-layer hit rate of HybriMoE's GPU expert cache (R2, issue #9 step 2, for Fig. 2b).

    source ~/hybrimoe-venv/bin/activate            # devbox: source $HOME/taco-work/hybrimoe_env.sh
    export GGUF_PATH=... HYBRIMOE_DIR=...          # as for scripts/generate_tokens.py
    python bench/hit_rate.py --cache_size 16 --out ~/r2-runs/hit_rate.csv

One process per --cache_size (the cache size is fixed when the model loads). Rows are appended
to --out, so run it once per size with the same file.

What is counted (same definition as GpuStatus.hit_rate in src/interfaces.py):
- A lookup = one expert that a MoE layer needs. A hit = that expert is already in the GPU cache
  when the layer starts (KExpertsCache.get_expert_place). Decode: 6 lookups per layer per token.
- Counted for decode and prefill separately; the interface's hit_rate is the decode one.
- gpu_experts / cpu_experts: where HybriMoE's scheduler (HSS) then ran the experts. An expert
  that missed can still run on the GPU after being loaded.

Workload: the golden prompts in file order, greedy, --max_new_tokens tokens each, one process.
The cache is not reset between prompts, so the first prompts include the warm-up from the
start state (experts 0..cache_size-1 of every layer).

The script only wraps two KExpertsCache methods and passes their results through. With
--tokens_out the generated tokens are saved; scripts/compare_tokens.py against a plain
scripts/generate_tokens.py run should give 100%.
"""
import argparse
import collections
import csv
import datetime
import json
import os
import socket
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import generate_tokens as gt  # noqa: E402  (R4's script: load_model, generate, read_prompts)

COLUMNS = ["commit", "machine", "config", "run", "time", "hybrimoe", "gpu", "cache_size",
           "prefetch_size", "cpu_infer", "prompts", "max_new_tokens", "phase", "layer",
           "hits", "lookups", "hit_rate", "gpu_experts", "cpu_experts"]


def short_commit(path: str) -> str:
    """Only rev-parse: `git status` on a Windows clone seen from WSL reports every file as changed."""
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def install_counters(counts: dict) -> None:
    """counts[(phase, layer)] -> Counter(hits, lookups, gpu_experts, cpu_experts)."""
    from ktransformers.operators.experts import KExpertsCache

    orig_place, orig_calc = KExpertsCache.get_expert_place, KExpertsCache.calc_experts
    last = {}

    def get_expert_place(self, expert_idxs, layer_idx):
        res = orig_place(self, expert_idxs, layer_idx)
        last["v"] = (layer_idx, len(res[0]), len(res[1]))  # cached, not cached
        return res

    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
        res = orig_calc(self, load_idxs, unload_idxs, org_indexes, generate, id_counts)
        layer, hit, miss = last.pop("v")
        c = counts[("decode" if generate else "prefill", layer)]
        c["hits"] += hit
        c["lookups"] += hit + miss
        c["cpu_experts"] += len(res[0])  # read now: the caller extends this list afterwards
        c["gpu_experts"] += len(res[1])
        return res

    KExpertsCache.get_expert_place = get_expert_place
    KExpertsCache.calc_experts = calc_experts


def rate(c) -> float:
    return c["hits"] / c["lookups"] if c["lookups"] else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    gt.add_model_args(p)
    p.add_argument("--prompts", default=os.path.join(REPO, "tests", "golden", "prompts.jsonl"))
    p.add_argument("--n_prompts", type=int, default=0, help="use the first N prompts (0 = all)")
    p.add_argument("--out", required=True, help="CSV to append to (results/<date>_r2_hit_rate.csv on devbox)")
    p.add_argument("--run", type=int, default=1, help="repetition number for the CSV")
    p.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0])
    p.add_argument("--tokens_out", help="also save the generated tokens (generate_tokens.py format)")
    args = p.parse_args()
    gt.check_args(args)
    with open(args.prompts, encoding="utf-8") as f:
        prompts = gt.read_prompts(f)
    if args.n_prompts:
        prompts = prompts[:args.n_prompts]

    import torch

    model, tokenizer, config = gt.load_model(args)
    counts = collections.defaultdict(collections.Counter)
    install_counters(counts)

    tokens = {}
    for pid, messages in prompts:
        before = sum(c["hits"] for (ph, _), c in counts.items() if ph == "decode"), \
                 sum(c["lookups"] for (ph, _), c in counts.items() if ph == "decode")
        ids, _, _ = gt.generate(model, tokenizer, config, messages, args)
        tokens[pid] = ids
        hits = sum(c["hits"] for (ph, _), c in counts.items() if ph == "decode") - before[0]
        looks = sum(c["lookups"] for (ph, _), c in counts.items() if ph == "decode") - before[1]
        print(f"\n[hit_rate] {pid}: {len(ids)} tokens, decode hit rate "
              f"{hits / looks if looks else float('nan'):.1%} ({hits}/{looks})", file=sys.stderr)

    common = dict(commit=short_commit(REPO), machine=args.machine,
                  config=os.path.relpath(args.prompts, REPO).replace(os.sep, "/"), run=args.run,
                  time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                  hybrimoe=short_commit(os.environ.get("HYBRIMOE_DIR", "")) if os.environ.get("HYBRIMOE_DIR") else "unknown",
                  gpu=torch.cuda.get_device_name(0), cache_size=args.cache_size,
                  prefetch_size=args.prefetch_size, cpu_infer=args.cpu_infer,
                  prompts=len(prompts), max_new_tokens=args.max_new_tokens)
    rows = []
    for phase in ("decode", "prefill"):
        total = collections.Counter()
        for (ph, layer), c in sorted(counts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            if ph != phase:
                continue
            total.update(c)
            rows.append(dict(common, phase=phase, layer=layer, hits=c["hits"], lookups=c["lookups"],
                             hit_rate=f"{rate(c):.4f}", gpu_experts=c["gpu_experts"], cpu_experts=c["cpu_experts"]))
        rows.append(dict(common, phase=phase, layer="all", hits=total["hits"], lookups=total["lookups"],
                         hit_rate=f"{rate(total):.4f}", gpu_experts=total["gpu_experts"],
                         cpu_experts=total["cpu_experts"]))

    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    new = not os.path.exists(out) or os.path.getsize(out) == 0
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)

    if args.tokens_out:
        with open(os.path.expanduser(args.tokens_out), "w", encoding="utf-8") as f:
            for pid, ids in tokens.items():
                f.write(json.dumps({"id": pid, "token_ids": ids}) + "\n")

    print(f"[hit_rate] cache_size {args.cache_size}, {len(prompts)} prompts, rows appended to {out}", file=sys.stderr)
    for r in rows:
        if r["phase"] == "decode":
            share = r["gpu_experts"] / max(r["gpu_experts"] + r["cpu_experts"], 1)
            print(f"[hit_rate] decode layer {str(r['layer']):>3}: hit rate {float(r['hit_rate']):6.1%} "
                  f"({r['hits']}/{r['lookups']}), experts run on GPU {share:6.1%}", file=sys.stderr)
    pre = next(r for r in rows if r["phase"] == "prefill" and r["layer"] == "all")
    print(f"[hit_rate] prefill all layers: hit rate {float(pre['hit_rate']):.1%} ({pre['hits']}/{pre['lookups']})",
          file=sys.stderr)


if __name__ == "__main__":
    main()
