#!/usr/bin/env python
"""Compare two token-id files ({"id", "token_ids"} per line), e.g. two runs of
scripts/generate_tokens.py, and print the top-1 match rate per prompt.

    python scripts/compare_tokens.py tests/golden/outputs.jsonl run2.jsonl [--tokens 128]

Use it before trusting the golden test: unmodified HybriMoE should match itself across two runs
(see roles/R4-experiments/notes/golden.md). Exit code 1 if any prompt is below
--min (default 0.99, the threshold in docs/workflow.md section 3.1).
"""
import argparse
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r["token_ids"] for r in (json.loads(line) for line in f if line.strip())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--min", type=float, default=0.99)
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    if a.keys() != b.keys():
        print(f"different prompt ids: only in a {sorted(a.keys() - b.keys())}, "
              f"only in b {sorted(b.keys() - a.keys())}")
    worst = 1.0
    print(f"{'id':<20} {'match':>6} {'first diff':>10} {'len a':>6} {'len b':>6}")
    for pid in sorted(a.keys() & b.keys()):
        x, y = a[pid][:args.tokens], b[pid][:args.tokens]
        match = sum(i == j for i, j in zip(x, y)) / max(len(x), 1)
        first = next((k for k, (i, j) in enumerate(zip(x, y)) if i != j),
                     None if len(x) == len(y) else min(len(x), len(y)))
        worst = min(worst, match)
        print(f"{pid:<20} {match:>6.1%} {('-' if first is None else first):>10} {len(x):>6} {len(y):>6}")
    print(f"worst match: {worst:.1%}")
    sys.exit(0 if worst >= args.min else 1)


if __name__ == "__main__":
    main()
