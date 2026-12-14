#!/usr/bin/env python
"""Check the engine's per-turn timing in a driver event log (R3, #108), for a real-model run.

    python bench/check_turn_timing.py events.jsonl

For every turn: lock wait + KV wait + prefill + decode (from the turn_stats events after its
turn_end) against turn_end - turn_start. The parts must cover the turn: the rest is the driver's and
scheduler's own work, which is small. Exit 1 if a turn has no turn_stats, a part is missing, or the
median ratio is outside 0.9..1.1 (a timing point in the wrong place). Prints one line per check.
"""
import json
import statistics
import sys

PARTS = ("lock_wait_s", "wait_kv_s", "prefill_s", "decode_s")


def turns(lines):
    open_turn, cur, out = {}, {}, []
    for line in lines:
        if not line.strip():
            continue
        e = json.loads(line)
        s, name = e.get("session"), e["event"]
        if name == "turn_start":
            open_turn[s] = e["t"]
        elif name == "turn_end" and s in open_turn:
            cur[s] = {"turn_s": e["t"] - open_turn.pop(s), "session": s}
            out.append(cur[s])
        elif name == "turn_stats" and s in cur:
            cur[s][e["unit"]] = float(e["value"])
    return out


def check(rows):
    errors = []
    if not rows:
        return ["no turns in the log"]
    missing = [r for r in rows if any(p not in r for p in PARTS)]
    if missing:
        errors.append(f"{len(missing)} of {len(rows)} turns lack a part of {PARTS}")
    full = [r for r in rows if all(p in r for p in PARTS) and r["turn_s"] > 0]
    if full:
        ratio = [sum(r[p] for p in PARTS) / r["turn_s"] for r in full]
        med = statistics.median(ratio)
        print(f"{len(full)} turns: (lock + KV + prefill + decode) / turn = median {med:.3f}, "
              f"min {min(ratio):.3f}, max {max(ratio):.3f}")
        tpot = [1000 * r["decode_s"] / r["decode_tokens"] for r in full if r.get("decode_tokens")]
        if tpot:
            print(f"TPOT median {statistics.median(tpot):.1f} ms/token; "
                  f"TTFT median {statistics.median(r['lock_wait_s'] + r['wait_kv_s'] + r['prefill_s'] for r in full):.2f} s; "
                  f"KV wait max {max(r['wait_kv_s'] for r in full):.3f} s; "
                  f"lock wait max {max(r['lock_wait_s'] for r in full):.2f} s")
        if not 0.9 <= med <= 1.1:
            errors.append(f"median ratio {med:.3f} outside 0.9..1.1")
    return errors


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    with open(args[0], encoding="utf-8") as f:
        errors = check(turns(f))
    for e in errors:
        print("FAIL:", e)
    print("FAIL" if errors else "PASS")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
