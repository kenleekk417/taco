"""Turn an event log (src/interfaces.py EventLog, .jsonl) into the numbers of one run.
Written by R1 (`backup/r1-scheduler`, #58); decision units adapted to src/scheduler/policies.py.

    python -m src.scheduler.summarize logs/x.jsonl            # prints one row
    rows = summarize(lines)                                   # dict, for a CSV

Turn latency = turn_start to turn_end of the same session (the decode a user waits for, plus any
wait for its KV or for another session's turn on the model). Tool time = tool_start to tool_end.
Wall = first to last event. Session time = its first turn_start to its last event.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from typing import Dict, Iterable, List


def _pct(xs: List[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def summarize(lines: Iterable[str]) -> Dict[str, float]:
    ev = [json.loads(x) for x in lines if x.strip()]
    if not ev:
        return {}
    open_turn: Dict[int, float] = {}
    open_tool: Dict[int, float] = {}
    turns, tools = [], []
    first: Dict[int, float] = {}
    last: Dict[int, float] = defaultdict(float)
    count = defaultdict(int)
    for e in ev:
        s, t, name = e.get("session"), e["t"], e["event"]
        count[name] += 1
        if e["src"] == "sched" and name == "decision":
            count["decision:" + str(e.get("unit"))] += 1
        if name == "tool_end" and e.get("value") == -1:
            count["tool_errors"] += 1
        if name == "tool_end" and e.get("value") == 124:
            count["tool_timeouts"] += 1
        if s is None:
            continue
        last[s] = max(last[s], t)
        if name == "turn_start":
            open_turn[s] = t
            first.setdefault(s, t)
        elif name == "turn_end" and s in open_turn:
            turns.append(t - open_turn.pop(s))
        elif name == "tool_start":
            open_tool[s] = t
        elif name == "tool_end" and s in open_tool:
            tools.append(t - open_tool.pop(s))
    sess = [last[s] - first[s] for s in first]
    ts = _turn_stats(ev)
    return {
        "sessions": len(first),
        "turns": len(turns),
        "wall_s": round(ev[-1]["t"] - ev[0]["t"], 3),
        "session_s_mean": round(statistics.fmean(sess), 3) if sess else float("nan"),
        "turn_s_mean": round(statistics.fmean(turns), 3) if turns else float("nan"),
        "turn_s_p50": round(_pct(turns, 0.5), 3),
        "turn_s_p90": round(_pct(turns, 0.9), 3),
        "tool_s_mean": round(statistics.fmean(tools), 3) if tools else float("nan"),
        "tool_s_total": round(sum(tools), 3),
        "decisions": count["decision"],
        "expert_thread_changes": count["decision:expert_threads"],
        "kv_offloads": count["decision:kv_offload_mb"],
        "kv_kept": count["decision:kv_kept_mb"],          # one session: the KV stayed
        "tool_alone": count["decision:tool_alone"],       # no other session: the cores were not split
        "kv_prefetches": count["decision:kv_prefetch_mb"],
        "cache_resizes": count["decision:cache_slots"],
        "gpu_errors": count["gpu_error"],
        "cpu_expert_switches": count["decision:hss_cpu_experts"],
        "tool_errors": count["tool_errors"],
        "tool_timeouts": count["tool_timeouts"],
        **ts,
    }


TURN_STATS_COLS = ("lock_wait_s_mean", "wait_kv_s_mean", "wait_kv_s_max", "prefill_s_mean",
                   "ttft_s_p50", "ttft_s_p90", "tpot_ms_mean", "tpot_ms_p50", "tpot_ms_p90")


def _turn_stats(ev: List[dict]) -> Dict[str, float]:
    """From the engine's turn_stats events (one per unit, after each turn_end):
    ttft = lock wait + KV wait + prefill, the time to the first token of a turn, e.g. the turn after
    a tool; tpot = decode time per generated token after the first, per turn (mean: all turns'
    decode time over all their tokens). NaN when the log has none (mock engine, older logs)."""
    turns: Dict[tuple, Dict[str, float]] = {}
    ends: Dict[int, int] = defaultdict(int)
    for e in ev:
        s = e.get("session")
        if e["event"] == "turn_end" and s is not None:
            ends[s] += 1
        elif e["event"] == "turn_stats" and s is not None and e.get("unit"):
            turns.setdefault((s, ends[s]), {})[e["unit"]] = float(e["value"])
    rows = list(turns.values())
    nan = float("nan")

    def col(unit):
        return [r[unit] for r in rows if unit in r]

    def mean(xs):
        return round(statistics.fmean(xs), 4) if xs else nan

    ttft = [r.get("lock_wait_s", 0.0) + r.get("wait_kv_s", 0.0) + r["prefill_s"]
            for r in rows if "prefill_s" in r]
    tpot = [1000.0 * r["decode_s"] / r["decode_tokens"]
            for r in rows if r.get("decode_tokens") and "decode_s" in r]
    dec_s, dec_n = sum(col("decode_s")), sum(col("decode_tokens"))
    out = {
        "lock_wait_s_mean": mean(col("lock_wait_s")),
        "wait_kv_s_mean": mean(col("wait_kv_s")),
        "wait_kv_s_max": round(max(col("wait_kv_s")), 4) if col("wait_kv_s") else nan,
        "prefill_s_mean": mean(col("prefill_s")),
        "ttft_s_p50": round(_pct(ttft, 0.5), 4),
        "ttft_s_p90": round(_pct(ttft, 0.9), 4),
        "tpot_ms_mean": round(1000.0 * dec_s / dec_n, 3) if dec_n else nan,
        "tpot_ms_p50": round(_pct(tpot, 0.5), 3),
        "tpot_ms_p90": round(_pct(tpot, 0.9), 3),
    }
    assert tuple(out) == TURN_STATS_COLS
    return out


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    for p in argv:
        with open(p) as f:
            row = summarize(f)
        print(p + ": " + ", ".join(f"{k}={v}" for k, v in row.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
