#!/usr/bin/env python3
"""Scheduler overhead from the event logs of real runs (R1; #19 "overhead per event", #77).

    python bench/sched_overhead.py results/<queue>/                 # every events*.jsonl below
    python bench/sched_overhead.py a.jsonl b.jsonl --csv $JOB_DIR/sched_overhead.csv

No new instrumentation: it reads what the driver, the scheduler and both sides already log
(src/interfaces.py EVENTS, one JSON object per line with a wall-clock time `t`). Per tool call of a
session s (driver tool_start at t0, tool_end at t1, s's next turn_start at t2):

  start_ms    t0 -> the last scheduler decision of s for that tool start (units tool_cores,
              expert_threads, kv_offload_mb, static) within --window after t0. The decisions are
              emitted inside on_tool_start, so this is a lower bound of its time on the tool's path.
  end_ms      t1 -> the last expert_threads decision of s within --window: on_tool_end's CPU part.
  resume_ms   t1 -> t2: everything between the tool's end and the session's next turn (on_tool_end,
              reading the tool output, building the message). Compare policies: static does no
              scheduling, so the difference of the medians is the scheduler's share.
  restore_ms  for a turn after s's KV was offloaded: 0 when the KV was back before t2; else t2 ->
              s's kv_prefetch_done before that turn's turn_end (the engine waits for it before
              decoding, without holding the model lock, so only s waits). This is what bringing the
              KV back costs.

Plus the durations of the GPU side's own jobs (start -> done events, measured from the job's start
in the worker, so without the time it waited behind an earlier job): kv offload, kv prefetch and
cache resize. They run on a worker thread, off the sessions' path. Notes (R2, #78):
- The MB of kv_offload_done / kv_prefetch_done is what was copied, the pages that hold tokens (about
  31 KB per token), not the reservation. A prefetch also allocates and zero-fills the whole
  reservation (486 MiB at 16384 tokens), so its time has a floor that does not follow the MB.
- First-time costs (a session's first offload allocates its pinned host buffer; a process's first
  resize) hide behind the medians: the *_max columns show them.
- A resize really happened when its done event carries the requested slot count. With
  tool_aware_gpu off, and after a failed growth, done carries the old count: those are in
  resize_calls but not in resizes or resize_ms.

The policy and tag of a log come from the summary.csv next to it (the driver writes one row per run,
with the log path), else from its decisions. Rows: one per log; with --csv they are appended.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

START_UNITS = {"tool_cores", "expert_threads", "kv_offload_mb", "static"}
COLUMNS = ["log", "policy", "tag", "sessions", "tools",
           "start_ms_p50", "start_ms_p99", "start_ms_max",
           "end_ms_p50", "end_ms_p99", "end_ms_max",
           "resume_ms_p50", "resume_ms_p90", "resume_ms_max",
           "restore_turns", "restore_waited", "restore_ms_p50", "restore_ms_max",
           "offloads", "offload_ms_p50", "offload_ms_max",
           "prefetches", "prefetch_ms_p50", "prefetch_ms_max", "prefetch_mb_p50",
           "resize_calls", "resizes", "resize_ms_p50", "resize_ms_max"]


def pct(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def r(x: Optional[float], nd: int = 2):
    return None if x is None else round(x, nd)


def load(lines: Iterable[str]) -> List[dict]:
    ev = [json.loads(x) for x in lines if x.strip()]
    ev.sort(key=lambda e: e["t"])          # threads may write slightly out of order
    return ev


def pair_durations(ev: List[dict], start: str, done: str, by_session: bool) -> List[tuple]:
    """(seconds, value of the start event, value of the done event) for each start -> done, in
    order (per session if asked)."""
    open_: Dict[object, List[dict]] = defaultdict(list)
    out = []
    for e in ev:
        key = e.get("session") if by_session else None
        if e["event"] == start:
            open_[key].append(e)
        elif e["event"] == done and open_[key]:
            st = open_[key].pop(0)
            out.append((e["t"] - st["t"], st.get("value"), e.get("value")))
    return out


def ms(xs: List[float]) -> List[float]:
    return [x * 1e3 for x in xs]


def analyse(ev: List[dict], window: float = 0.5, policy: str = "") -> dict:
    """policy "reactive": no start_ms (it does nothing at a tool start; its offloads come from the
    memory monitor, also when one happens to follow a tool start)."""
    by_s: Dict[int, List[dict]] = defaultdict(list)
    for e in ev:
        if e.get("session") is not None:
            by_s[e["session"]].append(e)
    start_ms, end_ms, resume_ms, restore_ms = [], [], [], []
    restore_turns = 0
    for s, es in by_s.items():
        away = False            # the KV is off the GPU now
        was_away = False        # it was off the GPU at some point since the last turn
        offloading = False      # an offload job of s has started and not finished
        for i, e in enumerate(es):
            if e["src"] == "gpu" and e["event"] == "kv_offload_start":
                offloading = True
            if e["src"] == "gpu" and e["event"] == "kv_offload_done":
                offloading = False
                if (e.get("value") or 0) > 0:
                    away = was_away = True
            if e["src"] == "gpu" and e["event"] == "kv_prefetch_done":
                away = False
            if e["src"] != "driver":
                continue
            if e["event"] == "tool_start":
                t0 = e["t"]
                end_at = next((x["t"] for x in es[i + 1:] if x["src"] == "driver" and x["event"] == "tool_end"),
                              float("inf"))
                d = [x["t"] for x in es[i + 1:] if x["src"] == "sched" and x["event"] == "decision"
                     and x.get("unit") in START_UNITS and x["t"] - t0 <= window and x["t"] <= end_at]
                if d and policy != "reactive":
                    start_ms.append((max(d) - t0) * 1e3)
            elif e["event"] == "tool_end":
                t1 = e["t"]
                nxt = next((x for x in es[i + 1:] if x["src"] == "driver" and x["event"] == "turn_start"), None)
                t2 = nxt["t"] if nxt else float("inf")
                d = [x["t"] for x in es[i + 1:] if x["src"] == "sched" and x["event"] == "decision"
                     and x.get("unit") == "expert_threads" and x["t"] - t1 <= window and x["t"] <= t2]
                if d:
                    end_ms.append((max(d) - t1) * 1e3)
                if nxt:
                    resume_ms.append((t2 - t1) * 1e3)
            elif e["event"] == "turn_start":
                # the KV left since the last turn (done, or a real offload still on its way)
                # still running at the turn start: its done event is the next one (0 MB: GPU side off)
                in_flight = offloading and (next((x.get("value") or 0 for x in es[i + 1:]
                                                  if x["event"] == "kv_offload_done"), 0) > 0)
                left = was_away or away or in_flight
                was_away = False
                if not left:
                    continue
                restore_turns += 1
                if not away and not in_flight:        # it left and came back before the turn
                    restore_ms.append(0.0)
                    continue
                t2 = e["t"]
                end = next((x["t"] for x in es[i + 1:] if x["src"] == "driver" and x["event"] == "turn_end"),
                           float("inf"))
                done = next((x["t"] for x in es[i + 1:] if x["event"] == "kv_prefetch_done" and x["t"] <= end),
                            None)
                if done is not None:                  # none: the log ends before the KV came back
                    restore_ms.append((done - t2) * 1e3)
    off = pair_durations(ev, "kv_offload_start", "kv_offload_done", True)
    pre = pair_durations(ev, "kv_prefetch_start", "kv_prefetch_done", True)
    rsz = pair_durations(ev, "cache_resize_start", "cache_resize_done", False)
    moved_off = [d for d, _, v in off if (v or 0) > 0]        # tool_aware_gpu off logs 0 MB "moves"
    moved_pre = [(d, v) for d, _, v in pre if (v or 0) > 0]
    real_rsz = [d for d, want, got in rsz if want is not None and got == want]
    return {
        "sessions": len({e["session"] for e in ev if e["src"] == "driver" and e.get("session") is not None}),
        "tools": sum(1 for e in ev if e["src"] == "driver" and e["event"] == "tool_start"),
        "start_ms_p50": r(pct(start_ms, .5), 3), "start_ms_p99": r(pct(start_ms, .99), 3),
        "start_ms_max": r(max(start_ms) if start_ms else None, 3),
        "end_ms_p50": r(pct(end_ms, .5), 3), "end_ms_p99": r(pct(end_ms, .99), 3),
        "end_ms_max": r(max(end_ms) if end_ms else None, 3),
        "resume_ms_p50": r(pct(resume_ms, .5)), "resume_ms_p90": r(pct(resume_ms, .9)),
        "resume_ms_max": r(max(resume_ms) if resume_ms else None),
        "restore_turns": restore_turns, "restore_waited": sum(1 for x in restore_ms if x > 0),
        "restore_ms_p50": r(pct(restore_ms, .5)), "restore_ms_max": r(max(restore_ms) if restore_ms else None),
        "offloads": len(moved_off), "offload_ms_p50": r(pct(ms(moved_off), .5)),
        "offload_ms_max": r(max(ms(moved_off), default=None)),
        "prefetches": len(moved_pre), "prefetch_ms_p50": r(pct(ms([d for d, _ in moved_pre]), .5)),
        "prefetch_ms_max": r(max(ms([d for d, _ in moved_pre]), default=None)),
        "prefetch_mb_p50": r(pct([v for _, v in moved_pre], .5), 1),
        "resize_calls": len(rsz), "resizes": len(real_rsz), "resize_ms_p50": r(pct(ms(real_rsz), .5)),
        "resize_ms_max": r(max(ms(real_rsz), default=None)),
    }


def infer_policy(ev: List[dict], at_start_s: float = 0.05) -> str:
    """A guess from the decisions, only when no summary.csv names the policy (every queue job has
    one: the driver writes it to $JOB_DIR). reactive also offloads KV and resizes the cache, but never
    sets cores or threads; tool_aware's offload decision comes inside on_tool_start, within
    milliseconds of the tool start, while reactive's comes from a monitor polling every poll_s.
    tool_aware with use_estimates=false and the CPU side off would read as reactive."""
    dec = [e for e in ev if e["src"] == "sched" and e["event"] == "decision"]
    units = {e.get("unit") for e in dec}
    if "static" in units:
        return "static"
    if units & {"tool_cores", "expert_threads"}:
        return "tool_aware"
    starts = [(e.get("session"), e["t"]) for e in ev if e["src"] == "driver" and e["event"] == "tool_start"]
    for e in dec:                          # tool_aware with the CPU side off: offload at a tool start
        if e.get("unit") == "kv_offload_mb" and any(s == e.get("session") and 0 <= e["t"] - t <= at_start_s
                                                    for s, t in starts):
            return "tool_aware"
    if units & {"cache_slots", "kv_offload_mb"}:
        return "reactive"
    return "?"


def summary_row(log: Path) -> Optional[dict]:
    """The driver's summary.csv row for this log (same folder, same file name in its `log` column)."""
    f = log.parent / "summary.csv"
    if not f.exists():
        return None
    try:
        for row in csv.DictReader(open(f, encoding="utf-8")):
            if Path(row.get("log", "")).name == log.name:
                return row
    except (OSError, csv.Error):
        pass
    return None


def find_logs(paths: List[str]) -> List[Path]:
    out = []
    for p in map(Path, paths):
        out += sorted(p.rglob("events*.jsonl")) if p.is_dir() else [p]
    return out


def fmt(v) -> str:
    return "-" if v is None else str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="event logs (.jsonl) or folders searched for events*.jsonl")
    ap.add_argument("--window", type=float, default=0.5, help="seconds after an event to look for its decisions")
    ap.add_argument("--csv", help="append one row per log")
    a = ap.parse_args(argv)
    logs = find_logs(a.paths)
    if not logs:
        print("no event logs found", file=sys.stderr)
        return 1
    rows = []
    for log in logs:
        ev = load(open(log, encoding="utf-8"))
        if not ev:
            continue
        srow = summary_row(log) or {}
        row = {"log": str(log), "policy": srow.get("policy") or infer_policy(ev), "tag": srow.get("tag", "")}
        row.update(analyse(ev, a.window, row["policy"]))
        rows.append(row)
    show = ["policy", "tag", "sessions", "tools", "start_ms_p50", "start_ms_max", "end_ms_p50", "end_ms_max",
            "resume_ms_p50", "resume_ms_p90", "restore_waited", "restore_ms_p50", "restore_ms_max",
            "prefetch_ms_p50", "prefetch_ms_max", "prefetch_mb_p50", "offload_ms_p50", "offload_ms_max",
            "resizes", "resize_ms_p50", "resize_ms_max"]
    print("| " + " | ".join(show) + " |")
    print("|" + "---|" * len(show))
    for row in rows:
        print("| " + " | ".join(fmt(row[k]) for k in show) + " |")
    by_pol = defaultdict(list)
    for row in rows:
        if row["resume_ms_p50"] is not None:
            by_pol[row["policy"]].append(row["resume_ms_p50"])
    if "static" in by_pol:
        base = statistics.median(by_pol["static"])
        for pol, xs in sorted(by_pol.items()):
            if pol != "static":
                print(f"\nresume gap, {pol} minus static (median of the logs' medians): "
                      f"{statistics.median(xs) - base:+.2f} ms")
    if a.csv:
        new = not os.path.exists(a.csv) or os.path.getsize(a.csv) == 0
        with open(a.csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
