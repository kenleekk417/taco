#!/usr/bin/env python
"""Check a bench/tool_under_decode.py CSV before anyone reads its numbers (R3). Exit 1 on a problem.

    python bench/check_tool_under_decode.py $JOB_DIR/tool_under_decode_same.csv [--rounds 5] [--tools build_j4,build_j10,vm4]

A run that does not crash can still measure the wrong thing; this catches the cases that only show
in the rows:
- every tool exited 0 (a failed make ends early and looks fast; 124 = it hit the timeout);
- every `decode` row decoded tokens meanwhile, at a plausible rate, and no `alone` row did;
- every tool has both conditions in every round (no missing or doubled row) and the expected tools;
- one placement and one engine per file, and the tool time is above `--min-tool-s` (a tool that
  finishes in a blink measures process start, not work).
Then prints the summary table (median over rounds).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def check(rows, rounds=None, tools=None, min_tool_s=1.0, min_tok_s=0.5):
    """List of problems (empty: the file is fine)."""
    bad = []
    if not rows:
        return ["no rows"]
    for key in ("placement", "engine"):
        vals = {r[key] for r in rows}
        if len(vals) != 1:
            bad.append(f"more than one {key} in one file: {sorted(vals)}")
    for r in rows:
        where = f"round {r['round']} {r['tool']} {r['condition']}"
        if r["tool_exit"] != "0":
            bad.append(f"{where}: tool exit {r['tool_exit']}")
        if float(r["tool_s"]) < min_tool_s:
            bad.append(f"{where}: tool took {float(r['tool_s']):.2f} s, under {min_tool_s} s")
        if r["condition"] == "decode":
            toks = int(r["decode_tokens"] or 0)
            rate = float(r["decode_tok_s"] or 0)
            if toks <= 0:
                bad.append(f"{where}: no token decoded while the tool ran")
            elif rate < min_tok_s:
                bad.append(f"{where}: {rate} tokens/s while the tool ran, under {min_tok_s}")
        elif r["condition"] == "alone":
            if r["decode_tokens"] not in ("", "0"):
                bad.append(f"{where}: tokens decoded in an alone row")
        else:
            bad.append(f"{where}: unknown condition")
    seen = Counter((r["round"], r["tool"], r["condition"]) for r in rows)
    for k, n in seen.items():
        if n > 1:
            bad.append(f"round {k[0]} {k[1]} {k[2]}: {n} rows")
    got_tools = sorted({r["tool"] for r in rows})
    if tools is not None and sorted(tools) != got_tools:
        bad.append(f"tools {got_tools}, expected {sorted(tools)}")
    got_rounds = sorted({int(r["round"]) for r in rows})
    if rounds is not None and got_rounds != list(range(rounds)):
        bad.append(f"rounds {got_rounds}, expected 0..{rounds - 1}")
    for rnd in got_rounds:
        for t in got_tools:
            for c in ("alone", "decode"):
                if (str(rnd), t, c) not in seen:
                    bad.append(f"round {rnd} {t} {c}: missing")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--rounds", type=int, help="expected measured rounds (the config's runs)")
    ap.add_argument("--tools", help="expected tools, comma-separated (the config's tools)")
    ap.add_argument("--min-tool-s", type=float, default=1.0)
    ap.add_argument("--min-tok-s", type=float, default=0.5)
    a = ap.parse_args(argv)
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    bad = check(rows, a.rounds, a.tools.split(",") if a.tools else None, a.min_tool_s, a.min_tok_s)
    for b in bad:
        print("FAIL: " + b)
    if not bad:
        import tool_under_decode as tud
        print(f"PASS: {len(rows)} rows, {a.csv}")
        print(tud.summary(a.csv))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
