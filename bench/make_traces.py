#!/usr/bin/env python3
"""Make variants of a trace for runs 4 and 5 (R1; docs/proposals/runs45.md).

    python bench/make_traces.py scale-est  bench/traces/build_c.json 0.5  -o $JOB_DIR/t.json
    python bench/make_traces.py swap-tools bench/traces/build_c.json wait -o $JOB_DIR/t.json
    python bench/make_traces.py share      bench/traces/build_c.json 0.25 --decode-s 240 -o $JOB_DIR/t.json
    python bench/make_traces.py nice       bench/traces/build_c_heavy.json 19 -o $JOB_DIR/t.json

The prompts never change, so the model does the same decoding in every variant; only the tools do.

scale-est    Every est_seconds times FACTOR; the commands are unchanged. Wrong estimates for the
             scheduler (A: is tool_aware still right when the estimate is off?).
swap-tools   Every tool becomes one of a kind with the same length (its est_seconds, measured on the
             machine by bench/measure_tools.py), B: does it depend on the kind of tool?
               wait  `sleep S`: no CPU at all (network, CI, a human)
               mem   memory-bandwidth stressor, `-j JOBS` workers (bench/stressors.py vm)
               cpu   CPU stressor, `-j JOBS` workers (bench/stressors.py cpu)
             Tools shorter than --min-stressor-s (1 s) become `sleep S` in every kind: starting a
             Python stressor takes a good part of a second.
share        The tool lengths scaled, in the input trace's proportions, so that one session spends
             SHARE of its time in tools: tools / (tools + DECODE_S) = SHARE, where DECODE_S is the
             seconds one session spends in model turns (from the event logs of a real run). Each
             tool becomes the kind given by --kind (default cpu), C: gain against the tool share.

The stressors are written with `-j N` so the scheduler gives them N cores, as it does for
`make -j N` (src/scheduler/policies.py, tool_cores_wanted). They are called by absolute path, with
the Python that made the trace, because tools run in a copy of the trace's repo and `python` may not
be on PATH; generate the trace on the machine that runs it
(inside the queue job, into $JOB_DIR). The output is checked with src/driver/trace.py.
nice         Every tool command runs under `nice --adjustment=N` (19: lowest priority), so the
             kernel's scheduler favours decoding over the tool on shared CPUs; lengths unchanged.
node         Every tool command runs under `numactl --cpunodebind=N --membind=N`: on the other
             socket's cores and memory (R5's server: node 1, CPUs 10-19,30-39), so it shares no L3,
             memory controller or turbo budget with the engine on node 0. For --policy static (a
             tool_aware policy's taskset would be overridden); lengths and estimates unchanged.
cores        Every tool command runs under `taskset -c LIST`: on a fixed set of CPUs for the whole run,
             a static cpuset (reviewer pm6Z's baseline). Run the engine with a CORES that leaves LIST
             out, so the tools and the experts never share a CPU. For --policy static, as node.
"""
from __future__ import annotations

import argparse
import copy
import re
import json
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.driver.trace import parse_trace  # noqa: E402

KINDS = ("wait", "mem", "cpu")


def tools(data: dict):
    return [t["tool"] for t in data["turns"] if t.get("tool")]


def tool_cmd(kind: str, seconds: float, jobs: int = 4, nbytes: str = "1G", min_stressor_s: float = 1.0) -> str:
    s = f"{round(seconds, 2):g}"
    if kind == "wait" or seconds < min_stressor_s:
        return f"sleep {s}"
    script = REPO / "bench" / "stressors.py"
    extra = f" --bytes {nbytes}" if kind == "mem" else ""
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script))} {'vm' if kind == 'mem' else 'cpu'} -j {jobs}{extra} --seconds {s}"


def note(data: dict, text: str) -> None:
    data["note"] = (data.get("note", "") + " " + text).strip()


def scale_est(data: dict, factor: float) -> dict:
    if factor <= 0:
        raise ValueError("factor must be > 0")
    out = copy.deepcopy(data)
    for t in tools(out):
        t["est_seconds"] = round(t.get("est_seconds", 0.0) * factor, 3)
    out["session"] = f"{data['session']}_est_x{factor:g}"
    note(out, f"bench/make_traces.py scale-est {factor:g}: est_seconds times {factor:g}, commands unchanged.")
    return out


def swap_tools(data: dict, kind: str, jobs: int = 4, nbytes: str = "1G", min_stressor_s: float = 1.0) -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    out = copy.deepcopy(data)
    for t in tools(out):
        s = float(t.get("est_seconds", 0.0))
        t["cmd"] = tool_cmd(kind, s, jobs, nbytes, min_stressor_s)
    out["session"] = f"{data['session']}_{kind}"
    note(out, f"bench/make_traces.py swap-tools {kind}: every tool replaced by a {kind} tool of the same "
              f"length (est_seconds).")
    return out


def share(data: dict, target: float, decode_s: float, kind: str = "cpu", jobs: int = 4, nbytes: str = "1G",
          min_stressor_s: float = 1.0) -> dict:
    if not 0 < target < 1:
        raise ValueError("share must be between 0 and 1")
    if decode_s <= 0:
        raise ValueError("decode seconds must be > 0")
    out = copy.deepcopy(data)
    ts = tools(out)
    weights = [float(t.get("est_seconds", 0.0)) for t in ts]
    if not ts or sum(weights) <= 0:
        raise ValueError("the trace needs tools with est_seconds > 0")
    total = target / (1 - target) * decode_s
    for t, w in zip(ts, weights):
        s = total * w / sum(weights)
        t["est_seconds"] = round(s, 2)
        t["cmd"] = tool_cmd(kind, s, jobs, nbytes, min_stressor_s)
    out["session"] = f"{data['session']}_share{round(target * 100)}"
    note(out, f"bench/make_traces.py share {target:g}: {kind} tools, {total:.0f} s in all against "
              f"{decode_s:g} s of decoding, in the input's proportions.")
    return out


def renice(data: dict, adjustment: int) -> dict:
    """Every tool command runs under `nice --adjustment=N` (lower priority for N > 0; N < 0 needs root).
    The long form on purpose: `nice -n 19` would read as `-n 19` cores in tool_cores_wanted."""
    if not -20 <= adjustment <= 19:
        raise ValueError("adjustment must be between -20 and 19")
    out = copy.deepcopy(data)
    for t in tools(out):
        t["cmd"] = f"nice --adjustment={adjustment} sh -c {shlex.quote(t['cmd'])}"
    out["session"] = f"{data['session']}_nice{adjustment}"
    note(out, f"bench/make_traces.py nice {adjustment}: every tool command under nice --adjustment={adjustment}, "
              "lengths and estimates unchanged.")
    return out


def to_node(data: dict, node: int) -> dict:
    """Every tool command runs under `numactl --cpunodebind=NODE --membind=NODE`."""
    if node < 0:
        raise ValueError("node must be >= 0")
    out = copy.deepcopy(data)
    for t in tools(out):
        t["cmd"] = f"numactl --cpunodebind={node} --membind={node} sh -c {shlex.quote(t['cmd'])}"
    out["session"] = f"{data['session']}_node{node}"
    note(out, f"bench/make_traces.py node {node}: every tool command under numactl --cpunodebind={node} "
              f"--membind={node}, lengths and estimates unchanged.")
    return out


_CPU_LIST = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")


def to_cores(data: dict, cpus: str) -> dict:
    """Every tool command runs under `taskset -c CPUS` (a fixed cpuset for the tools)."""
    if not _CPU_LIST.match(cpus):
        raise ValueError(f"cpus must be a taskset -c list such as 3-8,23-28, not {cpus!r}")
    out = copy.deepcopy(data)
    for t in tools(out):
        t["cmd"] = f"taskset -c {cpus} sh -c {shlex.quote(t['cmd'])}"
    out["session"] = f"{data['session']}_cores{cpus.replace(',', '_')}"
    note(out, f"bench/make_traces.py cores {cpus}: every tool command under taskset -c {cpus}, "
              "lengths and estimates unchanged.")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scale-est", "swap-tools", "share", "nice", "node", "cores"):
        p = sub.add_parser(name)
        p.add_argument("trace")
        if name == "scale-est":
            p.add_argument("factor", type=float)
        elif name == "nice":
            p.add_argument("adjustment", type=int)
        elif name == "node":
            p.add_argument("node", type=int)
        elif name == "cores":
            p.add_argument("cpus", help="taskset -c list, e.g. 3-8,23-28")
        elif name == "swap-tools":
            p.add_argument("kind", choices=KINDS)
        else:
            p.add_argument("share", type=float)
            p.add_argument("--decode-s", type=float, required=True,
                           help="seconds one session spends in model turns (from a real run)")
            p.add_argument("--kind", choices=KINDS, default="cpu")
        if name not in ("scale-est", "nice", "node", "cores"):
            p.add_argument("--jobs", type=int, default=4, help="stressor workers (-j)")
            p.add_argument("--bytes", default="1G", help="per mem worker")
            p.add_argument("--min-stressor-s", type=float, default=1.0)
        p.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    data = json.loads(Path(a.trace).read_text())
    parse_trace(data, a.trace)                                  # the input is a valid trace
    if a.cmd == "scale-est":
        out = scale_est(data, a.factor)
    elif a.cmd == "nice":
        out = renice(data, a.adjustment)
    elif a.cmd == "node":
        out = to_node(data, a.node)
    elif a.cmd == "cores":
        out = to_cores(data, a.cpus)
    elif a.cmd == "swap-tools":
        out = swap_tools(data, a.kind, a.jobs, a.bytes, a.min_stressor_s)
    else:
        out = share(data, a.share, a.decode_s, a.kind, a.jobs, a.bytes, a.min_stressor_s)
    parse_trace(out, a.out)                                     # and so is the output
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    w = sum(float(t.get("est_seconds", 0)) for t in tools(out))
    print(f"[make_traces] {a.cmd}: {out['session']}, {len(tools(out))} tools, {w:.1f} s estimated -> {a.out}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
