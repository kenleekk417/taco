#!/usr/bin/env python
"""Weekly smoke test (issue #11): one trace, 2 sessions, all flags on, then checks on the event log.

    bash bench/smoke_test.sh                    # configs/smoke_test.yaml, real model
    bash bench/smoke_test.sh --engine mock      # no GPU, no model: checks the harness only
    python bench/smoke_test.py --check LOG.jsonl                        # check the log of any driver run
    python bench/smoke_test.py --check LOG.jsonl --trace T.json --sessions 2   # ... without its .diag.json

R4 runs it before every Saturday meeting and brings the report (docs/workflow.md, "Weekly
integration"). The sessions are replayed by R3's driver (src/driver/driver.py): the trace once per
session (--copies), all sessions at the same time (--parallel), each in its own copy of the trace's
toy repo, with the config's flags as --set. The driver runs in a child process, so a replay that
hangs is stopped after max_load_s + max_wall_s and the report is still written. Everything goes to
one event log (workflow section 2.2). The checks read only that log, so `--check` works the same on
the log of any driver run, for example one from a run queue; the trace, the sessions and the flags
then come from the driver's diagnosis file next to the log, if it is there.

What the checks expect follows the scheduler's rules (src/scheduler/policies.py): tool_aware leaves
a tool shorter than min_tool_s alone, and moves a session's KV only for a tool of at least
min_offload_s while another session is active. A trace whose tools are all shorter cannot show
those events, and the mock engine has no GPU side: such a check says SKIP with the reason, not FAIL.
"""
import argparse
import datetime
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
from collections import Counter
from pathlib import Path

import tool_slowdown as ts      # bench/ is on sys.path when this file runs as a script

REPO = ts.REPO
sys.path.insert(0, str(REPO))
from src import interfaces as itf                           # noqa: E402
from src.driver.trace import load_trace                     # noqa: E402
from src.scheduler.policies import SchedulerConfig          # noqa: E402
from src.scheduler.summarize import summarize               # noqa: E402

SRCS = {"driver", "sched", "cpu", "gpu", "bench", "engine"}
# events that show a flag did something; overlap_copies is not visible in the log (R2's bench_kv_move)
FLAG_EVENTS = {"tool_aware_cpu": {"expert_threads_set"},
               "tool_aware_gpu": {"kv_offload_start", "kv_offload_done", "kv_prefetch_start",
                                  "kv_prefetch_done", "cache_resize_start", "cache_resize_done"}}


def log(msg: str) -> None:
    print(f"[smoke {datetime.datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def in_repo(p: Path) -> str:
    """The path relative to the repo root, if it is inside."""
    try:
        return str(p.resolve().relative_to(REPO.resolve()))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------------------------
# The driver (src/driver/driver.py), in a child process
# ---------------------------------------------------------------------------------------------
def driver_argv(cfg: dict, trace: Path, sessions: int, engine: str, log_path: Path, cpu_infer: int) -> list:
    """Arguments of `python -m src.driver.driver` for this config."""
    argv = [str(trace), "--copies", str(sessions), "--parallel", "--engine", engine,
            "--log", str(log_path), "--tool-timeout", str(float(cfg["tool_timeout_s"]))]
    for k, v in (cfg.get("flags") or {}).items():
        argv += ["--set", f"{k}={str(v).lower() if isinstance(v, bool) else v}"]
    if engine == "hybrimoe":        # the model's settings: the mock engine refuses them
        argv += ["--cpu_infer", str(cpu_infer), "--cache_size", str(cfg["cache_size"]),
                 "--prefetch_size", str(cfg["prefetch_size"]), "--max_new_tokens", str(cfg["decode_tokens"])]
    return argv


def stop_on_nan(generate):
    """generate() that raises when a reply is only token id 0. A model with NaN logits answers like
    that (tests/golden/README.md), and its replay would look fine in the event log."""
    def checked(session_id, messages):
        text, ids = generate(session_id, messages)
        if len(ids) >= 8 and not any(ids):
            raise RuntimeError(f"the model generated {len(ids)} x token id 0 (NaN; see "
                               "tests/golden/README.md)")
        return text, ids
    return checked


def add_nan_stop(eng) -> None:
    """Make eng.load_engine (src/driver/engine.py) return engines whose generate() stops on NaN."""
    load = eng.load_engine

    def load_checked(*a, **kw):
        engine = load(*a, **kw)
        engine.generate = stop_on_nan(engine.generate)
        return engine
    eng.load_engine = load_checked


def drive(argv: list) -> int:
    """The child process: R3's driver, with the NaN stop around the real engine."""
    import src.driver.driver as drv
    if arg_after(argv, "--engine") == "hybrimoe":
        import src.driver.engine as eng     # the driver reads load_engine from it when it starts
        add_nan_stop(eng)
    return drv.main(argv)


def run_driver(argv: list, timeout_s: float) -> list:
    """Run the driver in its own process group; returns its errors (none: it finished)."""
    p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--drive", json.dumps(argv)],
                         cwd=REPO, start_new_session=True)
    try:
        rc = p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):       # the group: the tools it started too
            try:
                os.killpg(p.pid, sig)
                p.wait(timeout=20)
                break
            except ProcessLookupError:
                break
            except subprocess.TimeoutExpired:
                continue
        return [f"not finished after {timeout_s:.0f} s (max_load_s + max_wall_s): stopped"]
    return [] if rc == 0 else [f"the driver ended with exit code {rc}"]


def read_diag(log_path: Path) -> dict:
    """The driver's diagnosis JSON next to the log; {} if there is none."""
    try:
        with open(str(log_path) + ".diag.json", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def arg_after(argv: list, name: str, default=None):
    return argv[argv.index(name) + 1] if name in argv[:-1] else default


def diag_run(diag: dict):
    """(trace paths, copies, engine) of the run a diagnosis file describes; (None, None, None)
    without one. The driver's defaults: one copy, the mock engine."""
    argv = [str(a) for a in diag.get("argv") or []]
    if not argv:
        return None, None, None
    traces = []
    for a in argv:              # the driver's traces come first
        if a.startswith("--"):
            break
        traces.append(a)
    return traces, int(arg_after(argv, "--copies", 1)), arg_after(argv, "--engine", "mock")


# ---------------------------------------------------------------------------------------------
# Checks on the event log
# ---------------------------------------------------------------------------------------------
def read_log(path: Path):
    events, bad = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                e = json.loads(line)
                ok = (isinstance(e.get("t"), (int, float)) and e.get("src") in SRCS
                      and e.get("event") in itf.EVENTS
                      and (e.get("session") is None or isinstance(e.get("session"), int)))
            except ValueError:
                ok = False
            (events.append(e) if ok else bad.append(i))
    return sorted(events, key=lambda e: e["t"]), bad


def expected_driver(trace) -> list:
    seq = []
    for t in trace.turns:
        seq += ["turn_start", "turn_end"] + (["tool_start", "tool_end"] if t.tool is not None else [])
    return seq


def intervals(evs, start, end):
    out, t0 = [], None
    for e in evs:
        if e["event"] == start:
            t0 = e["t"]
        elif e["event"] == end and t0 is not None:
            out.append((t0, e["t"]))
            t0 = None
    return out


def tools_of(drv: list) -> list:
    """One session's tool calls as (start, end, estimated seconds) from its driver events."""
    out, cur = [], None
    for e in drv:
        if e["event"] == "tool_start":
            cur = (e["t"], float(e.get("value") or 0.0))
        elif e["event"] == "tool_end" and cur is not None:
            out.append((cur[0], e["t"], cur[1]))
            cur = None
    return out


def check(events, bad_lines, traces, flags, engine, driver_errors=None):
    """Returns [(check, PASS|FAIL|WARN|SKIP, detail)]. `traces`: one loaded trace per session.
    `driver_errors`: what run_driver() reported; None when only a log is checked."""
    res = []
    n = len(traces)
    drv = {s: [e for e in events if e["src"] == "driver" and e["session"] == s] for s in range(n)}
    tools = {s: tools_of(drv[s]) for s in range(n)}
    policy = flags.get("scheduler_policy") or "static"
    min_tool = float(flags.get("min_tool_s", SchedulerConfig.min_tool_s))
    min_off = float(flags.get("min_offload_s", SchedulerConfig.min_offload_s))
    has_gpu = engine != "mock"

    if driver_errors is not None:
        res.append(("driver ran", "FAIL" if driver_errors else "PASS",
                    "; ".join(driver_errors) or f"{n} sessions finished"))
    res.append(("log format", "FAIL" if bad_lines else "PASS",
                f"bad lines {bad_lines[:10]}" if bad_lines else f"{len(events)} events, all valid"))

    msgs = []
    for s in range(n):
        got, exp = [e["event"] for e in drv[s]], expected_driver(traces[s])
        if got != exp:
            i = next((k for k, (a, b) in enumerate(zip(got, exp)) if a != b), min(len(got), len(exp)))
            msgs.append(f"session {s}: event {i} is {got[i] if i < len(got) else 'missing'}, "
                        f"expected {exp[i] if i < len(exp) else 'nothing'}")
    stray = sorted({e["session"] for e in events if e["src"] == "driver"} - set(range(n)), key=str)
    if stray:
        msgs.append(f"driver events for unknown sessions {stray}")
    res.append(("event order", "FAIL" if msgs else "PASS",
                "; ".join(msgs) or "every session: turn_start, turn_end, tool_start, tool_end as in the trace"))

    codes = {s: [int(e["value"]) for e in drv[s] if e["event"] == "tool_end" and e.get("value") is not None]
             for s in range(n)}
    by_trace = {}                   # sessions that replay the same trace must agree
    for s in range(n):
        by_trace.setdefault(traces[s].name, set()).add(tuple(codes[s]))
    same = all(len(v) == 1 for v in by_trace.values())
    if not same:
        detail = f"sessions of one trace differ: {codes}"
    elif len(by_trace) == 1:
        failing = [f"tool {i + 1} exit {c}" for i, c in enumerate(codes[0]) if c != 0]
        detail = f"{codes[0]} in every session" + (f" (non-zero: {', '.join(failing)})" if failing else "")
    else:
        detail = "; ".join(f"{name}: {list(next(iter(v)))}" for name, v in by_trace.items())
    res.append(("tool exit codes", "PASS" if same else "FAIL", detail))

    # tool_aware decides at a tool's start: cores for a tool of min_tool_s or more (CPU side), the
    # KV for one of min_offload_s or more (GPU side). A shorter tool gets no decision, by design.
    need = (min_tool if flags.get("tool_aware_cpu") else
            min_off if flags.get("tool_aware_gpu") and has_gpu else None)
    if policy != "tool_aware":
        res.append(("scheduler decisions", "SKIP", f"{policy} policy: no decision per tool"))
    elif need is None:
        res.append(("scheduler decisions", "SKIP", "tool_aware with no side that decides at a tool's start "
                    "(tool_aware_cpu off" + ("" if has_gpu else "; the mock engine has no GPU side") + ")"))
    else:
        long_tools = [(s, t0, t1) for s in range(n) for t0, t1, est in tools[s] if est >= need]
        short = sum(len(tools[s]) for s in range(n)) - len(long_tools)
        miss = [f"s{s}@{t0:.0f}" for s, t0, t1 in long_tools
                if not any(e["src"] == "sched" and e["event"] == "decision" and e["session"] == s
                           and t0 <= e["t"] <= t1 for e in events)]
        if not long_tools:
            res.append(("scheduler decisions", "SKIP", f"no tool of at least {need:g} s in the trace"))
        else:
            res.append(("scheduler decisions", "FAIL" if miss else "PASS",
                        f"no decision during tool {miss[:5]}" if miss else
                        f"a decision during each of the {len(long_tools)} tools of at least {need:g} s"
                        + (f" ({short} shorter ones need none)" if short else "")))

    if n < 2:
        res.append(("sessions overlap", "SKIP", "one session"))
    else:
        ov = 0.0
        for a in range(n):
            for b in range(n):
                if a != b:
                    for g0, g1 in intervals(drv[a], "turn_start", "turn_end"):
                        for u0, u1, _est in tools[b]:
                            ov += max(0.0, min(g1, u1) - max(g0, u0))
        res.append(("sessions overlap", "PASS" if ov > 0 else "WARN",
                    f"{ov:.{1 if ov >= 0.1 else 4}f} s of generation ran while another session's tool ran" if ov > 0
                    else "no generation during another session's tool (tools too short?)"))

    counts = Counter(e["event"] for e in events)
    ests = [est for s in range(n) for _t0, _t1, est in tools[s]]
    for flag, evs in FLAG_EVENTS.items():
        if not flags.get(flag):
            continue
        seen = {e: counts[e] for e in sorted(evs) if counts[e]}
        if policy != "tool_aware":
            why = f"{policy} policy: does not act on every tool"
        elif flag == "tool_aware_cpu":
            why = None if any(e >= min_tool for e in ests) else f"no tool of at least {min_tool:g} s in the trace"
        elif not has_gpu:
            why = "the mock engine has no GPU side"
        elif n < 2:
            why = "one session: its KV stays on the GPU"
        else:
            why = None if any(e >= min_off for e in ests) else f"no tool of at least {min_off:g} s in the trace"
        res.append((flag, "PASS" if seen else "SKIP" if why else "FAIL",
                    f"events {seen}" if seen else why or "no events"))
    if flags.get("overlap_copies"):
        res.append(("overlap_copies", "SKIP", "not visible in the event log (src/gpu/bench_kv_move.py measures it)"))
    return res


def report(res, events, n: int, header: dict) -> str:
    lines = [f"# Smoke test {header.pop('date')}", ""]
    lines += [f"- {k}: {v}" for k, v in header.items()]
    lines += ["", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {c} | {s} | {d} |" for c, s, d in res]
    lines += ["", "| Session | Turns | Generate s | Tools | Tool s | Exit codes |", "|---|---|---|---|---|---|"]
    for s in range(n):
        drv = [e for e in events if e["src"] == "driver" and e["session"] == s]
        gen = intervals(drv, "turn_start", "turn_end")
        tools = tools_of(drv)
        codes = [int(e["value"]) for e in drv if e["event"] == "tool_end" and e.get("value") is not None]
        lines.append(f"| {s} | {len(gen)} | {sum(b - a for a, b in gen):.1f} | {len(tools)} | "
                     f"{sum(b - a for a, b, _est in tools):.1f} | {codes} |")
    counts = Counter(f"{e['src']}.{e['event']}" for e in events)
    lines += ["", "Events: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    if events:
        row = summarize(json.dumps(e) for e in events)
        keys = ("wall_s", "turn_s_p50", "turn_s_p90", "tool_s_mean", "decisions", "expert_thread_changes",
                "kv_offloads", "kv_prefetches", "cache_resizes", "gpu_errors", "tool_errors", "tool_timeouts")
        lines += ["", "Summary (src/scheduler/summarize.py): " + ", ".join(f"{k} {row[k]}" for k in keys if k in row)]
    worst = "FAIL" if any(s == "FAIL" for _, s, _ in res) else "PASS"
    lines += ["", f"**{worst}**" + (" (with warnings)" if worst == "PASS" and any(s == "WARN" for _, s, _ in res) else "")]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(REPO / "configs" / "smoke_test.yaml"))
    ap.add_argument("--engine", choices=["hybrimoe", "mock"], default="hybrimoe")
    ap.add_argument("--log", help="event log to write (.jsonl, never overwritten)")
    ap.add_argument("--report", help="also write the report (markdown) here")
    ap.add_argument("--trace", help="override the config's trace (with --check: the log's trace)")
    ap.add_argument("--sessions", type=int, help="override the config's sessions (with --check: the log's)")
    ap.add_argument("--check", metavar="LOG", help="only check an existing event log")
    ap.add_argument("--drive", metavar="ARGV_JSON", help=argparse.SUPPRESS)    # the child process
    args = ap.parse_args()
    if args.drive:
        sys.exit(drive(json.loads(args.drive)))

    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    flags = cfg.get("flags") or {}
    engine, names, copies = args.engine, [args.trace or cfg["trace"]], args.sessions or int(cfg["sessions"])
    diag = read_diag(Path(args.check)) if args.check else {}
    if diag:        # the checked run's own traces, sessions, engine and flags
        d_names, d_copies, engine = diag_run(diag)
        names = [args.trace] if args.trace else d_names
        copies = args.sessions or d_copies
        flags = diag.get("config") or flags
    paths = [p if p.is_absolute() else REPO / p for p in map(Path, names)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        sys.exit(f"trace not found: {', '.join(missing)}")
    traces = [load_trace(p) for p in paths] * copies       # the driver's session order
    n = len(traces)
    shown = "+".join(in_repo(p) for p in paths)
    header = dict(date=datetime.datetime.now().isoformat(timespec="seconds"),
                  machine=os.environ.get("MACHINE") or socket.gethostname().split(".")[0], commit=ts.git_commit(),
                  trace=shown, sessions=n, flags=";".join(f"{k}={v}" for k, v in sorted(flags.items())))

    if args.check:
        events, bad = read_log(Path(args.check))
        header.update(mode=f"check only: {args.check}" + ("" if diag else " (no .diag.json next to it)"),
                      engine=engine)
        res = check(events, bad, traces, flags, engine)
    else:
        if not args.log:
            ap.error("--log is required unless --check")
        ts.require_linux()
        out = Path(args.log)
        if out.exists():
            sys.exit(f"{out} exists; logs are never overwritten")
        out.parent.mkdir(parents=True, exist_ok=True)
        phys = ts.physical_cores(os.sched_getaffinity(0))
        ci = cfg["cpu_infer"]
        cpu_infer = min(10, phys) if str(ci) == "auto" else int(ci)
        argv = driver_argv(cfg, paths[0], n, engine, out, cpu_infer)
        limit = float(cfg["max_load_s"]) + float(cfg["max_wall_s"])
        log(f"{n} sessions, trace {shown}, engine {engine}, stopped after {limit:.0f} s at the latest")
        log("python -m src.driver.driver " + " ".join(shlex.quote(a) for a in argv))
        errors = run_driver(argv, limit)
        diag = read_diag(out)
        if diag.get("error"):
            errors.append(str(diag["error"])[:300])
        at = {p["phase"]: p["t_s"] for p in diag.get("phases") or []}
        header.update(engine=engine + (f" (cpu_infer {cpu_infer}, cache_size {cfg['cache_size']}, "
                                       f"{cfg['decode_tokens']} tokens per turn)" if engine == "hybrimoe" else ""),
                      driver="src/driver/driver.py, in a child process",
                      load_s=f"{at['parts'] - at['load']:.0f}" if "parts" in at and "load" in at else "?",
                      wall_s=f"{at['done'] - at['run']:.0f}" if "done" in at and "run" in at else "?",
                      log=str(out))
        events, bad = read_log(out) if out.exists() else ([], [])
        res = check(events, bad, traces, flags, engine, driver_errors=errors)

    text = report(res, events, n, header)
    print(text)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
    sys.exit(1 if any(s == "FAIL" for _, s, _ in res) else 0)


if __name__ == "__main__":
    main()
