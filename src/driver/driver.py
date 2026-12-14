"""Replay agent traces with real tools (R3, issue #5).

    python -m src.driver.driver bench/traces/toy_c.json --engine mock --log logs/toy.jsonl

Per turn of a session (docs/workflow.md 2.1; R3 checklist: turn_start -> turn_end ->
tool_start -> tool_end -> ...):

    turn_start   scheduler.on_turn_start   engine.generate   scheduler.on_turn_end   turn_end
    tool_start   cores = scheduler.on_tool_start(...)   cpu.run_tool(cmd, cwd, cores)
                 tool_end   scheduler.on_tool_end(exit_code)

The tool's output (stdout and stderr, last `max_tool_chars` characters) and exit code go
into the next user message, because the chat template has no separate tool role.

Each session works in its own copy of the trace's `repo` (a temporary folder, deleted at the end
unless keep_workspace), so tools that edit or build files (toy_c's `sed -i ... && make`) never
change the checkout, every replay starts from the same files, and two sessions of one trace do
not share a folder. A tool's `cwd` must lie inside `repo`. A trace without `repo` runs its tools
in place under repo_root.

Several sessions (#6): `run(..., parallel=True)` gives every session its own thread, started
`stagger_s` apart. They share one model: the engine's lock lets one session generate at a time, so
while one session runs a tool another one generates. `--copies N` replays every trace N times as
separate sessions. The engine is any object with `generate(session_id, messages)`: MockEngine for
tests, or the HybriMoE engine (src/driver/engine.py, --engine hybrimoe).
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from src.driver.trace import Trace, ToolCall, load_trace
from src.interfaces import CpuSide, EventLog, MockCpuSide, MockScheduler, Scheduler

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_EXIT = 124
TOOL_ERROR_EXIT = -1      # tool_end value when run_tool raised instead of returning a code


class Engine(Protocol):
    def generate(self, session_id: int, messages: List[Dict[str, str]]) -> Tuple[str, List[int]]: ...

    def end_session(self, session_id: int) -> None: ...


class MockEngine:
    """No model: answers with a fixed text derived from the conversation length, so replays are
    deterministic and the driver can be tested without a GPU."""

    def generate(self, session_id: int, messages: List[Dict[str, str]]) -> Tuple[str, List[int]]:
        n = len(messages)
        return f"[mock reply {n} for session {session_id}]", list(range(n, n + 8))

    def end_session(self, session_id: int) -> None:
        pass


@dataclass
class ToolResult:
    cmd: str
    exit_code: int
    output: str


@dataclass
class SessionResult:
    session_id: int
    trace: str
    messages: List[Dict[str, str]] = field(default_factory=list)
    tools: List[ToolResult] = field(default_factory=list)


@contextmanager
def session_workspace(trace: Trace, repo_root: Path, keep: bool = False):
    """Yield a function mapping a trace cwd to the folder the tool runs in.

    With trace.repo: copy it (without .git) to a new temporary folder and map cwd into the copy;
    the copy is deleted afterwards unless keep. Without trace.repo: cwd under repo_root, in place."""
    if trace.repo is None:
        yield lambda cwd: (repo_root / cwd).resolve()
        return
    src = (repo_root / trace.repo).resolve()
    if not src.is_dir():
        raise ValueError(f"{trace.name}: repo does not exist: {src}")
    tmp = Path(tempfile.mkdtemp(prefix=f"taco_{trace.name}_"))
    copy = tmp / src.name
    shutil.copytree(src, copy, ignore=shutil.ignore_patterns(".git"))

    def where(cwd: str) -> Path:
        full = (repo_root / cwd).resolve()
        try:
            rel = full.relative_to(src)
        except ValueError:
            raise ValueError(f"{trace.name}: tool cwd {cwd!r} is outside the trace's repo "
                             f"{trace.repo!r}") from None
        return copy / rel

    try:
        yield where
    finally:
        if keep:
            print(f"[driver] kept workspace {copy}", file=__import__("sys").stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def tool_message(result: ToolResult) -> str:
    status = "timed out" if result.exit_code == TIMEOUT_EXIT else f"exit code {result.exit_code}"
    body = result.output.rstrip() or "(no output)"
    return f"Tool `{result.cmd}` finished ({status}). Output:\n{body}"


class Driver:
    def __init__(self, engine: Engine, scheduler: Scheduler, cpu: CpuSide, log: EventLog,
                 repo_root: Path = REPO_ROOT, tool_timeout_s: float = 600.0,
                 max_tool_chars: int = 2000, keep_workspace: bool = False):
        self.engine, self.scheduler, self.cpu, self.log = engine, scheduler, cpu, log
        self.repo_root = Path(repo_root)
        self.keep_workspace = keep_workspace
        # Schedulers that take the command (src/scheduler) read -jN from it; others get the
        # three arguments of src/interfaces.py.
        self._pass_cmd = "cmd" in inspect.signature(scheduler.on_tool_start).parameters
        self.tool_timeout_s = tool_timeout_s
        self.max_tool_chars = max_tool_chars

    # ---- one tool call ------------------------------------------------------
    def _run_tool(self, session_id: int, call: ToolCall, where) -> ToolResult:
        cwd = where(call.cwd)
        if not cwd.is_dir():
            raise ValueError(f"tool cwd does not exist: {cwd}")
        fd, out_path = tempfile.mkstemp(prefix="taco_tool_", suffix=".txt")
        os.close(fd)
        try:
            self.log.emit("driver", "tool_start", session=session_id, value=call.est_seconds, unit="est_s")
            if self._pass_cmd:
                cores = self.scheduler.on_tool_start(session_id, call.name, call.est_seconds,
                                                     cmd=call.cmd)
            else:
                cores = self.scheduler.on_tool_start(session_id, call.name, call.est_seconds)
            # run_tool returns only the exit code (src/interfaces.py), so the driver captures
            # the output itself by redirecting the whole command into a file. Works in sh and cmd.
            wrapped = f'( {call.cmd} ) > "{out_path}" 2>&1'
            code = TOOL_ERROR_EXIT
            try:
                code = self.cpu.run_tool(wrapped, str(cwd), cores, self.tool_timeout_s)
            finally:
                # also when run_tool raises (bad cores, interrupt): the scheduler must get its
                # cores back and bring the KV home, or later turns run on a shrunken pool (R1, #43)
                self.log.emit("driver", "tool_end", session=session_id, value=code, unit="exit_code")
                self.scheduler.on_tool_end(session_id, code)
            with open(out_path, encoding="utf-8", errors="replace") as f:
                output = f.read()
        finally:
            try:
                os.remove(out_path)
            except OSError:
                pass
        return ToolResult(call.cmd, code, output[-self.max_tool_chars:])

    def _emit_turn_stats(self, session_id: int) -> None:
        """Where this turn's time went (engine TurnStats), as turn_stats events after turn_end.
        Nothing for an engine without last_stats (MockEngine)."""
        st = getattr(self.engine, "last_stats", {}).get(session_id)
        if st is None:
            return
        vals = {"lock_wait_s": st.lock_wait_s, "wait_kv_s": st.wait_kv_s, "prefill_s": st.prefill_s,
                "prefill_tokens": st.prefill_tokens,
                "decode_s": st.decode_s, "decode_tokens": len(st.step_ms) if st.step_ms is not None else None}
        if st.step_ms:
            s = sorted(st.step_ms)
            vals.update(step_ms_p50=s[len(s) // 2], step_ms_p90=s[min(len(s) - 1, int(0.9 * len(s)))],
                        step_ms_max=s[-1])
        vals.update(getattr(st, "extra", None) or {})     # sched_* (Linux), ph_* (--phase_times)
        for unit, v in vals.items():
            if v is not None and v == v:                  # NaN (e.g. no CPU expert in a turn) is left out
                self.log.emit("engine", "turn_stats", session=session_id, value=round(float(v), 4), unit=unit)

    # ---- one session --------------------------------------------------------
    def run_session(self, session_id: int, trace: Trace) -> SessionResult:
        with session_workspace(trace, self.repo_root, self.keep_workspace) as where:
            return self._run_session(session_id, trace, where)

    def _run_session(self, session_id: int, trace: Trace, where) -> SessionResult:
        res = SessionResult(session_id, trace.name)
        for turn in trace.turns:              # a cwd outside the repo fails before anything runs
            if turn.tool is not None:
                where(turn.tool.cwd)
        pending: Optional[str] = None            # tool output not yet shown to the model
        for turn in trace.turns:
            parts = [p for p in (pending, turn.user) if p]
            pending = None
            if not parts:
                raise ValueError(f"{trace.name}: a turn has no user message and no tool output before it")
            res.messages.append({"role": "user", "content": "\n\n".join(parts)})

            self.log.emit("driver", "turn_start", session=session_id)
            self.scheduler.on_turn_start(session_id)
            text, _tokens = self.engine.generate(session_id, res.messages)
            self.scheduler.on_turn_end(session_id)
            self.log.emit("driver", "turn_end", session=session_id)
            self._emit_turn_stats(session_id)
            res.messages.append({"role": "assistant", "content": text})

            if turn.tool is not None:
                tr = self._run_tool(session_id, turn.tool, where)
                res.tools.append(tr)
                pending = tool_message(tr)
        self.engine.end_session(session_id)       # frees the session's KV (and GpuSide's buffer)
        end = getattr(self.scheduler, "on_session_end", None)
        if end is not None:                       # optional: src/scheduler policies have it
            end(session_id)
        return res

    def run(self, traces: Sequence[Trace], first_id: int = 0, parallel: bool = False,
            stagger_s: float = 0.0) -> List[SessionResult]:
        """Session ids first_id, first_id + 1, ... in the order of `traces`.

        parallel=False: one session after another. parallel=True: one thread per session, session i
        starting i * stagger_s seconds after the first; results in the order of `traces`. If a session
        fails, the others still finish, then the first error is raised."""
        if not parallel:
            return [self.run_session(first_id + i, t) for i, t in enumerate(traces)]
        results: List[Optional[SessionResult]] = [None] * len(traces)
        errors: List[Tuple[int, BaseException]] = []
        t0 = time.monotonic()

        def one(i: int, trace: Trace) -> None:
            delay = t0 + i * stagger_s - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            try:
                results[i] = self.run_session(first_id + i, trace)
            except BaseException as e:      # reported after every session has finished
                errors.append((i, e))

        threads = [threading.Thread(target=one, args=(i, t), name=f"session-{first_id + i}")
                   for i, t in enumerate(traces)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if errors:
            i, e = min(errors, key=lambda x: x[0])
            raise RuntimeError(f"session {first_id + i} ({traces[i].name}) failed: {e!r}") from e
        return [r for r in results if r is not None]


def event_signature(jsonl_lines: Sequence[str]) -> List[Tuple]:
    """Event sequence without timestamps, for the "same trace twice" check (R3 checklist)."""
    out = []
    for line in jsonl_lines:
        if line.strip():
            r = json.loads(line)
            out.append((r["src"], r["event"], r.get("session"), r.get("value")))
    return out


def valid_order(signature: Sequence[Tuple], session_id: int) -> bool:
    """turn_start -> turn_end, then optionally tool_start -> tool_end, repeated."""
    seq = [e for (src, e, s, _v) in signature if src == "driver" and s == session_id]
    nxt = {None: {"turn_start"}, "turn_start": {"turn_end"}, "turn_end": {"tool_start", "turn_start"},
           "tool_start": {"tool_end"}, "tool_end": {"turn_start"}}
    prev = None
    for e in seq:
        if e not in nxt[prev]:
            return False
        prev = e
    return prev in ("turn_end", "tool_end")


def load_config(path: Optional[str]) -> dict:
    """Run config: scheduler_policy, the flags (tool_aware_cpu, tool_aware_gpu, overlap_copies) and
    the scheduler's settings (src/scheduler/policies.py, SchedulerConfig). YAML or JSON."""
    if not path:
        return {}
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".json"):
        return json.loads(text)
    import yaml
    return yaml.safe_load(text) or {}


def env_cores() -> Optional[List[int]]:
    """CORES from bench/pin.sh (the expert node), if set."""
    text = os.environ.get("CORES", "").strip()
    if not text:
        return None
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def _value(text: str):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def main(argv=None) -> int:
    """Replay traces. Writes the event log, a diagnosis JSON next to it and, with --csv (or in
    $JOB_DIR), one summary row per run (src/scheduler/runinfo.py, summarize.py)."""
    import sys
    from src.scheduler import make_scheduler
    from src.scheduler.runinfo import Diagnosis, append_summary, preflight
    from src.scheduler.summarize import summarize
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("traces", nargs="+", help="trace JSON files (bench/traces/*.json)")
    ap.add_argument("--engine", choices=["mock", "hybrimoe"], default="mock",
                    help="hybrimoe also takes the model flags of scripts/generate_tokens.py")
    ap.add_argument("--config", help="run config (YAML/JSON): scheduler_policy, flags, scheduler settings")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="one config key; later wins over --config")
    ap.add_argument("--policy", choices=["static", "reactive", "tool_aware"],
                    help="overrides scheduler_policy")
    ap.add_argument("--log", help="event log (.jsonl); default: $JOB_DIR/events.jsonl, else stdout")
    ap.add_argument("--diag", help="diagnosis JSON; default: next to the log")
    ap.add_argument("--csv", help="append one summary row; default: $JOB_DIR/summary.csv if set")
    ap.add_argument("--tag", default="", help="free text stored in the summary row")
    ap.add_argument("--preflight", action="store_true",
                    help="load, then one thread change, one turn, one KV move, one turn; then stop")
    ap.add_argument("--cost-table", default=str(REPO_ROOT / "src/cpu/cost_table.json"),
                    help="R1's thread-scaling table for the thread-aware HSS cost")
    ap.add_argument("--tool-timeout", type=float, default=600.0)
    ap.add_argument("--keep-workspace", action="store_true",
                    help="keep each session's copy of the trace repo (path printed on stderr)")
    ap.add_argument("--copies", type=int, default=1,
                    help="replay every trace this many times as separate sessions")
    ap.add_argument("--parallel", action="store_true",
                    help="run the sessions at the same time (one thread each)")
    ap.add_argument("--stagger", type=float, default=0.0,
                    help="with --parallel: seconds between the starts of two sessions")
    ap.add_argument("--experts", choices=["hss", "cpu"], default="hss",
                    help="hybrimoe: where decode experts run. hss = HybriMoE's split; cpu = every decode "
                         "expert on the CPU, KTransformers' placement (src/gpu/expert_place.py). With "
                         "--policy tool_aware it is one of TACO's mechanisms; cpu_experts_during_tool must "
                         "stay hss (none would take the CPU experts to the GPU during tools)")
    ap.add_argument("--cuda_profile_window", choices=["first_tool"],
                    help="under nsys --capture-range=cudaProfilerApi: record only this part of the run "
                         "(src/driver/profile_window.py)")
    args, rest = ap.parse_known_args(argv)
    if args.copies < 1 or args.stagger < 0:
        ap.error("--copies must be >= 1 and --stagger >= 0")
    traces = [load_trace(p) for p in args.traces] * args.copies   # all checked before anything runs
    cfg = load_config(args.config)
    for kv in args.set:
        k, sep, v = kv.partition("=")
        if not sep:
            ap.error(f"--set needs key=value, got {kv!r}")
        cfg[k.strip()] = _value(v.strip())
    if args.policy:
        cfg["scheduler_policy"] = args.policy
    cfg.setdefault("scheduler_policy", "static")
    if args.experts != "hss":
        if args.engine != "hybrimoe":
            ap.error("--experts cpu needs --engine hybrimoe")
        if cfg.get("cpu_experts_during_tool", "hss") != "hss":
            ap.error("--experts cpu with cpu_experts_during_tool=none: the two place the same experts")
    job = os.environ.get("JOB_DIR")
    log_path = args.log or (str(Path(job) / "events.jsonl") if job else None)
    diag_path = args.diag or (log_path + ".diag.json" if log_path else None)
    csv_path = args.csv or (str(Path(job) / "summary.csv") if job else None)
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = EventLog.open(log_path) if log_path else EventLog()
    diag = Diagnosis(diag_path, argv, cfg)
    gpu, sched, undo_hss, switch, window = None, None, None, None, None
    try:
        diag.phase("load")
        if args.engine == "mock":
            if rest:
                ap.error(f"unrecognized arguments: {' '.join(rest)}")
            from src.interfaces import MockGpuSide
            engine, cpu, kv_mb = MockEngine(), MockCpuSide(log), 0.0
            if cfg["scheduler_policy"] == "reactive" or args.preflight:
                gpu = MockGpuSide(log)
        else:
            from src.driver.engine import add_engine_args, kv_mb_per_session, load_engine
            mp = argparse.ArgumentParser(prog="--engine hybrimoe")
            add_engine_args(mp)
            margs = mp.parse_args(rest)
            __import__("generate_tokens").check_args(margs)
            from src.driver.smt_probe import check_pin_policy
            try:                                        # before the model: fail in seconds
                check_pin_policy(cfg["scheduler_policy"], margs.pin_decode, margs.reserve_sibling,
                                 margs.pin_outside)
            except ValueError as e:
                ap.error(str(e))
            if margs.full_graph and args.experts != "cpu":
                ap.error("--full_graph runs every routed expert on the CPU: give --experts cpu too, so the "
                         "eager steps place them the same way")
            engine = load_engine(margs)                 # the model first: both sides read it
            from ktransformers.operators.experts import KExpertsCache, KExpertsCPU
            from src.cpu.cpu_side import HybrimoeCpuSide
            from src.gpu.gpu_side import HybrimoeGpuSide
            if args.experts != "hss":                  # before anything else wraps calc_experts
                from src.gpu.expert_place import install as place_experts
                place_experts(KExpertsCache._instance, args.experts)
                print(f"[driver] every decode expert on the {args.experts.upper()}", file=sys.stderr)
            cpu = HybrimoeCpuSide.from_config(log, KExpertsCPU.CPU_INFER, cfg, load_cores=env_cores())
            gpu = HybrimoeGpuSide.from_config(log, cfg, min_slots=engine.backend.config.num_experts_per_tok)
            engine.gpu = gpu                            # before the first session (R2, #43)
            kv_mb = kv_mb_per_session(engine.backend.config, margs.max_seq_len)
            if (cfg["scheduler_policy"] == "tool_aware" and cfg.get("tool_aware_cpu")
                    and cfg.get("thread_aware_hss", True)):
                from src.cpu.cost_model import CpuCostModel
                from src.scheduler.hss_cost import install_thread_aware_cost
                undo_hss = install_thread_aware_cost(KExpertsCache._instance, cpu,
                                                     CpuCostModel.load(args.cost_table))
            if cfg["scheduler_policy"] == "tool_aware":
                # in hss mode only a counter (R2, #97): the CPU share inside and outside tools
                from src.scheduler.hss_switch import CpuExpertSwitch
                switch = CpuExpertSwitch(KExpertsCache._instance)   # after the GpuSide's counters
        diag.phase("parts", cpu_status=cpu.get_cpu_status(),
                   gpu_status=gpu.get_gpu_status() if gpu is not None else None,
                   kv_mb=kv_mb, thread_aware_hss=undo_hss is not None, experts=args.experts)
        if args.preflight:
            res = preflight(engine, cpu, gpu)
            diag.phase("preflight", preflight=res)
            print(f"[driver] preflight: {json.dumps(res)}", file=sys.stderr)
            return 0 if res["passed"] else 1
        sched_kw = {"cpu_switch": switch} if switch is not None else {}
        sched = make_scheduler(cfg, log, cpu, gpu, kv_mb=kv_mb, **sched_kw)
        if hasattr(sched, "expect_sessions"):     # sessions that can overlap (one-session rule)
            sched.expect_sessions(len(traces) if args.parallel else 1)
        driver = Driver(engine, sched, cpu, log, tool_timeout_s=args.tool_timeout,
                        keep_workspace=args.keep_workspace)
        if args.cuda_profile_window:
            from src.driver.profile_window import cuda_window
            window = cuda_window(args.cuda_profile_window)
            log.listeners.append(window)
        diag.phase("run")
        results = driver.run(traces, parallel=args.parallel, stagger_s=args.stagger)
        for r in results:
            codes = ", ".join(str(t.exit_code) for t in r.tools)
            print(f"session {r.session_id} ({r.trace}): {len(r.messages) // 2} turns, "
                  f"tool exit codes [{codes}]", file=sys.stderr)
        diag.phase("done")
    except BaseException as e:
        diag.failed(e)
        raise
    finally:
        if window is not None:
            window.close()
        if sched is not None:
            sched.close()
        if undo_hss is not None:
            undo_hss()
        if switch is not None:
            switch.undo()
        if gpu is not None and hasattr(gpu, "close"):
            gpu.close()
        if log_path:
            log.out.close()
    if log_path:
        row = {"commit": diag.data["commit"], "machine": os.environ.get("MACHINE", ""),
               "engine": args.engine, "policy": cfg["scheduler_policy"],
               "traces": "+".join(Path(p).stem for p in args.traces), "copies": args.copies,
               "parallel": args.parallel, "stagger_s": args.stagger,
               "tool_aware_cpu": bool(cfg.get("tool_aware_cpu")),
               "tool_aware_gpu": bool(cfg.get("tool_aware_gpu")),
               "thread_aware_hss": undo_hss is not None,
               "use_estimates": bool(cfg.get("use_estimates", True)),
               "cpu_experts_during_tool": cfg.get("cpu_experts_during_tool", "hss"),
               "decode_cpu_experts": switch.counts[0] if switch is not None else "",
               "decode_gpu_experts": switch.counts[1] if switch is not None else "",
               "tool_cpu_experts": switch.tool_counts[0] if switch is not None else "",
               "tool_gpu_experts": switch.tool_counts[1] if switch is not None else "",
               "gpu_mem_budget_mb": cfg.get("gpu_mem_budget_mb", ""), "model_file": diag.data["model_file"],
               "engine_args": " ".join(rest), "tag": args.tag, "log": log_path}
        with open(log_path, encoding="utf-8") as f:
            row.update(summarize(f))
        print(", ".join(f"{k}={v}" for k, v in row.items() if k not in ("log", "engine_args")),
              file=sys.stderr)
        if csv_path:
            append_summary(csv_path, row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
