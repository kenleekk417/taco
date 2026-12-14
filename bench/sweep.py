#!/usr/bin/env python
"""Scaling sweeps (issue #11): decode speed against one load-time setting, with and without a tool.

    bash bench/sweep_cores.sh                 # configs/sweep_cores.yaml: cpu_infer 2...all (Fig. 5a)
    bash bench/sweep_gpu_mem.sh               # configs/sweep_gpu_mem.yaml: cache_size 8...64 (Fig. 5b)
    bash bench/sweep_cores.sh --engine mock   # no GPU, no model: checks the harness only
    bash bench/sweep_cores.sh --values 4 8    # only these points (e.g. to redo one)
    python bench/sweep.py --summary results/<date>_sweep_cores.csv

The swept setting (`sweep.param`: `cpu_infer` or `cache_size`) is fixed when HybriMoE loads the
model, so every point (one value x one variant) is a fresh child process: it loads the model once,
then runs the config's `conditions` (no tool, then each tool load) interleaved for `warmup_runs` +
`runs` rounds, exactly like bench/tool_slowdown.py. Points run one after another, so slow drift on a
shared machine can differ between points; `load_1m` is recorded on every row.

Shared GPU: before each point the parent waits (up to `--gpu-wait` minutes) until the GPU in
CUDA_VISIBLE_DEVICES has MIN_FREE_MIB free on 3 checks in a row, because loading takes minutes and
an OOM half-way wastes them. A child writes to a temporary file that is added to the CSV only when
the point finishes, so the CSV holds complete points only. Failed points are run again at the end
(`--retries`, default 1).

Variants are sets of feature flags (`docs/workflow.md`, "Feature flags"). Unmodified HybriMoE is
the variant with every flag off (`scheduler_policy: static`): the tool runs with no core limit.
`scheduler_policy: tool_aware` with `tool_aware_cpu: true` is the CPU side of R3's scheduler
(`src/scheduler/`, #57) for one session, the Fig. 5a tool_aware line: before each tool starts,
`on_tool_start` gives it whole physical cores from the top of the CPU set (as many as its threads
`n`), lowers the expert threads to match, and the tool runs only on those cores; `on_tool_end`
gives everything back. One session means no GPU side (R3's one-session rule), so no KV moves.
`thread_aware_hss` (default true) also makes HybriMoE's CPU/GPU split follow the thread count
(`src/scheduler/hss_cost.py`).
`all_experts_on_gpu: true` with the static policy is unmodified HybriMoE except that no decode
expert goes to the CPU (`src/gpu/fixed_order.py` with fixed_order=False, so the order "cached
first, then loaded" stays; issue #85): HybriMoE's split sends about one
expert in six to the CPU whatever the cache holds, so this variant shows what moving them to the
GPU is worth, with and without a tool. `cpu_experts` is 0 in its rows. It is a measurement aid,
not a policy of the system.
Two more keys say how a point is measured, not what the system does (MEASURE_FLAGS; with the
static policy only, with or without `all_experts_on_gpu`; #105):
- `tool_cores_apart: N` sets the top N physical cores of the CPU set (both hyperthreads) aside for
  the tools and confines the whole decode process, every thread of it, to the other cores, in
  every condition of the variant. So its no-tool rows are the baseline on the same decode cores,
  and a tool that still slows decode does so without sharing a core with it. `cores` is then the
  decode process's CPUs and `tool_cores` the tool's.
- `phase_times: true` records where the main decode thread spends a token
  (`src/gpu/decode_phases.py`): the column `phase_ms` holds ms per decode step for each phase,
  `gate=..;hss=..;cpu_submit=..;load=..;cpu_wait=..;gpu=..;rest=..` (`-` when off), followed by
  per-layer percentiles in ms: `layer_n;layer_p50..p99;cw_n;cw_p50..p99` (cw: the wait for the CPU
  experts in layers that had any; DecodePhases.percentiles).
Variants with any other flag are listed and skipped.

One CSV row per measured run (columns in COLUMNS). `decode_tok_s`, `cpu_experts`, `gpu_experts` and
`model_file` mean the same as in bench/tool_slowdown.py. `compute_threads` is `cpu_infer` - 1, the
thread count that `set_expert_threads()` and R1's cost model use (cpu_infer 2/4/8/12 = 1/3/7/11); Fig. 5a plots it.
`mem_nodes` is the NUMA nodes that hold over 1% of the point's memory after loading (`0` when the
one-node binding of bench/pin.sh works). `load_s` is the model load time of that point's process,
`gpu_reserved_gib` is the GPU memory torch has reserved after loading (0 for the mock engine).
`expert_threads` is the expert thread count while that run decoded (`compute_threads` for static;
lower for tool_aware while a tool holds cores), `tool_cores` the CPUs the tool was confined to
(`-` = no limit).
"""
import argparse
import csv
import datetime
import os
import shlex
import signal
import socket
import statistics as st
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import tool_slowdown as ts      # bench/ is on sys.path when this file runs as a script

REPO = ts.REPO
COLUMNS = ["commit", "machine", "config", "run", "time", "sweep", "value", "variant", "flags", "engine",
           "model_file", "cpu_infer", "compute_threads", "cache_size", "prefetch_size", "cores", "physical_cores", "mem_nodes", "tool", "tool_impl",
           "tool_threads", "tokens", "prefill_s", "decode_s", "decode_tok_s", "ms_per_token",
           "cpu_experts", "gpu_experts", "load_s", "gpu_reserved_gib", "load_1m",
           "expert_threads", "tool_cores", "phase_ms"]
SWEEPABLE = ("cpu_infer", "cache_size")
MEASURE_FLAGS = ("tool_cores_apart", "phase_times")     # how a point is measured (module docstring)


def log(msg: str) -> None:
    print(f"[sweep {datetime.datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def flags_str(flags: dict) -> str:
    return ";".join(f"{k}={v}" for k, v in sorted(flags.items())) or "-"


def flags_off(flags: dict) -> bool:
    """True when the variant is unmodified HybriMoE: static policy, every other flag off."""
    return all((v in (None, "static")) if k == "scheduler_policy" else not v for k, v in flags.items())


TOOL_AWARE_CPU_FLAGS = {"scheduler_policy", "tool_aware_cpu", "thread_aware_hss"}


def tool_aware_cpu(flags: dict) -> bool:
    """True for the CPU-only tool_aware variant (see the module docstring)."""
    return (flags.get("scheduler_policy") == "tool_aware" and flags.get("tool_aware_cpu") is True
            and set(flags) <= TOOL_AWARE_CPU_FLAGS)


def all_gpu(flags: dict) -> bool:
    """True for unmodified HybriMoE with every decode expert on the GPU (see the module docstring)."""
    return (flags.get("all_experts_on_gpu") is True
            and flags_off({k: v for k, v in flags.items() if k != "all_experts_on_gpu"}))


def system_flags(flags: dict) -> dict:
    """The flags without the keys that only say how the point is measured."""
    return {k: v for k, v in flags.items() if k not in MEASURE_FLAGS}


def supported(engine: str, flags: dict) -> bool:
    # Unmodified HybriMoE (flags off), the same with every expert on the GPU, or the CPU side of
    # tool_aware for one session. The measurement keys go with the first two only: tool_aware
    # places the tool and the expert threads itself.
    system = system_flags(flags)
    if flags_off(system) or all_gpu(system):
        apart = flags.get("tool_cores_apart") or 0
        return isinstance(apart, int) and not isinstance(apart, bool) and apart >= 0
    return tool_aware_cpu(flags)


def split_cpus(cpus, tool_cores: int, groups=None):
    """(decode CPUs, tool CPUs): the top `tool_cores` physical cores of `cpus`, with both
    hyperthreads, for the tools, the others for the decode process. `groups` = the physical cores
    as lists of CPUs (default: read from the host)."""
    if groups is None:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from src.cpu.shared_vs_partitioned import physical_groups
        groups = physical_groups(sorted(cpus))
    groups = sorted((sorted(g) for g in groups), key=lambda g: g[0])
    if tool_cores < 1 or len(groups) - tool_cores < 2:
        raise SystemExit(f"tool_cores_apart {tool_cores}: the CPU set has {len(groups)} physical cores, "
                         "and the decode process needs at least 2 of them")
    decode = [c for g in groups[:-tool_cores] for c in g]
    tool = [c for g in groups[-tool_cores:] for c in g]
    return sorted(decode), sorted(tool)


def confine_process(cpus, proc: str = "/proc/self/task") -> None:
    """Pin every thread this process has now to `cpus`; threads started later inherit it."""
    os.sched_setaffinity(0, cpus)
    for tid in os.listdir(proc):
        try:
            os.sched_setaffinity(int(tid), cpus)
        except (OSError, ValueError):
            pass                        # a thread that ended meanwhile


def threads_outside(cpus, proc: str = "/proc/self/task") -> list:
    """Thread ids of this process that may run on a CPU outside `cpus` (should be [])."""
    allowed, out = set(cpus), []
    for tid in os.listdir(proc):
        try:
            if not os.sched_getaffinity(int(tid)) <= allowed:
                out.append(int(tid))
        except (OSError, ValueError):
            pass
    return out


def install_all_gpu(engine, cache=None):
    """Send every decode expert to the GPU and make engine.counts say so.

    The engine counts experts inside HybriMoE's HSS, which still runs (and still answers "one on
    the CPU") although its answer is no longer used; so the counts of a decode step are set here
    from what really runs. Returns the function that undoes the first part.

    Only the split changes (fixed_order=False): HybriMoE's order "cached first, then loaded"
    stays, so the GPU still computes the cached experts while the misses are copying. The id
    order of the mechanism checks would make it wait for a miss first, more often the smaller the
    cache, and bias exactly the comparison across cache sizes (R1's review of #91)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from src.gpu.fixed_order import all_experts_on_gpu
    if cache is None:
        from ktransformers.operators.experts import KExpertsCache
        cache = KExpertsCache._instance
    undo = all_experts_on_gpu(cache, fixed_order=False)
    forced = cache.calc_experts

    def calc_experts(load_idxs, unload_idxs, org_indexes, generate, id_counts):
        cpu_before, gpu_before = engine.counts
        out = forced(load_idxs, unload_idxs, org_indexes, generate, id_counts)
        if generate:
            engine.counts[0], engine.counts[1] = cpu_before, gpu_before + len(out[1])
        return out

    cache.calc_experts = calc_experts
    return undo


class ToolAwareHook:
    """R3's scheduler around the sweep's tool, for one session (id 0).

    start() asks the scheduler for the tool's cores before the tool starts, then starts it on them;
    end() stops it and gives the cores back. The tool runs for the whole decode, so its estimate is
    long and min_tool_s is 0 (the scheduler never skips it)."""

    EST_S = 3600.0

    def __init__(self, sched, cpu, undo=None):
        self.sched, self.cpu, self.undo = sched, cpu, undo

    @classmethod
    def build(cls, flags: dict, conditions, cpu, cost_table=None, core_groups=None):
        from src.scheduler import make_scheduler
        # split_cores_alone: the one session here decodes while the tool runs (the tool is not its own)
        cfg = dict(flags, min_tool_s=0, split_cores_alone=True,
                   tool_cores={t: n for t, n in conditions if t != "none"})
        undo = None
        if cost_table is not None and flags.get("thread_aware_hss", True):
            from ktransformers.operators.experts import KExpertsCache
            from src.cpu.cost_model import CpuCostModel
            from src.scheduler.hss_cost import install_thread_aware_cost
            undo = install_thread_aware_cost(KExpertsCache._instance, cpu, CpuCostModel.load(cost_table))
        return cls(make_scheduler(cfg, cpu.log, cpu, core_groups=core_groups), cpu, undo)

    def start(self, tool: str, cmd: str, start_fn):
        """start_fn(cmd, cores_str) -> Popen. Returns (proc, cores_str)."""
        from src.cpu.tool_cores import format_cores
        cores = self.sched.on_tool_start(0, tool, self.EST_S, cmd=cmd)
        cores_str = format_cores(cores) if cores else ""
        try:
            return start_fn(cmd, cores_str), cores_str
        except BaseException:
            self.sched.on_tool_end(0, -1)
            raise

    def end(self, exit_code) -> None:
        self.sched.on_tool_end(0, -1 if exit_code is None else exit_code)

    def close(self) -> None:
        self.sched.close()
        if self.undo is not None:
            self.undo()


def make_engine(engine: str, cfg: dict, cpu_infer: int, flags: dict):
    cls = ts.HybriMoEEngine if engine == "hybrimoe" else ts.MockEngine
    return cls(cfg, cpu_infer)


def make_hook(engine: str, flags: dict, conditions, cpu_infer: int):
    """The ToolAwareHook for a tool_aware variant (after the model is loaded), else None."""
    if not tool_aware_cpu(flags):
        return None
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from src.interfaces import EventLog, MockCpuSide
    log_ev = EventLog(sys.stderr)
    if engine != "hybrimoe":
        # the mock's CPUs have no hyperthreads: one group per CPU, not the host's sibling map (R4, #62)
        n = max(1, cpu_infer - 1)
        return ToolAwareHook.build(flags, conditions, MockCpuSide(log_ev, n), core_groups=[[c] for c in range(n)])
    from ktransformers.operators.experts import KExpertsCPU
    from src.cpu.cpu_side import HybrimoeCpuSide
    cores = os.environ.get("CORES", "").strip()
    load_cores = None
    if cores:
        from src.cpu.tool_cores import parse_cores
        load_cores = parse_cores(cores)
    cpu = HybrimoeCpuSide.from_config(log_ev, KExpertsCPU.CPU_INFER, flags, load_cores=load_cores)
    return ToolAwareHook.build(flags, conditions, cpu, REPO / "src/cpu/cost_table.json")


def load_config(args) -> dict:
    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.runs:
        cfg["runs"] = args.runs
    if args.quick:
        cfg.update(runs=1, warmup_runs=0, decode_tokens=16, tool_warmup_s=1, cooldown_s=1)
    if cfg["sweep"]["param"] not in SWEEPABLE:
        sys.exit(f"sweep.param must be one of {SWEEPABLE}, not {cfg['sweep']['param']!r}")
    return cfg


def resolve(v, phys: int, what: str) -> int:
    if str(v).lower() == "all":
        return phys
    if str(v).lower() == "auto" and what == "cpu_infer":
        return min(10, phys)        # HybriMoE's default, capped at the physical cores
    return int(v)


def sweep_values(cfg: dict, override, phys: int) -> list:
    param = cfg["sweep"]["param"]
    out = []
    for v in (override or cfg["sweep"]["values"]):
        if str(v).lower() == "all" and param != "cpu_infer":
            sys.exit(f"'all' only makes sense for cpu_infer, not {param}")
        n = resolve(v, phys, param)
        if param == "cpu_infer" and n > 2 * phys:
            log(f"skipping cpu_infer {n}: more than 2 x physical cores ({phys})")
            continue
        if param == "cache_size" and n < 6:
            log(f"skipping cache_size {n}: below 6 the output is wrong (docs/decisions.md)")
            continue
        if n not in out:
            out.append(n)
    return out


# ---------------------------------------------------------------------------------------------
# Child: one point (one value, one variant), one model load
# ---------------------------------------------------------------------------------------------
def run_point(args, cfg: dict, value: int, variant: str) -> None:
    flags = cfg["variants"][variant] or {}
    param = cfg["sweep"]["param"]
    cfg[param] = value
    cpus = os.sched_getaffinity(0)
    cores_str, phys = ts.cpu_list(cpus), ts.physical_cores(cpus)
    cpu_infer = resolve(cfg["cpu_infer"], phys, "cpu_infer")

    build_dir = os.environ.get("TOOL_BUILD_DIR", cfg.get("build_dir", ""))
    tools = ts.tool_commands(cfg, build_dir)
    conditions = []
    for c in cfg["conditions"]:
        tool = c["tool"]
        if tool != "none" and tool not in tools:
            continue                    # tool_commands() already said why
        n = 0 if tool == "none" else resolve(c.get("threads", "all"), phys, "threads")
        if (tool, n) not in conditions:
            conditions.append((tool, n))

    current = {"proc": None}

    def on_signal(signum, frame):
        if current["proc"] is not None:
            ts.stop_tool(current["proc"])
        sys.exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, on_signal)

    system = system_flags(flags)
    apart, tool_cpus = int(flags.get("tool_cores_apart") or 0), ""
    if apart:
        # before the model is loaded, so that every thread it starts inherits the decode CPUs;
        # cpu_infer stays what the whole CPU set gave, so the variants differ in the cores only
        decode_cpus, tool_list = split_cpus(cpus, apart)
        confine_process(decode_cpus)
        cores_str, phys, tool_cpus = ts.cpu_list(decode_cpus), ts.physical_cores(decode_cpus), ts.cpu_list(tool_list)
        log(f"tool_cores_apart {apart}: decode on CPUs {cores_str}, tools on CPUs {tool_cpus}")

    log(f"point {param}={value} variant {variant}: CPUs {cores_str} ({phys} physical), "
        f"cpu_infer {cpu_infer}, cache_size {cfg['cache_size']}, conditions {conditions}")
    t0 = time.time()
    engine = make_engine(args.engine, cfg, cpu_infer, system)
    load_s = time.time() - t0
    if apart:
        outside = threads_outside(decode_cpus)
        if outside:                     # e.g. a thread pool that pins its threads itself
            raise SystemExit(f"tool_cores_apart: {len(outside)} threads of the decode process may run "
                             f"outside CPUs {cores_str}; the point would not measure what it says")
    if all_gpu(system) and args.engine == "hybrimoe":
        install_all_gpu(engine)
        log("every decode expert runs on the GPU (all_experts_on_gpu)")
    phases = None
    if flags.get("phase_times") and args.engine == "hybrimoe":
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from src.gpu.decode_phases import DecodePhases, format_percentiles, format_phases
        phases = DecodePhases()         # last, so that it times the other wrappers too
        log("phase_times: timing the main decode thread per phase (src/gpu/decode_phases.py)")
    hook = make_hook(args.engine, system, conditions, cpu_infer)
    mem_nodes = ts.report_memory(log)
    gpu_gib = 0.0
    if args.engine == "hybrimoe":
        import torch
        gpu_gib = torch.cuda.memory_reserved() / 2 ** 30
    commit = ts.git_commit()
    config_name = os.path.relpath(args.config, REPO)

    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        rounds = int(cfg["warmup_runs"]) + int(cfg["runs"])
        for r in range(rounds):
            measured = r >= int(cfg["warmup_runs"])
            run_id = r - int(cfg["warmup_runs"]) + 1
            for tool, n in conditions:
                proc, impl, tool_cores = None, "-", ""
                if tool != "none":
                    tmpl, impl = tools[tool]
                    cmd = tmpl.format(n=n, build_dir=shlex.quote(build_dir), python=shlex.quote(sys.executable))
                    if hook is not None:
                        proc, tool_cores = hook.start(tool, cmd, ts.start_tool)
                        current["proc"] = proc
                    else:
                        proc = current["proc"] = ts.start_tool(cmd, tool_cpus)
                        tool_cores = tool_cpus
                    time.sleep(float(cfg["tool_warmup_s"]))
                    if proc.poll() is not None:
                        log(f"WARNING: tool '{tool}' n={n} exited early (code {proc.returncode}): {cmd}")
                load_1m = os.getloadavg()[0]
                threads = hook.cpu.current_threads() if hook is not None else cpu_infer - 1
                if phases is not None:
                    phases.reset()
                try:
                    ids, prefill_s, decode_s = engine.generate(cfg["prompt"])
                finally:
                    if proc is not None:
                        ts.stop_tool(proc)
                        current["proc"] = None
                        if hook is not None:
                            hook.end(proc.returncode)
                ts.check_output(ids)
                tps = (len(ids) - 1) / decode_s if decode_s > 0 and len(ids) > 1 else float("nan")
                phase_ms = (format_phases(phases.per_token(decode_s, len(ids) - 1)) + ";"
                            + format_percentiles(phases.percentiles())) if phases is not None else "-"
                tag = f"run {run_id}" if measured else "warm-up"
                log(f"{tag}: {param}={value} {variant} {tool:<5} n={n:<3} {tps:7.2f} tok/s "
                    f"({len(ids)} tokens, cpu/gpu experts {engine.counts[0]}/{engine.counts[1]}, "
                    f"load {load_1m:.1f})" + (f" phases {phase_ms}" if phases is not None else ""))
                if measured:
                    w.writerow(dict(
                        commit=commit, machine=args.machine, config=config_name, run=run_id,
                        time=datetime.datetime.now().isoformat(timespec="seconds"),
                        sweep=param, value=value, variant=variant, flags=flags_str(flags),
                        engine=engine.name, model_file=engine.model_file,
                        cpu_infer=cpu_infer, compute_threads=cpu_infer - 1,
                        cache_size=cfg["cache_size"],
                        prefetch_size=cfg["prefetch_size"], cores=cores_str, physical_cores=phys,
                        mem_nodes=mem_nodes,
                        tool=tool, tool_impl=impl, tool_threads=n, tokens=len(ids),
                        prefill_s=f"{prefill_s:.4f}", decode_s=f"{decode_s:.4f}",
                        decode_tok_s=f"{tps:.3f}",
                        ms_per_token=f"{1000 / tps:.2f}" if tps == tps else "nan",
                        cpu_experts=engine.counts[0], gpu_experts=engine.counts[1],
                        load_s=f"{load_s:.0f}", gpu_reserved_gib=f"{gpu_gib:.2f}",
                        load_1m=f"{load_1m:.2f}", expert_threads=threads,
                        tool_cores=tool_cores or "-", phase_ms=phase_ms))
                    f.flush()
                time.sleep(float(cfg["cooldown_s"]))
    if hook is not None:
        hook.close()


# ---------------------------------------------------------------------------------------------
# Parent: one child per point, then a summary
# ---------------------------------------------------------------------------------------------
def gpu_free_mib():
    """Free MiB on the first GPU in CUDA_VISIBLE_DEVICES, or None when it cannot be read."""
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not dev:
        return None
    try:
        res = subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=memory.total,memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True)
        total, used = (int(x) for x in res.stdout.strip().splitlines()[0].split(","))
        return total - used
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def wait_for_gpu(need_mib: int, timeout_s: float, steady: int = 3, poll_s: float = 20) -> bool:
    """Wait until the GPU has need_mib free on `steady` checks in a row; False after timeout_s.

    Another user's jobs can start and stop every few minutes, so one check could land in a gap."""
    deadline, ok, said = time.time() + timeout_s, 0, False
    while True:
        free = gpu_free_mib()
        if free is None:
            log("cannot read GPU memory (nvidia-smi or CUDA_VISIBLE_DEVICES missing); not waiting")
            return True
        ok = ok + 1 if free >= need_mib else 0
        if ok >= steady:
            if said:
                log(f"GPU has {free} MiB free; starting")
            return True
        if time.time() >= deadline:
            log(f"GPU still below {need_mib} MiB free ({free} MiB) after {timeout_s / 60:.0f} min")
            return False
        if ok == 0 and not said:
            log(f"GPU has {free} MiB free, need {need_mib}; waiting (up to {timeout_s / 60:.0f} min)")
            said = True
        time.sleep(poll_s)


def summarize(path) -> None:
    groups = defaultdict(list)          # (variant, value, tool, threads) -> [ms_per_token]
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"{path}: no rows")
        return
    for r in rows:
        ms = float(r["ms_per_token"])
        if ms == ms:
            groups[(r["variant"], int(r["value"]), r["tool"], int(r["tool_threads"]))].append(ms)
    param = rows[0]["sweep"]
    # cpu_infer sweep: also show compute threads (cpu_infer - 1), the Fig. 5a axis
    label = (lambda v: f"{v} ({v - 1})") if param == "cpu_infer" else str
    head = "cpu_infer (compute)" if param == "cpu_infer" else param
    print(f"\n{path}: median ms/token (min-max, CV), slowdown vs no tool at the same point")
    print(f"{'variant':<12} {head:>19} {'tool':<10} {'median':>8} {'min-max':>15} {'CV':>6} {'slowdown':>9}  n")
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2] != "none", k[2], k[3])):
        v = groups[key]
        med = st.median(v)
        cv = 100 * st.stdev(v) / st.mean(v) if len(v) > 1 else float("nan")
        base = groups.get((key[0], key[1], "none", 0))
        slow = f"{100 * (med / st.median(base) - 1):+.0f}%" if base and key[2] != "none" else ""
        tool = key[2] if key[2] == "none" else f"{key[2]} {key[3]}"
        print(f"{key[0]:<12} {label(key[1]):>19} {tool:<10} {med:8.1f} {min(v):7.1f}-{max(v):<7.1f} "
              f"{cv:5.1f}% {slow:>9}  {len(v)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", help="configs/sweep_*.yaml")
    ap.add_argument("--out", help="new CSV file (never overwritten)")
    ap.add_argument("--engine", choices=["hybrimoe", "mock"], default="hybrimoe")
    ap.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0])
    ap.add_argument("--runs", type=int, help="override 'runs' in the config")
    ap.add_argument("--values", nargs="+", help="override sweep.values in the config")
    ap.add_argument("--quick", action="store_true",
                    help="harness check: 1 run, no warm-up, 16 tokens, 1 s waits")
    ap.add_argument("--gpu-wait", type=float, default=30, metavar="MIN",
                    help="before each point, wait up to MIN minutes for MIN_FREE_MIB free GPU memory "
                         "(env, default 8192; 0 = do not wait)")
    ap.add_argument("--retries", type=int, default=1, help="run failed points again at the end")
    ap.add_argument("--summary", metavar="CSV", help="only print the summary of an existing CSV")
    ap.add_argument("--child", nargs=2, metavar=("VALUE", "VARIANT"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.summary:
        summarize(args.summary)
        return
    ts.require_linux()
    if not args.config or not args.out:
        ap.error("--config and --out are required")
    cfg = load_config(args)
    if args.child:
        run_point(args, cfg, int(args.child[0]), args.child[1])
        return

    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten (pick a new name)")
    out.parent.mkdir(parents=True, exist_ok=True)

    phys = ts.physical_cores(os.sched_getaffinity(0))
    values = sweep_values(cfg, args.values, phys)
    variants = []
    for name, flags in cfg["variants"].items():
        if supported(args.engine, flags or {}):
            variants.append(name)
        else:
            log(f"skipping variant '{name}' ({flags_str(flags or {})}): engine '{args.engine}' is "
                "unmodified HybriMoE or the CPU side of tool_aware; this variant needs the full driver")
    points = [(v, name) for v in values for name in variants]
    if not points:
        sys.exit("nothing to run")
    log(f"{cfg['sweep']['param']} {values} x variants {variants}: {len(points)} points, "
        f"one model load each")

    with open(out, "x", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writeheader()

    child = {"proc": None}

    def on_signal(signum, frame):
        if child["proc"] is not None and child["proc"].poll() is None:
            child["proc"].send_signal(signal.SIGTERM)
            try:
                child["proc"].wait(timeout=20)
            except subprocess.TimeoutExpired:
                child["proc"].kill()
        sys.exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, on_signal)

    param = cfg["sweep"]["param"]
    part = out.with_name(out.stem + ".point.csv")       # the running point's rows
    passthrough = ["--config", args.config, "--out", str(part), "--engine", args.engine,
                   "--machine", args.machine] + (["--runs", str(args.runs)] if args.runs else []) \
        + (["--quick"] if args.quick else [])
    need_mib = int(os.environ.get("MIN_FREE_MIB", 8192))
    wait_s = 60 * args.gpu_wait if args.engine == "hybrimoe" else 0

    def run_one(value, variant) -> bool:
        if wait_s > 0 and not wait_for_gpu(need_mib, wait_s):
            return False
        part.unlink(missing_ok=True)
        child["proc"] = subprocess.Popen([sys.executable, __file__, "--child", str(value), variant]
                                         + passthrough)
        code = child["proc"].wait()
        child["proc"] = None
        rows = part.read_bytes() if part.exists() else b""
        part.unlink(missing_ok=True)
        if code != 0:
            nrows = rows.count(b"\n")     # no backslash inside f-string braces before Python 3.12
            log(f"WARNING: point {param}={value} {variant} failed (exit {code}); "
                f"{nrows} partial rows dropped")
            return False
        with open(out, "ab") as f:
            f.write(rows)
        return True

    pending = points
    for attempt in range(1 + max(0, args.retries)):
        if attempt:
            log(f"retry {attempt}: {len(pending)} failed points {pending}")
        failed = []
        for i, (value, variant) in enumerate(pending, 1):
            log(f"point {i}/{len(pending)}: {param}={value}, variant {variant}")
            if not run_one(value, variant):
                failed.append((value, variant))
        pending = failed
        if not pending:
            break

    summarize(out)
    if pending:
        log(f"failed points: {pending} (rerun them with --values into a new CSV)")
        sys.exit(1)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
