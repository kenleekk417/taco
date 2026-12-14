#!/usr/bin/env python
"""Shared vs partitioned CPU cores while a tool runs, on one NUMA node (R1, issue #8 step 6).

CPU only, no GPU. One CPU MoE pool (random Q4_K/Q6_K weights, DeepSeek-V2-Lite shapes, as in
bench_cpu_moe.py) decodes layers back to back while a tool with a fixed amount of work runs.
Everything stays on the CPUs this process was started on (bench/pin.sh: one NUMA node, memory
bound to it). Up to three placements, with the same expert threads and the same tool workers in all:

| placement   | expert pool cores                         | tool cores                                  |
|-------------|-------------------------------------------|---------------------------------------------|
| shared      | all CPUs of the set                       | all CPUs of the set                         |
| partitioned | first half of the physical cores (+ SMT)  | the other physical cores                    |
| siblings    | first half of the physical cores, one CPU each | the SMT siblings of those same cores   |

shared is HybriMoE today (tool_aware_cpu off); partitioned is what tool_aware_cpu does (a -jN tool
gets N whole physical cores). siblings asks the other choice (#57 question 2): give the tool the
hyperthread siblings of the expert cores instead, so each expert thread shares its physical core
with a tool worker. It is added only when every core of the expert half has an SMT sibling and the
tool workers fit on the siblings; otherwise the plan says why it is left out. Expert
threads default to (physical cores // 2) - 1, so the pool plus the main thread fit its half;
tool workers default to the physical cores of the other half. Example: R5's node 0 (10 physical
cores, 0-9,20-29): experts 4 threads on 0-4,20-24, tool 5 workers on 5-9,25-29; siblings:
experts on 0-4, tool on 20-24.

Per round, tool and placement: the tool alone, experts alone, and both at once. Conditions are
interleaved over rounds; compare medians over rounds. The mean and p99 of the layer time matter
more than the median: on shared cores most layers are as fast as alone and a few stall (one slow
thread holds up the whole layer).

Tools (fixed work, so their time is comparable): cpu = N processes doing integer arithmetic,
vm = N processes streaming over their own 256 MiB buffer (memory-bandwidth bound). Work per
worker is calibrated once, on the tool's cores, so one worker alone takes about --tool-seconds.

Every row is written as soon as it is measured, with the cgroup CPU throttling during that
condition (nr_throttled, throttled ms) and the NUMA nodes holding this process's memory. Before
running, expert threads + 1 main thread + tool workers are checked against the CPU set and the
cgroup CPU quota (cpu.max); over either, it stops (exit 2), because throttling would be measured
instead of sharing.

    python src/cpu/shared_vs_partitioned.py --plan              # placements and checks only
    bash bench/shared_vs_partitioned.sh [--smoke]               # the queue job (pin.sh, outputs)
    python src/cpu/shared_vs_partitioned.py --summary <csv>     # markdown table again

Needs cpuinfer_ext with set_cores (our HybriMoE fork, thread cap #37) and Linux.
"""
import argparse
import csv
import io
import multiprocessing as mp
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EXPERT_NUM, HIDDEN, INTER, STRIDE, GMIN, GMAX, TOP_K = 64, 2048, 1408, 64, 10, 1024, 6
Q4_K, Q6_K, BF16 = 12, 14, 30
BYTES = {Q4_K: 144 / 256, Q6_K: 210 / 256}

COLUMNS = ["commit", "machine", "time", "round", "tool", "placement", "condition", "expert_threads",
           "expert_cores", "tool_workers", "tool_cores", "tool_s", "layers", "layer_ms_median",
           "layer_ms_p90", "layer_ms_p99", "layer_ms_mean", "layers_per_s", "nr_throttled",
           "throttled_ms", "mem_nodes", "cores", "load_1m", "layer_ms_p75", "experts"]


# ---------------------------------------------------------------- CPU set, placements, checks
def parse_cores(text: str) -> List[int]:
    """'0-3,8' -> [0, 1, 2, 3, 8]."""
    out = set()
    for part in text.replace(" ", "").split(","):
        if part:
            lo, _, hi = part.partition("-")
            out.update(range(int(lo), int(hi or lo) + 1))
    return sorted(out)


def format_cores(cpus) -> str:
    """[0, 1, 2, 5] -> '0-2,5'."""
    out, run = [], []
    for c in sorted(set(cpus)):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def physical_groups(cpus: List[int], sysfs: str = "/sys/devices/system/cpu") -> List[List[int]]:
    """CPUs grouped by physical core (SMT siblings together), in order of their lowest CPU.
    A CPU whose topology cannot be read is its own core."""
    groups: Dict[Tuple, List[int]] = {}
    for c in sorted(cpus):
        try:
            with open(f"{sysfs}/cpu{c}/topology/physical_package_id") as f:
                pkg = f.read().strip()
            with open(f"{sysfs}/cpu{c}/topology/core_id") as f:
                key = (pkg, f.read().strip())
        except OSError:
            key = ("cpu", str(c))
        groups.setdefault(key, []).append(c)
    return sorted(groups.values(), key=min)


def cpu_quota(cgroup_root: str = "/sys/fs/cgroup") -> Optional[float]:
    """CPUs this process's cgroup may use (cgroup v2 cpu.max, nearest limit up the tree), or None."""
    path = cgroup_dir(cgroup_root)
    best = None
    while path and path.startswith(cgroup_root):
        try:
            with open(os.path.join(path, "cpu.max")) as f:
                q, per = f.read().split()[:2]
            if q != "max":
                v = int(q) / int(per)
                best = v if best is None else min(best, v)
        except (OSError, ValueError):
            pass
        if os.path.normpath(path) == os.path.normpath(cgroup_root):
            break
        path = os.path.dirname(path)
    return best


def cgroup_dir(cgroup_root: str = "/sys/fs/cgroup") -> Optional[str]:
    try:
        with open("/proc/self/cgroup") as f:
            for line in f:
                if line.startswith("0::"):
                    return os.path.normpath(cgroup_root + line.split("::", 1)[1].strip())
    except OSError:
        pass
    return None


def throttling() -> Tuple[Optional[int], Optional[float]]:
    """(nr_throttled, throttled ms) of this process's cgroup so far, or (None, None)."""
    d = cgroup_dir()
    try:
        stat = dict(line.split() for line in open(os.path.join(d, "cpu.stat")))
        return int(stat["nr_throttled"]), int(stat["throttled_usec"]) / 1000
    except (OSError, KeyError, ValueError, TypeError):
        return None, None


def make_plan(groups: List[List[int]], expert_threads: Optional[int] = None,
              tool_workers: Optional[int] = None, quota: Optional[float] = None) -> Tuple[dict, List[str]]:
    """Placements and the problems that stop the run. groups = physical_groups(...)."""
    phys = len(groups)
    half = phys // 2
    t = expert_threads if expert_threads is not None else half - 1
    w = tool_workers if tool_workers is not None else phys - half
    every = sorted(c for g in groups for c in g)
    exp_cores = sorted(c for g in groups[:half] for c in g)
    tool_cores = sorted(c for g in groups[half:] for c in g)
    plan = {"physical_cores": phys, "expert_threads": t, "tool_workers": w, "cores": every,
            "placements": {"shared": (every, every), "partitioned": (exp_cores, tool_cores)}, "notes": []}
    # siblings: experts on the first CPU of each expert-half core, the tool on the other CPUs of those cores
    sib_exp = sorted(g[0] for g in groups[:half])
    sib_tool = sorted(c for g in groups[:half] for c in g[1:])
    if half and all(len(g) > 1 for g in groups[:half]) and w <= len(sib_tool):
        plan["placements"]["siblings"] = (sib_exp, sib_tool)
    elif half:
        why = ("no SMT siblings on every core of the expert half" if not all(len(g) > 1 for g in groups[:half])
               else f"tool workers {w} do not fit the {len(sib_tool)} sibling CPUs")
        plan["notes"].append(f"siblings placement left out: {why}")
    bad = []
    if half < 2:
        bad.append(f"{phys} physical cores: need at least 4 to split in two halves")
    if t < 1:
        bad.append(f"expert threads {t}: need at least 1")
    if w < 1:
        bad.append(f"tool workers {w}: need at least 1")
    if half >= 1 and t + 1 > len(exp_cores):
        bad.append(f"expert threads {t} + 1 main thread do not fit the partitioned expert cores "
                   f"{format_cores(exp_cores)} ({len(exp_cores)} CPUs)")
    if half >= 1 and t + 1 > half:
        bad.append(f"expert threads {t} + 1 main thread are more than the {half} physical cores of the "
                   f"expert half (use --expert-threads {half - 1} or less)")
    if quota is not None and t + 1 + w > quota + 1e-9:
        bad.append(f"expert threads {t} + 1 main thread + tool workers {w} = {t + 1 + w} are above the "
                   f"cgroup CPU quota of {quota:g} CPUs: throttling would be measured, not sharing")
    return plan, bad


def plan_text(plan: dict, quota: Optional[float]) -> str:
    lines = [f"CPU set {format_cores(plan['cores'])}: {len(plan['cores'])} CPUs, "
             f"{plan['physical_cores']} physical cores; cgroup CPU quota "
             f"{'none' if quota is None else f'{quota:g} CPUs'}",
             f"expert threads {plan['expert_threads']} (+1 main thread), tool workers {plan['tool_workers']}"]
    for name, (e, t) in plan["placements"].items():
        lines.append(f"  {name:<11} experts on {format_cores(e)}, tool on {format_cores(t)}")
    lines += [f"  note: {n}" for n in plan.get("notes", [])]
    return "\n".join(lines)


# ---------------------------------------------------------------- tool workers (subprocess)
def _cpu_work(ops):
    x = 1
    for _ in range(ops):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return x


def _vm_work(passes):
    import numpy as np
    a = np.ones(16 << 20, dtype=np.float64)  # 128 MiB, plus b = 256 MiB per worker
    b = np.empty_like(a)
    for _ in range(passes):
        np.copyto(b, a)
        np.copyto(a, b)


def tool_main(kind, n, work):
    fn = _cpu_work if kind == "cpu" else _vm_work
    ps = [mp.Process(target=fn, args=(work,)) for _ in range(n)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()


def calibrate(kind, seconds):
    """Work units so that one worker alone takes about `seconds`."""
    unit = 2_000_000 if kind == "cpu" else 4
    t = time.perf_counter()
    (_cpu_work if kind == "cpu" else _vm_work)(unit)
    dt = time.perf_counter() - t
    return max(1, int(unit * seconds / dt))


# ---------------------------------------------------------------- summary
def _med(xs):
    xs = [float(x) for x in xs if x not in ("", None, "None")]
    return statistics.median(xs) if xs else float("nan")


def summary(path: str) -> str:
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return "no rows\n"
    g = defaultdict(list)
    for r in rows:
        g[(r["tool"], r["placement"], r["condition"])].append(r)
    tools = sorted({r["tool"] for r in rows if r["tool"] != "none"})
    places = [p for p in ("shared", "partitioned", "siblings") if any(r["placement"] == p for r in rows)]
    rounds = len({r["round"] for r in rows})
    thr = [int(r["nr_throttled"]) for r in rows if r.get("nr_throttled") not in ("", None)]
    out = [f"{rounds} round(s), medians over rounds. Machine {rows[0]['machine']}, CPUs {rows[0]['cores']}, "
           f"expert threads {rows[0]['expert_threads'] or '-'}, memory on NUMA node(s) "
           f"{sorted({r['mem_nodes'] for r in rows})}, CPU throttling events {sum(thr) if thr else 'n/a'}.", "",
           "Layer: CPU MoE layer time with the tool running (experts alone in the same placement in brackets). "
           "Tool: its time with experts running (alone in the same cores in brackets).", "",
           "| tool | placement | layer mean ms | layer p99 ms | layer mean vs alone | tool s | tool vs alone |",
           "|---|---|---|---|---|---|---|"]
    for t in tools:
        for p in places:
            both, ta, ea = g[(t, p, "both")], g[(t, p, "tool_alone")], g[("none", p, "experts_alone")]
            mb, ma = _med(r["layer_ms_mean"] for r in both), _med(r["layer_ms_mean"] for r in ea)
            pb, pa = _med(r["layer_ms_p99"] for r in both), _med(r["layer_ms_p99"] for r in ea)
            tb, tal = _med(r["tool_s"] for r in both), _med(r["tool_s"] for r in ta)
            out.append(f"| {t} | {p} | {mb:.2f} ({ma:.2f}) | {pb:.2f} ({pa:.2f}) | {mb / ma:.2f} "
                       f"| {tb:.1f} ({tal:.1f}) | {tb / tal:.2f} |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ext", help="folder with cpuinfer_ext*.so if it is not installed in the env")
    ap.add_argument("--csv", help="output CSV (rows are appended as they are measured)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tools", default="cpu,vm")
    ap.add_argument("--expert-threads", type=int, help="default: physical cores // 2 - 1")
    ap.add_argument("--tool-workers", type=int, help="default: physical cores of the tool half")
    ap.add_argument("--tool-seconds", type=float, default=8.0, help="one worker alone, after calibration")
    ap.add_argument("--experts", type=int, default=2, help="CPU experts per token per layer")
    ap.add_argument("--gap-ms", type=float, default=0.5, help="pause between layers (GPU part of a decode step)")
    ap.add_argument("--alone-s", type=float, default=6.0, help="experts-alone measurement length")
    ap.add_argument("--layers", type=int, default=8, help="distinct layers, cycled to defeat the cache")
    ap.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0])
    ap.add_argument("--plan", action="store_true", help="print placements and checks, then stop")
    ap.add_argument("--summary", metavar="CSV", help="print the markdown summary of a CSV and stop")
    ap.add_argument("--tool-worker", nargs=3, help=argparse.SUPPRESS)  # kind n work
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.tool_worker:
        tool_main(a.tool_worker[0], int(a.tool_worker[1]), int(a.tool_worker[2]))
        return 0
    if a.summary:
        sys.stdout.write(summary(a.summary))
        return 0

    if not hasattr(os, "sched_getaffinity"):
        print("needs Linux (sched_getaffinity)", file=sys.stderr)
        return 2
    me = sorted(os.sched_getaffinity(0))
    quota = cpu_quota()
    plan, bad = make_plan(physical_groups(me), a.expert_threads, a.tool_workers, quota)
    print(plan_text(plan, quota), flush=True)
    tools = [t for t in a.tools.split(",") if t]
    bad += [f"unknown tool {t!r} (cpu, vm)" for t in tools if t not in ("cpu", "vm")]
    if bad:
        for b in bad:
            print(f"error: {b}", file=sys.stderr)
        return 2
    if a.plan:
        return 0
    if not a.csv:
        print("error: --csv is required", file=sys.stderr)
        return 2
    taskset = shutil.which("taskset")
    if taskset is None:
        print("error: taskset not found (util-linux)", file=sys.stderr)
        return 2

    if a.ext:
        sys.path.insert(0, a.ext)
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    import torch
    import cpuinfer_ext
    from tool_slowdown import memory_by_node

    T, W = plan["expert_threads"], plan["tool_workers"]
    every = plan["cores"]
    torch.manual_seed(0)
    pool = cpuinfer_ext.CPUInfer(T + 1)  # T compute threads
    if not hasattr(pool, "set_cores"):
        print("error: cpuinfer_ext has no set_cores; build our HybriMoE fork (thread cap)", file=sys.stderr)
        return 2
    layers = []
    for _ in range(a.layers):
        g, u, d = (torch.randint(0, 256, (int(EXPERT_NUM * INTER * HIDDEN * BYTES[t]),), dtype=torch.uint8)
                   for t in (Q4_K, Q4_K, Q6_K))
        cfg = cpuinfer_ext.moe.MOEConfig(EXPERT_NUM, TOP_K, HIDDEN, INTER, STRIDE, GMIN, GMAX,
                                         g.data_ptr(), u.data_ptr(), d.data_ptr(), Q4_K, Q4_K, Q6_K, BF16)
        layers.append((cpuinfer_ext.moe.MOE(cfg), g, u, d))
    k = a.experts
    inp = torch.randn((1, HIDDEN), dtype=torch.bfloat16).contiguous()
    out = torch.zeros((1, HIDDEN), dtype=torch.bfloat16).contiguous()
    ids = torch.randperm(EXPERT_NUM)[:k].view(1, k).to(torch.int64).contiguous()
    wts = torch.rand((1, k), dtype=torch.float32).contiguous()
    sizes = torch.full((1,), k, dtype=torch.int64).contiguous()
    gap = a.gap_ms / 1000
    nl = len(layers)

    def layer(i):
        s = time.perf_counter()
        pool.submit(layers[i % nl][0].forward(1, k, sizes.data_ptr(), ids.data_ptr(), wts.data_ptr(),
                                              inp.data_ptr(), out.data_ptr()))
        pool.sync()
        return (time.perf_counter() - s) * 1e3

    def decode_while(cond, warm=50):
        for i in range(warm):
            layer(i)
        ts, i = [], 0
        while cond():
            ts.append(layer(i))
            i += 1
            if gap:
                time.sleep(gap)
        return ts

    def place_experts(cores):
        os.sched_setaffinity(0, set(cores))  # main thread with its pool
        if not pool.set_cores(format_cores(cores)):
            raise SystemExit(f"set_cores rejected {format_cores(cores)}")
        for i in range(20):  # threads re-pin at the next job
            layer(i)

    mem = memory_by_node()
    total = sum(mem.values())
    mem_nodes = ";".join(str(n) for n in sorted(mem) if mem[n] > 0.01 * total) if total > 0 else "-"
    print("memory per NUMA node after loading: " +
          (", ".join(f"node {n} {mem[n]:.0f} MiB" for n in sorted(mem)) or "unknown"), flush=True)
    if ";" in mem_nodes:
        print("WARNING: memory on more than one NUMA node; run under bench/pin.sh", file=sys.stderr)

    # calibrate each tool once on the partitioned tool cores, experts idle
    work = {}
    os.sched_setaffinity(0, set(plan["placements"]["partitioned"][1]))
    for kind in tools:
        work[kind] = calibrate(kind, a.tool_seconds)
        print(f"calibrated {kind}: {work[kind]} units per worker", flush=True)
    os.sched_setaffinity(0, set(every))

    def start_tool(kind, cores):
        cmd = [taskset, "-c", format_cores(cores), sys.executable, os.path.abspath(__file__),
               "--tool-worker", kind, str(W), str(work[kind])]
        return subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip() or "?"
    new = not os.path.exists(a.csv) or os.path.getsize(a.csv) == 0
    f = open(a.csv, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    if new:
        w.writeheader()
        f.flush()

    def stats(ts):
        if not ts:
            return dict(layers=0, layer_ms_median="", layer_ms_p75="", layer_ms_p90="", layer_ms_p99="",
                        layer_ms_mean="", layers_per_s="", experts=k)
        q = sorted(ts)
        pick = lambda fr: round(q[int(fr * (len(q) - 1))], 3)
        # layers_per_s counts the gap too: it is the decode rate the CPU part allows
        return dict(layers=len(q), layer_ms_median=round(statistics.median(q), 3), layer_ms_p75=pick(0.75),
                    layer_ms_p90=pick(0.9), experts=k,
                    layer_ms_p99=pick(0.99), layer_ms_mean=round(statistics.fmean(q), 3),
                    layers_per_s=round(len(q) / (sum(q) / 1e3 + len(q) * gap), 1))

    def emit(thr0, **r):
        n1, ms1 = throttling()
        n0, ms0 = thr0
        r.update(commit=commit, machine=a.machine, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                 nr_throttled="" if n1 is None else n1 - n0,
                 throttled_ms="" if ms1 is None else round(ms1 - ms0, 1),
                 mem_nodes=mem_nodes, cores=format_cores(every), load_1m=round(os.getloadavg()[0], 2))
        w.writerow(r)
        f.flush()
        print(" ".join(f"{kk}={r[kk]}" for kk in ("round", "tool", "placement", "condition", "tool_s",
                                                   "layer_ms_mean", "layer_ms_p99", "nr_throttled")), flush=True)

    for rnd in range(a.rounds):
        for kind in tools:
            for pl, (ecores, tcores) in plan["placements"].items():
                base = dict(round=rnd, placement=pl, expert_cores=format_cores(ecores))
                # tool alone in this placement's tool cores (experts idle)
                thr0 = throttling()
                t = time.perf_counter()
                start_tool(kind, tcores).wait()
                emit(thr0, tool=kind, condition="tool_alone", expert_threads="", tool_workers=W,
                     tool_cores=format_cores(tcores), tool_s=round(time.perf_counter() - t, 2),
                     **base, **stats([]))
                # experts alone in this placement
                place_experts(ecores)
                thr0 = throttling()
                end = time.perf_counter() + a.alone_s
                ts = decode_while(lambda: time.perf_counter() < end)
                emit(thr0, tool="none", condition="experts_alone", expert_threads=T, tool_workers="",
                     tool_cores="", tool_s="", **base, **stats(ts))
                # both at once
                thr0 = throttling()
                t = time.perf_counter()
                p = start_tool(kind, tcores)
                try:
                    ts = decode_while(lambda: p.poll() is None)
                    p.wait()
                finally:
                    if p.poll() is None:
                        os.killpg(p.pid, 9)
                        p.wait()
                emit(thr0, tool=kind, condition="both", expert_threads=T, tool_workers=W,
                     tool_cores=format_cores(tcores), tool_s=round(time.perf_counter() - t, 2),
                     **base, **stats(ts))
                os.sched_setaffinity(0, set(every))
    f.close()
    print(f"wrote {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
