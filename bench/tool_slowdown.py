#!/usr/bin/env python
"""Decision-gate measurement (issue #3): HybriMoE decode speed while a tool runs on the CPU.

    bash bench/tool_slowdown.sh                     # normal entry point: records the env, picks a GPU
    python bench/tool_slowdown.py --config configs/tool_slowdown.yaml --out results/<date>_tool_slowdown.csv
    python bench/tool_slowdown.py --engine mock ... # no GPU or model: checks the harness itself

The model is loaded once. Each round runs every condition once, in the same order: no tool, then
every tool at every size. Rounds are repeated `runs` times after `warmup_runs` discarded rounds,
so slow drift on a shared machine spreads over all conditions instead of hitting one.

One condition = start the tool in its own process group, wait `tool_warmup_s`, decode
`decode_tokens` tokens greedily from `prompt`, kill the tool's process group, wait `cooldown_s`.

Placement: HybriMoE and the tool both run on this process's CPUs, on one NUMA node with the
memory bound to it (bench/pin.sh), so the tool shares cores with the CPU experts, as it does today
(placement `same`). `mem_nodes` records where the memory really is after loading: the NUMA nodes
that hold over 1% of this process's memory (`0` when the binding works, `-` if it cannot be read).
Reference only, with NUMA_NODE=none: TOOL_CORES="same 12-23,36-47" measures both placements in
one process, interleaved: the tool on HybriMoE's CPUs, and on CPUs 12-23,36-47 (devbox: the other
NUMA node).
Tool sizes count physical cores: `all` = physical cores in this process's CPU set (devbox node 0:
12, not 24).

One CSV row per measured condition (columns in COLUMNS). `decode_tok_s` counts the tokens after
the first one, because HybriMoE's decode timer starts after the prefill token. `cpu_experts` and
`gpu_experts` count the decode experts HybriMoE's scheduler (HSS) put on each side during one run.
`experts` is where decode experts go: `hss` (HybriMoE's split), `gpu` or `cpu` (every expert of a
decode step on that side, --experts; prefill unchanged). `decode_cpu` is the CPU the decoding thread
is pinned to (--pin_decode, `-` when not pinned). `layer_graphs` is 1 with --layer_graphs (attention and
norms of every decoder layer replayed from CUDA graphs, the MoE and HSS eager, src/gpu/layer_graphs.py);
`graph_replays` / `graph_eager` count the decode layer-steps run each way in this run, and
`graph_capture_s` the capture time, which falls inside `decode_s` (a new KV cache per run means a new
capture per run).
`model_file` is the name and size in bytes of each .gguf file loaded from GGUF_PATH: devbox has held
two different Q4_K_M files of DeepSeek-V2-Lite with almost the same name, and their tokens differ.
"""
import argparse
import csv
import datetime
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

COLUMNS = ["commit", "machine", "config", "run", "time", "tool", "tool_impl", "tool_threads",
           "cores", "physical_cores", "mem_nodes", "tool_cores", "cpu_infer", "cache_size", "engine",
           "model_file", "tokens",
           "prefill_s", "decode_s", "decode_tok_s", "ms_per_token", "cpu_experts", "gpu_experts",
           "load_1m", "experts", "decode_cpu", "layer_graphs", "graph_replays", "graph_eager",
           "graph_failures", "graph_capture_s",
           # --phase_times: the main thread's decode phases, ms per token (src/gpu/decode_phases.py)
           "ph_gate", "ph_hss", "ph_cpu_submit", "ph_load", "ph_cpu_wait", "ph_gpu", "ph_rest",
           "ph_layer_p50", "ph_cw_p99"]
PH_COLS = ("gate", "hss", "cpu_submit", "load", "cpu_wait", "gpu", "rest")


def log(msg: str) -> None:
    print(f"[tool_slowdown {datetime.datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def cpu_list(cpus) -> str:
    """{0, 1, 2, 5} -> '0-2,5' (the format taskset -c takes)."""
    out, cpus = [], sorted(cpus)
    i = 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def require_linux() -> None:
    """The harness pins CPUs, stops tools by process group and reads the load average: Linux only."""
    if not hasattr(os, "sched_getaffinity"):
        sys.exit("this harness needs Linux (devbox or WSL); on Windows, run it inside WSL")


def physical_cores(cpus) -> int:
    """Physical cores among these CPUs (hyperthread siblings count once)."""
    seen = set()
    for c in cpus:
        topo = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        try:
            seen.add((topo / "physical_package_id").read_text().strip() + ":" +
                     (topo / "core_id").read_text().strip())
        except OSError:
            seen.add(str(c))
    return len(seen)


def memory_by_node() -> dict:
    """MiB of this process's memory on each NUMA node, from /proc/self/numa_maps ({} if unreadable)."""
    mib = {}
    try:
        with open("/proc/self/numa_maps", encoding="ascii", errors="replace") as f:
            for line in f:
                fields = line.split()
                kb = next((int(x.split("=")[1]) for x in fields if x.startswith("kernelpagesize_kB=")), 4)
                for x in fields:
                    node, _, pages = x.partition("=")
                    if node[:1] == "N" and node[1:].isdigit() and pages.isdigit():
                        mib[int(node[1:])] = mib.get(int(node[1:]), 0.0) + int(pages) * kb / 1024
    except (OSError, ValueError):
        return {}
    return mib


def report_memory(log_fn) -> str:
    """Log where this process's memory is and return the `mem_nodes` value: the nodes that hold over
    1% of it, e.g. '0' or '0;1'; '-' if unknown."""
    mib = memory_by_node()
    total = sum(mib.values())
    if total <= 0:
        log_fn("memory per NUMA node: unknown (no /proc/self/numa_maps)")
        return "-"
    nodes = [n for n in sorted(mib) if mib[n] > 0.01 * total]
    log_fn("memory per NUMA node after loading: " +
           ", ".join(f"node {n} {mib[n]:.0f} MiB" for n in sorted(mib)))
    if len(nodes) > 1:
        log_fn("WARNING: over 1% of the memory is on more than one NUMA node; "
               "benchmarks must stay on one (bench/pin.sh)")
    return ";".join(str(n) for n in nodes)


def model_files(gguf_path) -> str:
    """The `model_file` value: name and size in bytes of each .gguf file that the loader reads (every
    .gguf file in GGUF_PATH), e.g. 'DeepSeek-V2-Lite-Chat.Q4_K_M.gguf:10364416768'; '-' if none."""
    if not gguf_path:
        return "-"
    p = Path(gguf_path)
    files = sorted(p.glob("*.gguf")) if p.is_dir() else [p]
    return ";".join(f"{f.name}:{f.stat().st_size}" for f in files if f.is_file()) or "-"


def check_output(ids) -> None:
    """Stop when every generated token is id 0: the model computed NaN (tests/golden/README.md,
    "Earlier problem"), so the run does not measure a working model."""
    if len(ids) >= 8 and not any(ids):
        sys.exit(f"the model generated {len(ids)} x token id 0 (NaN; see tests/golden/README.md): "
                 "not a valid measurement, stopping")


def git_commit() -> str:
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_levels(raw, cores: int) -> list:
    out = []
    for v in raw:
        n = cores if str(v).lower() == "all" else int(v)
        if n > 2 * cores:
            log(f"skipping level {n}: more than 2 x physical cores ({cores})")
            continue
        if n not in out:
            out.append(n)
    return out


def tool_commands(cfg: dict, build_dir: str) -> dict:
    """tool name -> (command template, implementation label). Unusable tools are left out."""
    have_stressng = shutil.which("stress-ng") is not None
    tools = {}
    for name, tmpl in cfg["tools"].items():
        if "stress-ng" in tmpl and not have_stressng:
            fb = cfg.get("fallback_tools", {}).get(name)
            if not fb:
                log(f"skipping tool '{name}': stress-ng not found and no fallback")
                continue
            tools[name] = (fb, "python")
        elif "{build_dir}" in tmpl:
            if not build_dir or not (Path(build_dir) / "Makefile").exists():
                log(f"skipping tool '{name}': no configured build tree (set TOOL_BUILD_DIR; "
                    "scripts/setup_hybrimoe.sh tools makes one)")
                continue
            tools[name] = (tmpl, "make")
        else:
            tools[name] = (tmpl, tmpl.split()[0])
    return tools


from src.gpu.expert_place import place_all  # noqa: E402  (--experts; also the driver's)


def tool_argv(cmd: str, tool_cores: str) -> list:
    """`same` (""): the engine's CPUs; a CPU list: taskset -c; `nodeN`: every CPU and the memory of
    NUMA node N (numactl --cpunodebind=N --membind=N), so the tool shares no core, L3, memory
    controller or turbo budget with the engine when N is the other socket. The job's own
    --membind (bench/pin.sh) would otherwise put the tool's pages on the engine's node."""
    argv = ["/bin/bash", "-c", cmd]
    if tool_cores.startswith("node"):
        n = int(tool_cores[4:])
        return ["numactl", f"--cpunodebind={n}", f"--membind={n}"] + argv
    if tool_cores:
        return ["taskset", "-c", tool_cores] + argv
    return argv


def tool_cpus(pid: int) -> str:
    """The CPUs a started tool may run on (Cpus_allowed_list), to log that a placement took effect."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


def start_tool(cmd: str, tool_cores: str) -> subprocess.Popen:
    argv = tool_argv(cmd, tool_cores)
    return subprocess.Popen(argv, cwd=REPO, start_new_session=True, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def stop_tool(p: subprocess.Popen) -> None:
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


class HybriMoEEngine:
    name = "hybrimoe"

    def __init__(self, cfg: dict, cpu_infer: int):
        import generate_tokens as gt
        p = argparse.ArgumentParser()
        gt.add_model_args(p)
        self.args = p.parse_args([])
        self.args.cache_size = int(cfg["cache_size"])
        self.args.prefetch_size = int(cfg["prefetch_size"])
        self.args.cpu_infer = cpu_infer
        self.args.max_new_tokens = int(cfg["decode_tokens"])
        # decode as one captured CUDA graph per step (ktransformers' own path, which sends every routed
        # expert to the CPU and skips HSS and the cache, scripts/setup_hybrimoe.md item 12); off in the
        # driver, whose KV offload replaces the cache tensors a graph holds (src/interfaces.py)
        self.args.use_cuda_graph = bool(cfg.get("use_cuda_graph", False))
        log(f"use_cuda_graph: {self.args.use_cuda_graph}")
        gt.check_args(self.args)
        self.gt = gt
        self.model_file = model_files(self.args.gguf_path)
        log(f"model file: {self.model_file}")
        t0 = time.time()
        self.model, self.tok, self.config = gt.load_model(self.args)
        log(f"model loaded in {time.time() - t0:.0f}s")
        self.counts = [0, 0]
        self._count_experts()

    def _count_experts(self) -> None:
        """Count where HybriMoE's scheduler puts decode experts (CPU vs GPU); no other change."""
        from ktransformers.operators.experts import KExpertsCache
        eng, orig_hss = self, KExpertsCache.HSS

        def hss(cache, *a, **kw):
            cpu_q, gpu_q, idx = orig_hss(cache, *a, **kw)
            eng.counts[0] += len(cpu_q)
            eng.counts[1] += len(gpu_q)
            return cpu_q, gpu_q, idx

        KExpertsCache.HSS = hss

    def set_experts(self, mode: str) -> None:
        """--experts gpu|cpu: every decode expert on one side (place_all); counts follow what is sent."""
        from ktransformers.operators.experts import KExpertsCache
        from src.gpu.expert_place import install
        eng = self

        def counted(res, new):
            eng.counts[0] += len(new[0]) - len(res[0])
            eng.counts[1] += len(new[1]) - len(res[1])

        install(KExpertsCache._instance, mode, on_place=counted)

    def generate(self, prompt: str):
        self.counts = [0, 0]
        return self.gt.generate(self.model, self.tok, self.config, prompt, self.args)


class MockEngine:
    """CPU-only stand-in: each 'token' is a few matrix-vector products on cpu_infer - 1 threads."""
    name = "mock"
    counts = (0, 0)
    model_file = "-"

    def __init__(self, cfg: dict, cpu_infer: int):
        threads = str(max(1, cpu_infer - 1))
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = threads
        import numpy as np
        self.np = np
        self.tokens = int(cfg["decode_tokens"])
        rng = np.random.default_rng(0)
        self.w = rng.standard_normal((2048, 2048), dtype=np.float32) / 64
        self.x = rng.standard_normal(2048, dtype=np.float32)

    def generate(self, prompt: str):
        np, x = self.np, self.x
        t0 = time.perf_counter()
        x = np.tanh(self.w @ x)
        prefill = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(1, self.tokens):
            for _ in range(8):
                x = np.tanh(self.w @ x)
        return list(range(self.tokens)), prefill, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(REPO / "configs" / "tool_slowdown.yaml"))
    ap.add_argument("--out", required=True, help="new CSV file (never overwritten)")
    ap.add_argument("--engine", choices=["hybrimoe", "mock"], default="hybrimoe")
    ap.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0])
    ap.add_argument("--runs", type=int, help="override 'runs' in the config")
    ap.add_argument("--cpu_infer", type=int, help="override 'cpu_infer' in the config")
    ap.add_argument("--tool_cores", default=os.environ.get("TOOL_CORES", "same"),
                    help="space-separated placements for the tool: 'same' (HybriMoE's CPUs), a CPU list "
                         "in taskset -c format, or nodeN (every CPU and the memory of NUMA node N); default: same")
    ap.add_argument("--use_cuda_graph", action="store_true",
                    help="decode through CUDA graphs (ktransformers' path: every routed expert on the CPU, "
                         "HSS and the expert cache skipped; compare with --experts cpu for the graph alone)")
    ap.add_argument("--experts", choices=["hss", "gpu", "cpu"], default="hss",
                    help="where decode experts run: HybriMoE's split (default), or all on the GPU or the CPU")
    ap.add_argument("--pin_decode", type=int, metavar="CPU",
                    help="pin the decoding (main) thread to CPU; every other thread of this process "
                         "keeps off it (src/driver/smt_probe.py DecodePin)")
    ap.add_argument("--reserve_sibling", action="store_true",
                    help="with --pin_decode: our other threads also keep off CPU's hyperthread sibling")
    ap.add_argument("--keep_free", default="",
                    help="with --pin_decode: CPUs (taskset -c format) our other threads keep off, e.g. the "
                         "stressor placements, so a tool there meets only the decoding thread")
    ap.add_argument("--layer_graphs", action="store_true",
                    help="CUDA graphs for each layer's attention and norms, HSS and the MoE eager "
                         "(src/gpu/layer_graphs.py); not with --use_cuda_graph")
    ap.add_argument("--phase_times", action="store_true",
                    help="time the main thread's decode phases per run (src/gpu/decode_phases.py) into the "
                         "ph_* columns; not with --use_cuda_graph (a graph replay runs no Python)")
    ap.add_argument("--cache_size", type=int,
                    help="override 'cache_size' in the config (experts per layer on the GPU; 64 = every "
                         "expert of DeepSeek-V2-Lite, so --experts gpu never loads one)")
    ap.add_argument("--levels", help="override 'levels' in the config, e.g. all or 4,all")
    ap.add_argument("--tools", help="override which tools run, e.g. build,vm")
    ap.add_argument("--quick", action="store_true",
                    help="harness check: 1 run, no warm-up, 16 tokens, 1 s waits")
    args = ap.parse_args()
    require_linux()

    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.runs:
        cfg["runs"] = args.runs
    if args.cpu_infer:
        cfg["cpu_infer"] = args.cpu_infer
    if args.use_cuda_graph:
        cfg["use_cuda_graph"] = True
    if args.cache_size:
        cfg["cache_size"] = args.cache_size
    if args.phase_times and args.use_cuda_graph:
        sys.exit("--phase_times and --use_cuda_graph exclude each other: a graph replay runs no Python")
    if args.levels:
        cfg["levels"] = [x if x == "all" else int(x) for x in args.levels.split(",")]
    if args.tools:
        keep = args.tools.split(",")
        cfg["tools"] = {k: v for k, v in cfg["tools"].items() if k in keep}
        cfg["fallback_tools"] = {k: v for k, v in cfg.get("fallback_tools", {}).items() if k in keep}
    if args.quick:
        cfg.update(runs=1, warmup_runs=0, decode_tokens=16, tool_warmup_s=1, cooldown_s=1)

    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten (pick a new name)")
    out.parent.mkdir(parents=True, exist_ok=True)

    cpus = os.sched_getaffinity(0)
    cores_str, phys = cpu_list(cpus), physical_cores(cpus)
    placements = args.tool_cores.split() or ["same"]
    cpu_infer = min(10, phys) if str(cfg["cpu_infer"]).lower() == "auto" else int(cfg["cpu_infer"])
    build_dir = os.environ.get("TOOL_BUILD_DIR", cfg.get("build_dir", ""))
    tools = tool_commands(cfg, build_dir)
    levels = [n for n in parse_levels(cfg["levels"], phys) if n > 0]
    conditions = [("none", 0, "-")] + [(t, n, pl) for pl in placements for t in tools for n in levels]
    log(f"CPUs {cores_str} ({phys} physical cores), tool placements {placements}, "
        f"cpu_infer {cpu_infer}, conditions {conditions}")
    log(f"{len(conditions)} conditions x ({cfg['warmup_runs']} warm-up + {cfg['runs']} measured) rounds")

    current = {"proc": None}       # the running tool, stopped if we are killed (tmux kill-session, ^C)

    def on_signal(signum, frame):
        if current["proc"] is not None:
            stop_tool(current["proc"])
        sys.exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, on_signal)

    engine = (HybriMoEEngine if args.engine == "hybrimoe" else MockEngine)(cfg, cpu_infer)
    if args.experts != "hss":
        if args.engine != "hybrimoe":
            sys.exit("--experts needs the hybrimoe engine")
        engine.set_experts(args.experts)
        log(f"experts: every decode expert on the {args.experts.upper()}")
    graphs = None
    if args.layer_graphs:
        if args.engine != "hybrimoe" or args.use_cuda_graph:
            sys.exit("--layer_graphs needs the hybrimoe engine and no --use_cuda_graph")
        sys.path.insert(0, str(REPO))
        from src.gpu.layer_graphs import LayerGraphs
        graphs = LayerGraphs(engine.model)
        try:
            from ktransformers.operators.flashinfer_wrapper import flashinfer_enabled
        except ImportError:
            flashinfer_enabled = "?"
        log(f"layer graphs on {len(graphs.layers)} decoder layers (flashinfer: {flashinfer_enabled})")
    decode_cpu = "-"
    if args.pin_decode is not None:
        if "same" in placements:
            sys.exit("--pin_decode: give the tools CPU lists (--tool_cores), not 'same' (a tool would "
                     "inherit the decoding thread's CPU)")
        sys.path.insert(0, str(REPO))
        from src.driver.smt_probe import DecodePin, parse_cpu_list
        engine.generate(cfg["prompt"])          # every thread (expert pool, CUDA's) exists before pinning
        pin = DecodePin(args.pin_decode, args.reserve_sibling,
                        keep_free=parse_cpu_list(args.keep_free) if args.keep_free else ())
        reserved = pin.install()
        pin.enter()                             # tools start from this thread, but each gets taskset -c
        decode_cpu = str(args.pin_decode)
        log(f"decoding thread on CPU {args.pin_decode}; other threads on {cpu_list(pin.others)} "
            f"(kept free: {cpu_list(reserved | pin.keep_free)})")
    phases = None
    if args.phase_times:
        if args.engine != "hybrimoe":
            sys.exit("--phase_times needs the hybrimoe engine")
        sys.path.insert(0, str(REPO))
        from src.gpu.decode_phases import DecodePhases
        phases = DecodePhases()                 # last: it also times set_experts' wrapper
        log("phase times: on")
    mem_nodes = report_memory(log)
    commit = git_commit()
    config_name = os.path.relpath(args.config, REPO)

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        rounds = int(cfg["warmup_runs"]) + int(cfg["runs"])
        for r in range(rounds):
            measured = r >= int(cfg["warmup_runs"])
            run_id = r - int(cfg["warmup_runs"]) + 1
            for tool, n, placement in conditions:
                proc = None
                impl = "-"
                if tool != "none":
                    tmpl, impl = tools[tool]
                    cmd = tmpl.format(n=n, build_dir=shlex.quote(build_dir), python=shlex.quote(sys.executable))
                    proc = current["proc"] = start_tool(cmd, "" if placement == "same" else placement)
                    time.sleep(float(cfg["tool_warmup_s"]))
                    if r == 0:
                        log(f"tool '{tool}' n={n} on {placement}: CPUs allowed {tool_cpus(proc.pid)}")
                    if proc.poll() is not None:
                        log(f"WARNING: tool '{tool}' n={n} exited early (code {proc.returncode}): {cmd}")
                load_1m = os.getloadavg()[0]
                if graphs is not None:
                    graphs.stats.reset()
                if phases is not None:
                    phases.reset()
                try:
                    ids, prefill_s, decode_s = engine.generate(cfg["prompt"])
                finally:
                    if proc is not None:
                        stop_tool(proc)
                        current["proc"] = None
                check_output(ids)
                tps = (len(ids) - 1) / decode_s if decode_s > 0 and len(ids) > 1 else float("nan")
                row = dict(commit=commit, machine=args.machine, config=config_name,
                           run=run_id if measured else 0,
                           time=datetime.datetime.now().isoformat(timespec="seconds"),
                           tool=tool, tool_impl=impl, tool_threads=n, cores=cores_str,
                           physical_cores=phys, mem_nodes=mem_nodes, tool_cores=placement,
                           cpu_infer=cpu_infer, cache_size=cfg["cache_size"], engine=engine.name,
                           model_file=engine.model_file,
                           tokens=len(ids), prefill_s=f"{prefill_s:.4f}", decode_s=f"{decode_s:.4f}",
                           decode_tok_s=f"{tps:.3f}", ms_per_token=f"{1000 / tps:.2f}" if tps == tps else "nan",
                           cpu_experts=engine.counts[0], gpu_experts=engine.counts[1],
                           load_1m=f"{load_1m:.2f}", experts=args.experts, decode_cpu=decode_cpu,
                           layer_graphs=int(graphs is not None),
                           **(graphs.stats.summary() if graphs is not None else
                              dict(graph_replays=0, graph_eager=0, graph_failures=0, graph_capture_s=0)))
                row.pop("graph_captures", None)
                if phases is not None:
                    ms = phases.per_token(decode_s, len(ids) - 1)
                    pct = phases.percentiles()
                    row.update({f"ph_{k}": f"{ms[k]:.2f}" for k in PH_COLS})
                    row.update(ph_layer_p50=f"{pct['layer_p50']:.3f}", ph_cw_p99=f"{pct['cw_p99']:.3f}")
                    log("phases ms/token: " + " ".join(f"{k} {ms[k]:.1f}" for k in PH_COLS))
                tag = f"run {run_id}" if measured else "warm-up"
                if graphs is not None:
                    gs = graphs.stats.summary()
                    log(f"layer graphs: {gs['graph_replays']} replayed, {gs['graph_eager']} eager layer-steps, "
                        f"capture {gs['graph_capture_s']:.3f} s, failures so far {gs['graph_failures']}")
                    if gs["graph_replays"] == 0:
                        log("WARNING: no layer-step ran from a graph in this run (see the capture errors above)")
                log(f"{tag}: {tool:<5} n={n:<3} on {placement:<12} {tps:7.2f} tok/s  ({len(ids)} tokens, "
                    f"cpu/gpu experts {engine.counts[0]}/{engine.counts[1]}, load {load_1m:.1f})")
                if measured:
                    w.writerow(row)
                    f.flush()
                time.sleep(float(cfg["cooldown_s"]))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
