#!/usr/bin/env python
"""How much decoding slows a tool down (R3): the same fixed-work tool alone and while a session decodes.

    python bench/tool_under_decode.py --config configs/tool_under_decode.yaml --out x.csv
    python bench/tool_under_decode.py --engine mock --quick ...      # no GPU: checks the harness

The reverse of bench/tool_slowdown.py, which measures decode speed while a tool runs. Here the tool
does a fixed amount of work (a clean build of build_c, a fixed number of stress-ng vm operations)
and its wall time is the measurement:

    alone    the tool alone, the model loaded and idle
    decode   the tool while one session decodes without a pause (generate() in a loop on a
             thread, started `decode_warmup_s` before the tool), the worst case for a tool that
             runs while other sessions decode

Placement, for the whole process (one per run, as bench/sweep.py's tool_cores_apart):
    same     the tool on this process's CPUs, shared with the decode process (HybriMoE today)
    apart N  the tool on the top N physical cores, the decode process on the others, confined
             before the model loads (what TACO's CPU side gives a tool that gets its cores)

Rounds interleave the conditions (alone, decode, alone, ...) after `warmup_runs` discarded rounds.
One CSV row per measured condition: tool_s, and for `decode` the tokens decoded meanwhile and their
rate. Read: tool_s(decode) / tool_s(alone) per tool and placement; median over rounds.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
sys.path.insert(0, str(REPO / "scripts"))
import tool_slowdown as ts  # noqa: E402

COLUMNS = ["commit", "machine", "time", "round", "placement", "tool", "condition", "tool_s", "tool_exit",
           "decode_tokens", "decode_tok_s", "cores", "tool_cores", "cpu_infer", "cache_size", "engine",
           "model_file", "load_1m"]


def log(msg: str) -> None:
    print(f"[tool_under_decode {datetime.datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


class Decoder:
    """generate() in a loop on a thread until stop(); counts decoded tokens and decode time."""

    def __init__(self, engine, prompt: str):
        self.engine, self.prompt = engine, prompt
        self._stop = threading.Event()
        self.tokens, self.decode_s, self.error = 0, 0.0, None
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ids, _prefill_s, decode_s = self.engine.generate(self.prompt)
                ts.check_output(ids)
                self.tokens += max(0, len(ids) - 1)
                self.decode_s += decode_s
        except BaseException as e:          # reported by stop(), not lost on the thread
            self.error = e

    def start(self) -> "Decoder":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._t.join()
        if self.error is not None:
            raise RuntimeError(f"decode loop failed: {self.error!r}")


def run_tool(cmd: str, tool_cores: str, timeout_s: float):
    """Wall time and exit code of one run of the tool (its own process group, pinned if asked)."""
    t0 = time.perf_counter()
    p = ts.start_tool(cmd, tool_cores)
    try:
        code = p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        ts.stop_tool(p)
        code = 124
    return time.perf_counter() - t0, code


def vm_work(seconds: float) -> int:
    """Work units of shared_vs_partitioned.py's vm worker so that one worker alone takes about
    `seconds` here (its own calibration): a memory-bound tool with fixed work and a known length."""
    sys.path.insert(0, str(REPO / "src" / "cpu"))
    import shared_vs_partitioned as svp
    return svp.calibrate("vm", seconds)


def tool_commands(cfg: dict, build_dir: str, work=None) -> dict:
    """The tools' shell commands. {vm_work} is calibrated once per run (vm_seconds in the config)."""
    out = {}
    for name, spec in cfg["tools"].items():
        if "{vm_work}" in spec and work is None:
            work = vm_work(float(cfg.get("vm_seconds", 30)))
            log(f"vm worker calibrated: {work} passes for about {cfg.get('vm_seconds', 30)} s alone")
        out[name] = spec.format(build_dir=build_dir, python=sys.executable, vm_work=work, repo=REPO)
    return out


def summary(path) -> str:
    rows = list(csv.DictReader(open(path)))
    groups = {}
    for r in rows:
        groups.setdefault((r["placement"], r["tool"]), {}).setdefault(r["condition"], []).append(float(r["tool_s"]))
    lines = ["| placement | tool | alone s (median) | while decoding s | slowdown |", "|---|---|---|---|---|"]
    for (pl, tool), c in sorted(groups.items()):
        a, d = c.get("alone", []), c.get("decode", [])
        if a and d:
            ma, md = statistics.median(a), statistics.median(d)
            lines.append(f"| {pl} | {tool} | {ma:.2f} | {md:.2f} | {100 * (md / ma - 1):+.1f}% |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(REPO / "configs" / "tool_under_decode.yaml"))
    ap.add_argument("--engine", choices=("hybrimoe", "mock"), default="hybrimoe")
    ap.add_argument("--apart", type=int, default=0, help="physical cores set aside for the tool (0: same)")
    ap.add_argument("--quick", action="store_true", help="1 round, no warm-up round")
    ap.add_argument("--out", required=False)
    ap.add_argument("--machine", default=os.environ.get("MACHINE", ""))
    ap.add_argument("--summary", metavar="CSV")
    a = ap.parse_args(argv)
    if a.summary:
        print(summary(a.summary))
        return 0
    if not a.out:
        ap.error("--out is required")
    import yaml
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    build_dir = os.environ.get("TOOL_BUILD_DIR", "")
    tools = tool_commands(cfg, build_dir)
    if any("{build_dir}" in s for s in cfg["tools"].values()) and not build_dir:
        raise SystemExit("TOOL_BUILD_DIR must point at a copy of bench/toy_repos/c_build")

    cpus = sorted(os.sched_getaffinity(0))
    placement, tool_cpus = "same", ""
    if a.apart:
        import sweep
        decode_cpus, tool_list = sweep.split_cpus(cpus, a.apart)
        sweep.confine_process(decode_cpus)     # before the model loads: its threads inherit it
        placement, tool_cpus, cpus = f"apart{a.apart}", ts.cpu_list(tool_list), decode_cpus
        log(f"decode on CPUs {ts.cpu_list(decode_cpus)}, tools on CPUs {tool_cpus}")
    phys = ts.physical_cores(cpus)
    cpu_infer = int(cfg["cpu_infer"]) if str(cfg.get("cpu_infer", "auto")) != "auto" else min(10, phys)
    engine = (ts.HybriMoEEngine if a.engine == "hybrimoe" else ts.MockEngine)(cfg, cpu_infer)
    if a.apart:
        import sweep
        outside = sweep.threads_outside(cpus)
        if outside:
            raise SystemExit(f"{len(outside)} threads of the decode process may run outside CPUs "
                             f"{ts.cpu_list(cpus)}; the point would not measure what it says")
    engine.generate(cfg["prompt"])          # first call: warm-up, not measured

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                            text=True).stdout.strip() or "?"
    rounds = 1 if a.quick else int(cfg["runs"])
    warm = 0 if a.quick else int(cfg["warmup_runs"])
    timeout = float(cfg.get("tool_timeout_s", 600))
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for rnd in range(warm + rounds):
            measured = rnd >= warm
            for tool, cmd in tools.items():
                for cond in ("alone", "decode"):
                    dec = None
                    if cond == "decode":
                        dec = Decoder(engine, cfg["prompt"]).start()
                        time.sleep(float(cfg["decode_warmup_s"]))
                        tok0, dec_s0 = dec.tokens, dec.decode_s
                    tool_s, code = run_tool(cmd, tool_cpus, timeout)
                    toks = rate = ""
                    if dec is not None:
                        dec.stop()                  # waits for the call in progress and counts it (R4, #133)
                        toks, ds = dec.tokens - tok0, dec.decode_s - dec_s0
                        rate = f"{toks / ds:.2f}" if ds > 0 else ""
                    log(f"{'round ' + str(rnd - warm) if measured else 'warm-up'}: {placement} {tool} {cond}: "
                        f"{tool_s:.2f} s (exit {code})" + (f", {toks} tokens decoded meanwhile" if dec else ""))
                    if measured:
                        w.writerow(dict(commit=commit, machine=a.machine,
                                        time=time.strftime("%Y-%m-%dT%H:%M:%S"), round=rnd - warm,
                                        placement=placement, tool=tool, condition=cond,
                                        tool_s=f"{tool_s:.3f}", tool_exit=code, decode_tokens=toks,
                                        decode_tok_s=rate, cores=ts.cpu_list(cpus), tool_cores=tool_cpus or "-",
                                        cpu_infer=cpu_infer, cache_size=cfg["cache_size"], engine=engine.name,
                                        model_file=engine.model_file, load_1m=f"{os.getloadavg()[0]:.2f}"))
                        f.flush()
                    time.sleep(float(cfg["cooldown_s"]))
    print(summary(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
