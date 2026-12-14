#!/usr/bin/env python3
"""R1, 12/03 (#174 X0): does a tool on *other* cores slow the decoding core through the clock?

R2 found (#152, #105) that a CPU-bound tool on physical cores of its own still costs decoding 6-7%,
the same share in every phase, which looks like clock frequency rather than cache or memory. The
server's governor is `powersave` with turbo on (#172), so a core's clock depends on how many other
cores are busy. This probe measures that with no root and no perf:

  victim   one ALU-bound worker pinned to the decoding thread's CPU (--victim_cpu, default 9 as in
           `--pin_decode 9`); its rate (stress-ng bogo ops/s, real time) is proportional to its clock
  stressor started 2 s before the victim on other CPUs, one condition at a time:
           alone, spin on 4 / 8 other physical cores, spin on every other CPU of the node except the
           victim's core and sibling, vm (memory-bound) on 4 other cores, spin on 4 cores of the other
           socket, spin on the victim's SMT sibling (reference: shares the core)
  sampler  scaling_cur_freq of the victim and the stressor CPUs every 0.2 s

Each round runs every condition, in an order rotated per round to spread drift; --rounds rounds.
Throughput lost = 1 - rate / rate(alone), in percent (the paper's rule, #85).

Also prints the topology and frequency settings next to the results (GPU attachment, NUMA, P-state).

Usage:  python3 bench/clock_probe.py --out $JOB_DIR            (about 7 min with the defaults)
        python3 bench/clock_probe.py --smoke --out /tmp/x       (one round of 3 s per condition)
        python3 bench/clock_probe.py --dry_run                  (print the plan, run nothing)
Writes clock_probe.md (summary), clock_rounds.csv, clock_samples.csv and hw_probe.txt to --out.
Exit 1 only if no condition could run at all.
"""
import argparse
import csv
import os
import re
import shutil
import signal
import statistics as st
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
SYS_CPU = "/sys/devices/system/cpu"
SYS_NODE = "/sys/devices/system/node"


# ---------------------------------------------------------------- topology
def parse_list(s: str) -> List[int]:
    """'0-9,20-29' -> [0..9, 20..29]."""
    out: List[int] = []
    for part in s.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def siblings(cpu: int) -> List[int]:
    s = read(f"{SYS_CPU}/cpu{cpu}/topology/thread_siblings_list")
    return parse_list(s) if s else [cpu]


def node_of(cpu: int) -> Optional[int]:
    if not os.path.isdir(SYS_NODE):
        return None
    for d in sorted(os.listdir(SYS_NODE)):
        if re.fullmatch(r"node\d+", d):
            cl = read(f"{SYS_NODE}/{d}/cpulist")
            if cl and cpu in parse_list(cl):
                return int(d[4:])
    return None


def node_cpus(node: int) -> List[int]:
    cl = read(f"{SYS_NODE}/node{node}/cpulist")
    return parse_list(cl) if cl else []


def allowed_cpus() -> List[int]:
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def physical_firsts(cpus: List[int]) -> List[int]:
    """One CPU per physical core (the lowest sibling), in order."""
    seen, out = set(), []
    for c in cpus:
        first = min(siblings(c))
        if first not in seen:
            seen.add(first)
            out.append(first)
    return out


def cpus_str(cpus: List[int]) -> str:
    return ",".join(str(c) for c in cpus)


# ---------------------------------------------------------------- plan
def build_plan(victim: int) -> List[dict]:
    vsib = siblings(victim)
    node = node_of(victim)
    here = node_cpus(node) if node is not None else allowed_cpus()
    others_phys = [c for c in physical_firsts(here) if c not in vsib]
    rest = [c for c in here if c not in vsib]                     # every other CPU of the node
    plan = [{"name": "alone", "kind": None, "cpus": [], "what": "victim alone"}]
    if len(others_phys) >= 4:
        four = others_phys[-4:]                                   # the 4 cores next to the victim (5-8 on r5)
        plan.append({"name": "spin_4_other", "kind": "cpu", "cpus": four,
                     "what": "CPU-bound, 4 other physical cores (one thread each)"})
        plan.append({"name": "vm_4_other", "kind": "vm", "cpus": four,
                     "what": "memory-bound (stress-ng --vm), same 4 cores"})
    if len(others_phys) >= 8:
        plan.append({"name": "spin_8_other", "kind": "cpu", "cpus": others_phys[-8:],
                     "what": "CPU-bound, 8 other physical cores"})
    if rest:
        plan.append({"name": "spin_node_rest", "kind": "cpu", "cpus": rest,
                     "what": "CPU-bound, every other CPU of the node (both hyperthreads), victim's core free"})
    sib = [c for c in vsib if c != victim]
    if sib:
        plan.append({"name": "spin_sibling", "kind": "cpu", "cpus": sib[:1],
                     "what": "CPU-bound on the victim's SMT sibling (shares the core; reference)"})
    if node is not None:
        far = [n for n in range(0, 8) if n != node and node_cpus(n)]
        if far:
            fp = physical_firsts(node_cpus(far[0]))[:4]
            plan.append({"name": "spin_4_far_node", "kind": "cpu", "cpus": fp,
                         "what": f"CPU-bound, 4 cores of node {far[0]} (other socket)"})
    return plan


# ---------------------------------------------------------------- workers
def have_stressng() -> bool:
    return shutil.which("stress-ng") is not None


def taskset_prefix(cpus: List[int]) -> List[str]:
    return ["taskset", "-c", cpus_str(cpus)] if shutil.which("taskset") else []


def stressor_cmd(kind: str, cpus: List[int]) -> List[str]:
    n = len(cpus)
    if have_stressng():
        if kind == "cpu":
            body = ["stress-ng", "--cpu", str(n), "--cpu-method", "int64", "--timeout", "3600s"]
        else:
            body = ["stress-ng", "--vm", str(n), "--vm-bytes", "1G", "--timeout", "3600s"]
    else:
        body = [sys.executable, os.path.join(HERE, "stressors.py"), kind, str(n)] + \
               (["--bytes", "1G"] if kind == "vm" else [])
    return taskset_prefix(cpus) + body


SPIN = ("import time,sys\nend=time.time()+float(sys.argv[1]);n=0;x=1\n"
        "while time.time()<end:\n"
        "  for _ in range(20000): x=(x*1103515245+12345)&0x7FFFFFFF\n"
        "  n+=20000\nprint('PYSPIN',n/float(sys.argv[1]))\n")


def run_victim(victim: int, seconds: float, yaml_path: str) -> Dict[str, object]:
    """Returns {'rate': ops/s or None, 'raw': text, 'cmd': str}."""
    if have_stressng():
        cmd = taskset_prefix([victim]) + ["stress-ng", "--cpu", "1", "--cpu-method", "int64",
                                          "--timeout", f"{int(seconds)}s", "--metrics-brief",
                                          "--yaml", yaml_path]
    else:
        cmd = taskset_prefix([victim]) + [sys.executable, "-c", SPIN, str(seconds)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    raw = (p.stdout or "") + (p.stderr or "")
    rate = parse_rate(raw, yaml_path)
    return {"rate": rate, "raw": raw, "cmd": " ".join(cmd), "rc": p.returncode}


def parse_rate(raw: str, yaml_path: str) -> Optional[float]:
    y = read(yaml_path) if yaml_path and os.path.exists(yaml_path) else None
    if y:
        m = re.search(r"bogo-ops-per-second-real-time:\s*([0-9.eE+]+)", y)
        if m:
            return float(m.group(1))
    # metrics-brief line: "... cpu   <bogo ops> <real time> <usr> <sys> <ops/s real> <ops/s usr+sys>"
    m = re.search(r"\]\s+cpu\s+(\d+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", raw)
    if m:
        return float(m.group(3))
    m = re.search(r"PYSPIN\s+([0-9.eE+]+)", raw)
    if m:
        return float(m.group(1))
    return None


def cpus_allowed_of(pid: int) -> Optional[str]:
    s = read(f"/proc/{pid}/status")
    if not s:
        return None
    m = re.search(r"Cpus_allowed_list:\s*(\S+)", s)
    return m.group(1) if m else None


# ---------------------------------------------------------------- sampler
class Sampler(threading.Thread):
    def __init__(self, cpus: List[int], period: float = 0.2):
        super().__init__(daemon=True)
        self.cpus, self.period = sorted(set(cpus)), period
        self.label = ("", 0)
        self.rows: List[tuple] = []
        self.stop_ev = threading.Event()
        self.t0 = time.time()

    def run(self):
        while not self.stop_ev.is_set():
            t = time.time() - self.t0
            for c in self.cpus:
                v = read(f"{SYS_CPU}/cpu{c}/cpufreq/scaling_cur_freq")
                if v and v.isdigit():
                    self.rows.append((self.label[0], self.label[1], round(t, 2), c, int(v) / 1000.0))
            self.stop_ev.wait(self.period)


def mean_mhz(rows, cond, rnd, cpus) -> Optional[float]:
    v = [r[4] for r in rows if r[0] == cond and r[1] == rnd and r[3] in cpus]
    return st.mean(v) if v else None


# ---------------------------------------------------------------- topology text
def sh(cmd: str) -> str:
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        return (p.stdout + p.stderr).strip() or "(no output)"
    except Exception as e:                       # noqa: BLE001 - a probe never stops on one command
        return f"(failed: {e})"


def topology_text(victim: int) -> str:
    out = []

    def sec(t, body):
        out.append(f"\n=== {t}\n{body}")

    sec("GPU attachment (nvidia-smi topo -m)", sh("nvidia-smi topo -m"))
    sec("GPUs", sh("nvidia-smi --query-gpu=index,name,pci.bus_id --format=csv"))
    sec("CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER",
        f"{os.environ.get('CUDA_VISIBLE_DEVICES')} / {os.environ.get('CUDA_DEVICE_ORDER')}")
    sec("NUMA (numactl -H)", sh("numactl -H"))
    sec("this job's CPUs (affinity)", cpus_str(allowed_cpus()))
    ps = "/sys/devices/system/cpu/intel_pstate"
    sec("intel_pstate", "\n".join(f"{f}: {read(ps + '/' + f)}" for f in
                                  ["status", "no_turbo", "max_perf_pct", "min_perf_pct", "turbo_pct",
                                   "num_pstates", "hwp_dynamic_boost"]))
    c = f"{SYS_CPU}/cpu{victim}/cpufreq"
    sec(f"cpu{victim} cpufreq", "\n".join(f"{f}: {read(c + '/' + f)}" for f in
                                         ["scaling_driver", "scaling_governor", "base_frequency",
                                          "cpuinfo_min_freq", "cpuinfo_max_freq", "scaling_min_freq",
                                          "scaling_max_freq", "energy_performance_preference"]))
    sec("stress-ng", sh("stress-ng --version") if have_stressng() else "missing (python fallback used)")
    sec("idle clock, all CPUs (MHz, /proc/cpuinfo)", sh("grep MHz /proc/cpuinfo | awk '{print $4}' | tr '\\n' ' '"))
    return "\n".join(out)


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--victim_cpu", type=int, default=9)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--settle", type=float, default=2.0, help="stressor runs this long before the victim")
    ap.add_argument("--cool", type=float, default=2.0, help="pause after each condition")
    ap.add_argument("--out", default=os.environ.get("JOB_DIR", "."))
    ap.add_argument("--smoke", action="store_true", help="1 round, 3 s per condition")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.rounds, a.seconds, a.settle, a.cool = 1, 3.0, 0.5, 0.5

    plan = build_plan(a.victim_cpu)
    print(f"victim cpu {a.victim_cpu}, siblings {siblings(a.victim_cpu)}, node {node_of(a.victim_cpu)}, "
          f"stress-ng {'yes' if have_stressng() else 'no (python fallback)'}")
    for c in plan:
        print(f"  {c['name']:16s} {c['kind'] or '-':4s} cpus [{cpus_str(c['cpus'])}]  {c['what']}")
    est = a.rounds * len(plan) * (a.seconds + a.settle + a.cool)
    print(f"{a.rounds} rounds x {len(plan)} conditions, about {est / 60:.1f} min")
    if a.dry_run:
        return 0

    os.makedirs(a.out, exist_ok=True)
    topo = topology_text(a.victim_cpu)
    with open(os.path.join(a.out, "hw_probe.txt"), "w") as f:
        f.write(topo + "\n")
    print(topo)

    watch = [a.victim_cpu] + sorted({c for p in plan for c in p["cpus"]})
    smp = Sampler(watch)
    smp.start()
    rounds: List[dict] = []
    names = [p["name"] for p in plan]
    for r in range(a.rounds):
        order = names[r % len(names):] + names[:r % len(names)]
        for name in order:
            p = next(x for x in plan if x["name"] == name)
            proc, allowed = None, None
            if p["kind"]:
                cmd = stressor_cmd(p["kind"], p["cpus"])
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                        text=True, start_new_session=True)
            smp.label = (name, r)
            time.sleep(a.settle)
            refused = None
            if proc is not None:
                if proc.poll() is not None:              # taskset refused, or the stressor died
                    refused = (proc.stderr.read() or "").strip()[:200] or f"exit {proc.returncode}"
                else:
                    allowed = cpus_allowed_of(proc.pid)
            yp = os.path.join(a.out, f".victim_{name}_{r}.yaml")
            v = run_victim(a.victim_cpu, a.seconds, yp)
            smp.label = ("", r)
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
                except Exception:                        # noqa: BLE001
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:                    # noqa: BLE001
                        pass
            if os.path.exists(yp):
                os.remove(yp)
            row = {"round": r, "condition": name, "stressor_cpus": cpus_str(p["cpus"]),
                   "stressor_allowed": allowed or "", "refused": refused or "",
                   "victim_rate": v["rate"], "victim_rc": v["rc"],
                   "victim_mhz": mean_mhz(smp.rows, name, r, [a.victim_cpu]),
                   "stressor_mhz": mean_mhz(smp.rows, name, r, p["cpus"]) if p["cpus"] else None}
            rounds.append(row)
            print(f"round {r} {name:16s} rate {v['rate']}  victim MHz {row['victim_mhz']}"
                  f"{'  REFUSED: ' + refused if refused else ''}")
            if v["rate"] is None:
                print("  victim output:", v["raw"][-400:])
            time.sleep(a.cool)
    smp.stop_ev.set()
    smp.join(timeout=2)

    with open(os.path.join(a.out, "clock_rounds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rounds[0].keys()))
        w.writeheader()
        w.writerows(rounds)
    with open(os.path.join(a.out, "clock_samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "round", "t_s", "cpu", "mhz"])
        w.writerows(smp.rows)

    def vals(name, key):
        return [x[key] for x in rounds if x["condition"] == name and x[key] is not None and not x["refused"]]

    base = vals("alone", "victim_rate")
    base_m = st.mean(base) if base else None
    lines = ["| Condition | Stressor CPUs | Victim rate (mean of rounds) | Throughput lost | Victim MHz | Stressor MHz | Rounds |",
             "|---|---|---|---|---|---|---|"]
    for p in plan:
        rs = vals(p["name"], "victim_rate")
        if not rs:
            lines.append(f"| {p['name']} | {cpus_str(p['cpus'])} | refused or failed | | | | 0 |")
            continue
        m = st.mean(rs)
        lost = f"{100 * (1 - m / base_m):.1f}%" if base_m else ""
        spread = f" (min {min(rs):.0f}, max {max(rs):.0f})" if len(rs) > 1 else ""
        vm = vals(p["name"], "victim_mhz")
        sm = vals(p["name"], "stressor_mhz")
        vm_s = f"{st.mean(vm):.0f}" if vm else "-"
        sm_s = f"{st.mean(sm):.0f}" if sm else "-"
        lines.append(f"| {p['name']} | {cpus_str(p['cpus']) or '-'} | {m:.1f}{spread} | {lost} | "
                     f"{vm_s} | {sm_s} | {len(rs)} |")
    md = ["# Clock probe (#174 X0)", "",
          f"Victim: one ALU-bound worker on cpu {a.victim_cpu} for {a.seconds:.0f} s per condition, "
          f"{a.rounds} rounds; stressor started {a.settle:g} s before it. "
          "Throughput lost = 1 - rate / rate(alone). MHz: mean of scaling_cur_freq every 0.2 s.", ""] + lines + [
          "", "Conditions:"] + [f"- `{p['name']}`: {p['what']}" for p in plan]
    with open(os.path.join(a.out, "clock_probe.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if base else 1


if __name__ == "__main__":
    sys.exit(main())
