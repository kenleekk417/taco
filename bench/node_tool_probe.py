#!/usr/bin/env python
"""Why did tools run 3.3x longer on NUMA node 1? (R3, 2026-12-04_r9_r3_fixes2 static_node1_4: tool 55 -> 181 s)

    python bench/node_tool_probe.py --out $JOB_DIR/node_tool_probe.csv [--reps 3] [--smoke]

No model: build_c_heavy's two long tools (`make -j10`, then `make -j10 test SHARDS=10 MB=100 REPS=410`,
a memory-bandwidth triad per shard) run alone on a fresh copy of bench/toy_repos/c_build, under four
placements, interleaved rep by rep:
- node0           numactl --cpunodebind=0 --membind=0   (where static runs them, without the model)
- node1_membind   numactl --cpunodebind=1 --membind=1   (what make_traces.py node 1 did)
- node1_preferred numactl --cpunodebind=1 --preferred=1 (node 1 first, node 0 when node 1 is full)
- node1_cpuonly   numactl --cpunodebind=1               (memory by the default first-touch policy)
Per run it records the seconds of each tool and, as deltas over the run: /proc/vmstat direct reclaim
(pgscan_direct, pgsteal_direct), numa_miss / numa_foreign / numa_other, the tools' page faults and CPU
time (getrusage of children), the busy time of each node's CPUs (from /proc/stat: what else ran there),
and node 1's MemFree and FilePages before the run.
Read: only node1_membind slow with many direct reclaims = the strict policy on a node full of page
cache; every node 1 placement slow with numa_miss = the tool reads node 0's files across the socket;
node 1 busy time far above the tools' CPU time = someone else used node 1.
"""
from __future__ import annotations

import argparse
import csv
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOLS = ["make -j10", "make -j10 test SHARDS=10 MB=100 REPS=410"]
SMOKE_TOOLS = ["make -j10 FILES=20", "make -j10 test FILES=20 SHARDS=2 MB=16 REPS=20"]
PLACEMENTS = {
    "node0": ["numactl", "--cpunodebind=0", "--membind=0"],
    "node1_membind": ["numactl", "--cpunodebind=1", "--membind=1"],
    "node1_preferred": ["numactl", "--cpunodebind=1", "--preferred=1"],
    "node1_cpuonly": ["numactl", "--cpunodebind=1"],
}
VMSTAT = ("pgscan_direct", "pgsteal_direct", "numa_miss", "numa_foreign", "numa_other", "pgmajfault")


def vmstat() -> dict:
    out = {}
    with open("/proc/vmstat") as f:
        for line in f:
            k, v = line.split()
            out[k] = int(v)
    return {k: out.get(k, 0) for k in VMSTAT}


def node_cpus(node: int) -> list:
    text = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()
    cpus = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        cpus.extend(range(int(a), int(b or a) + 1))
    return cpus


def busy_jiffies(cpus: list) -> int:
    """user+nice+system+irq+softirq+steal of these CPUs since boot."""
    want = {f"cpu{c}" for c in cpus}
    total = 0
    with open("/proc/stat") as f:
        for line in f:
            p = line.split()
            if p[0] in want:
                v = list(map(int, p[1:]))
                total += v[0] + v[1] + v[2] + v[5] + v[6] + (v[7] if len(v) > 7 else 0)
    return total


def node_mem(node: int) -> dict:
    out = {}
    for line in Path(f"/sys/devices/system/node/node{node}/meminfo").read_text().splitlines():
        p = line.split()
        out[p[2].rstrip(":")] = int(p[3])                     # "Node 1 MemFree: 123 kB"
    return {"memfree_mb": out.get("MemFree", 0) // 1024, "filepages_mb": out.get("FilePages", 0) // 1024}


def one_run(place: str, tools: list, work: Path) -> dict:
    src = REPO / "bench/toy_repos/c_build"
    repo = work / f"c_build_{place}"
    if repo.exists():
        shutil.rmtree(repo)
    shutil.copytree(src, repo)
    hz = os.sysconf("SC_CLK_TCK")
    n0, n1 = node_cpus(0), node_cpus(1)
    row = {"placement": place, **{f"node1_{k}_before": v for k, v in node_mem(1).items()}}
    v0, b0, b1 = vmstat(), busy_jiffies(n0), busy_jiffies(n1)
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_all = time.perf_counter()
    for i, cmd in enumerate(tools):
        t = time.perf_counter()
        p = subprocess.run(PLACEMENTS[place] + ["sh", "-c", cmd], cwd=repo,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        row[f"tool{i + 1}_s"] = round(time.perf_counter() - t, 3)
        # `make test` fails on purpose: the toy repo's count_above has the bug the agent's trace
        # fixes, so a shard exits 1 after its triad. Only a missing build is an error here.
        row[f"tool{i + 1}_exit"] = p.returncode
        if i == 0 and p.returncode != 0:
            raise SystemExit(f"{place}: `{cmd}` exited {p.returncode}: {p.stderr[-500:]}")
    row["total_s"] = round(time.perf_counter() - t_all, 3)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    v1 = vmstat()
    row.update({f"d_{k}": v1[k] - v0[k] for k in VMSTAT})
    row["tool_cpu_s"] = round((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), 2)
    row["tool_minflt"] = r1.ru_minflt - r0.ru_minflt
    row["tool_majflt"] = r1.ru_majflt - r0.ru_majflt
    row["node0_busy_s"] = round((busy_jiffies(n0) - b0) / hz, 2)
    row["node1_busy_s"] = round((busy_jiffies(n1) - b1) / hz, 2)
    shutil.rmtree(repo, ignore_errors=True)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="small build and test, 1 rep")
    a = ap.parse_args(argv)
    if shutil.which("numactl") is None:
        raise SystemExit("numactl not found")
    tools = SMOKE_TOOLS if a.smoke else TOOLS
    reps = 1 if a.smoke else a.reps
    rows = []
    with tempfile.TemporaryDirectory(prefix="node_probe_", dir=os.environ.get("JOB_DIR")) as tmp:
        for r in range(1, reps + 1):
            for place in PLACEMENTS:                           # interleaved: drift hits all alike
                row = {"rep": r, **one_run(place, tools, Path(tmp))}
                rows.append(row)
                print(", ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("placement        total_s(mean)  pgscan_direct  numa_miss  node1_busy_s  tool_cpu_s")
    for place in PLACEMENTS:
        rs = [x for x in rows if x["placement"] == place]
        m = lambda k: sum(x[k] for x in rs) / len(rs)
        print(f"{place:<16} {m('total_s'):>13.1f} {m('d_pgscan_direct'):>14.0f} {m('d_numa_miss'):>10.0f} "
              f"{m('node1_busy_s'):>13.1f} {m('tool_cpu_s'):>11.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
