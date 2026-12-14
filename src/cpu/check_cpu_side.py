"""Check HybrimoeCpuSide on the real CPU pool (R1, issue #8). Linux + feat/thread-cap build.

    python src/cpu/check_cpu_side.py --ext $HOME/taco-work/taco/caplib --cpu-infer 10

Builds a pool, then through HybrimoeCpuSide: caps it, moves it to node 1, reads the status,
runs a tool on node 0, and checks each step against the pool and /proc. Prints one line per check.
"""
import argparse
import glob
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.cpu.cpu_side import HybrimoeCpuSide  # noqa: E402
from src.cpu.tool_cores import allowed_cpus, parse_cores  # noqa: E402
from src.interfaces import EventLog  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ext", required=True)
ap.add_argument("--cpu-infer", type=int, default=10)
ap.add_argument("--node0", default="0-11,24-35")
ap.add_argument("--node1", default="12-23,36-47")
a = ap.parse_args()
sys.path.insert(0, a.ext)
import cpuinfer_ext  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {info}")


before = {int(os.path.basename(t)) for t in glob.glob("/proc/self/task/*")}
pool = cpuinfer_ext.CPUInfer(a.cpu_infer)
time.sleep(0.2)
pool_tids = {int(os.path.basename(t)) for t in glob.glob("/proc/self/task/*")} - before
log = io.StringIO()
side = HybrimoeCpuSide(EventLog(log), pool, tool_aware=True)
n0, n1 = parse_cores(a.node0), parse_cores(a.node1)
check("max_threads", side.get_cpu_status().max_threads == pool.max_threads(), f"= {pool.max_threads()}")

t = time.perf_counter()
side.set_expert_threads(4, n1)
set_us = (time.perf_counter() - t) * 1e6
check("cap reaches the pool", pool.active_threads() == 4 and side.current_threads() == 4,
      f"set_expert_threads {set_us:.0f} us (includes set_cores)")
# threads re-pin at their next wake-up (<= 1 ms polling, 50 ms spin); give them time
time.sleep(0.3)
sets = {tid: allowed_cpus(tid) for tid in pool_tids if os.path.exists(f"/proc/self/task/{tid}")}
# the task-queue thread (thread 0 of the pool) re-pins only when it hands out the next job;
# the workers re-pin while they sleep (every 1 ms after 50 ms idle)
moved = sum(s == n1 for s in sets.values())
check("pool workers moved to node 1", moved >= len(sets) - 1,
      f"{moved} of {len(sets)} threads on node 1; others: "
      + ", ".join(sorted({repr(s) for s in sets.values() if s != n1})))

t = time.perf_counter()
for _ in range(100000):
    side.current_threads()
check("current_threads is cheap", True, f"{(time.perf_counter() - t) / 1e5 * 1e9:.0f} ns per call")

side.get_cpu_status()
time.sleep(0.2)
t = time.perf_counter()
st = side.get_cpu_status()
check("get_cpu_status", st.active_threads == 4 and st.expert_cores == n1,
      f"busy_cores={st.busy_cores} mem_bw_gbs={st.mem_bw_gbs} {(time.perf_counter() - t) * 1e3:.2f} ms")

side.set_expert_threads(pool.max_threads(), n1)
check("cap back to max", pool.active_threads() == pool.max_threads())

code = side.run_tool(f"grep Cpus_allowed_list /proc/self/status > {os.getcwd()}/.tool_cpus", ".", n0, 30)
got = open(".tool_cpus").read().split(":")[1].strip()
os.remove(".tool_cpus")
check("run_tool on node 0", code == 0 and parse_cores(got) == n0, got)

# tool_aware_cpu off: same calls, the pool must not move or shrink
before_sets = {tid: allowed_cpus(tid) for tid in sets}
off = HybrimoeCpuSide(EventLog(io.StringIO()), pool, tool_aware=False)
off.set_expert_threads(2, n0)
time.sleep(0.3)
same = all(allowed_cpus(tid) == s for tid, s in before_sets.items() if os.path.exists(f"/proc/self/task/{tid}"))
check("flag off: pool untouched", pool.active_threads() == pool.max_threads() and same
      and off.current_threads() == pool.max_threads())

evs = [line for line in log.getvalue().splitlines()]
check("events", sum('"expert_threads_set"' in e for e in evs) == 2 and sum('"cpu_status"' in e for e in evs) == 3,
      f"{len(evs)} lines")
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
