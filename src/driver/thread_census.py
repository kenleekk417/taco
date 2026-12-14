"""Which other threads of the engine run while a turn decodes? (R3, --thread_census; Linux only)

taco_full (#186) showed the decoding thread runnable but off a CPU for 322-391 s per run when it was
pinned (--pin_decode) with every routed expert on the CPU (jobs 14 and 04), against 0.1-8 s with HSS.
DecodePin moves every thread that exists at the first turn off the pinned CPU, but a thread created
later by the decoding thread (while it is pinned) inherits the pinned CPU. And a Python thread that
runs during a turn can hold the GIL the decoding thread needs.

A snapshot reads, for every thread of the process, its time on a CPU (/proc/self/task/<tid>/schedstat),
its affinity and its name. delta() of two snapshots around one turn gives:
  census_others_run_s   CPU time of every other thread (expert threads included)
  census_py_run_s       CPU time of the other Python threads: an upper bound on how long they could
                        have held the GIL during the turn (a thread holds it only while it runs, or is
                        about to give it up)
  census_pin_n          other threads allowed on the pinned CPU at the end of the turn (0 = DecodePin
                        holds; > 0 = a thread inherited it)
  census_pin_run_s      their CPU time during the turn
and `pin_names`, the names of those threads with their time, for the log.
"""
from __future__ import annotations

import glob
import os
import threading
from typing import Callable, Dict, Iterable, Optional, Set, Tuple

Snap = Dict[int, Tuple[float, frozenset, str]]      # tid -> (run seconds, affinity, name)


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def snapshot(tids: Optional[Callable[[], Iterable[int]]] = None, read: Callable[[str], str] = _read,
             affinity: Optional[Callable[[int], Set[int]]] = None) -> Snap:
    tids = tids or (lambda: [int(os.path.basename(d)) for d in glob.glob("/proc/self/task/*")])
    affinity = affinity or os.sched_getaffinity        # Linux only; tests pass a stand-in
    out: Snap = {}
    for tid in tids():
        try:
            run_ns = int(read(f"/proc/self/task/{tid}/schedstat").split()[0])
            name = read(f"/proc/self/task/{tid}/comm").strip()
            aff = frozenset(affinity(tid))
        except (OSError, ValueError, IndexError):
            continue                                    # a thread that ended meanwhile
        out[tid] = (run_ns / 1e9, aff, name)
    return out


def python_tids() -> Set[int]:
    return {t.native_id for t in threading.enumerate() if t.native_id is not None}


def delta(a: Snap, b: Snap, self_tid: int, pinned: Optional[int], py: Iterable[int]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(turn_stats units, {thread name: seconds on a CPU} for threads allowed on the pinned CPU)."""
    py = set(py)
    others = py_run = pin_run = 0.0
    pin_n = 0
    names: Dict[str, float] = {}
    for tid, (run, aff, name) in b.items():
        if tid == self_tid:
            continue
        d = max(0.0, run - a.get(tid, (0.0,))[0])      # a thread born during the turn: all of its time
        others += d
        if tid in py:
            py_run += d
        if pinned is not None and pinned in aff:
            pin_n += 1
            pin_run += d
            names[name] = names.get(name, 0.0) + d
    stats = {"census_others_run_s": others, "census_py_run_s": py_run}
    if pinned is not None:
        stats.update(census_pin_n=float(pin_n), census_pin_run_s=pin_run)
    return stats, names


# ---- the pinned CPU itself: everything that ran there, interrupts included -------------------------

def cpu_jiffies(proc_stat: str, cpus: Iterable[int]) -> Dict[int, Tuple[int, int]]:
    """Per CPU in `cpus`: (busy, irq) jiffies from /proc/stat. busy = user nice system irq softirq steal,
    irq = irq + softirq (hardware and software interrupts, ksoftirqd's work)."""
    want = set(cpus)
    out: Dict[int, Tuple[int, int]] = {}
    for line in proc_stat.splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            f = line.split()
            c = int(f[0][3:])
            if c not in want:
                continue
            v = [int(x) for x in f[1:]] + [0] * 8
            user, nice, system, idle, iowait, irq, softirq, steal = v[:8]
            out[c] = (user + nice + system + irq + softirq + steal, irq + softirq)
    return out


class PinnedCpu:
    """--thread_census with --pin_decode: what ran on the pinned CPU and its sibling during a turn,
    besides the decoding thread, and the pinned CPU's clock.

    start() at the turn's start, sample() after every decode step (one sysfs read: the clock),
    stop(self_run_s) at the end -> turn_stats units:
      census_cpu_busy_s     the pinned CPU's busy time (user, system, interrupts)
      census_cpu_irq_s      of it, hardware and software interrupts
      census_cpu_foreign_s  busy time not spent running the decoding thread: other threads or
                            processes, kernel threads and interrupts on that CPU (0 = nothing else ran)
      census_sib_busy_s     the sibling's busy time (0 with --reserve_sibling and nothing foreign)
      census_mhz_mean       mean of scaling_cur_freq over the steps (MHz; NaN if unreadable)
    """

    def __init__(self, cpu: int, sibling: Optional[int], read: Callable[[str], str] = _read,
                 hz: Optional[int] = None):
        self.cpu, self.sib, self._read = cpu, sibling, read
        self.hz = hz or (os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100)
        self._a: Dict[int, Tuple[int, int]] = {}
        self._mhz: list = []

    def _cpus(self):
        return [c for c in (self.cpu, self.sib) if c is not None]

    def start(self) -> None:
        self._mhz = []
        try:
            self._a = cpu_jiffies(self._read("/proc/stat"), self._cpus())
        except OSError:
            self._a = {}

    def sample(self) -> None:
        try:
            self._mhz.append(int(self._read(f"/sys/devices/system/cpu/cpu{self.cpu}/cpufreq/scaling_cur_freq")) / 1000.0)
        except (OSError, ValueError):
            pass

    def stop(self, self_run_s: float) -> Dict[str, float]:
        try:
            b = cpu_jiffies(self._read("/proc/stat"), self._cpus())
        except OSError:
            return {}
        if self.cpu not in b or self.cpu not in self._a:
            return {}
        busy = (b[self.cpu][0] - self._a[self.cpu][0]) / self.hz
        irq = (b[self.cpu][1] - self._a[self.cpu][1]) / self.hz
        out = {"census_cpu_busy_s": busy, "census_cpu_irq_s": irq,
               "census_cpu_foreign_s": max(0.0, busy - self_run_s),
               "census_mhz_mean": (sum(self._mhz) / len(self._mhz)) if self._mhz else float("nan")}
        if self.sib is not None and self.sib in b and self.sib in self._a:
            out["census_sib_busy_s"] = (b[self.sib][0] - self._a[self.sib][0]) / self.hz
        return out


class GcTimer:
    """Time the decoding thread spends in Python's garbage collector during a turn (gc.callbacks):
    census_gc_s and census_gc_n. A collection runs on whichever thread allocates, holding the GIL."""

    def __init__(self, clock: Callable[[], float] = None):
        import time
        self._clock = clock or time.perf_counter
        self._t0: Optional[float] = None
        self.total = 0.0
        self.n = 0
        self.on = False

    def __call__(self, phase: str, info: dict) -> None:
        if not self.on:
            return
        if phase == "start":
            self._t0 = self._clock()
        elif phase == "stop" and self._t0 is not None:
            self.total += self._clock() - self._t0
            self.n += 1
            self._t0 = None

    def take(self) -> Dict[str, float]:
        out = {"census_gc_s": self.total, "census_gc_n": float(self.n)}
        self.total, self.n = 0.0, 0
        return out
