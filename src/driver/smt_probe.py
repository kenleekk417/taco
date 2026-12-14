"""Is the decoding thread slowed by what runs on its hyperthread sibling? (R3, SMT check; Linux only)

#155 showed that during another session's tool the decoding thread runs slower (sched_run_s
25.9 -> 59.9 s per turn) rather than waiting for a CPU (3.3 s). One candidate: a tool thread on the
other hyperthread of the same physical core shares its execution units and L1/L2. Two ways to test:

(a) SmtProbe (--smt_probe), correlational. After every decode step: the CPU the thread last ran on
    (/proc/thread-self/stat field 39), its sibling (sysfs thread_siblings_list), how busy the
    sibling was over the step (/proc/stat), and, when busy, whether one of this process's own
    threads (expert threads) last ran there (/proc/self/task/*/stat) or something else (a tool).
    Steps are classed `idle` (sibling under BUSY), `ours`, `foreign`; turn_stats get the share of
    steps and the mean step time per class, and the number of CPU changes. If SMT matters, `foreign`
    steps are slower than `idle` steps in the same turns.
(b) DecodePin (--pin_decode CPU [--reserve_sibling]), controlled. Every thread of the process (and
    so every tool it starts later) is kept off CPU (and its sibling with --reserve_sibling); a turn's
    decoding thread runs on CPU only while it holds the model, then gets its old CPUs back. Compare
    the same run with and without --reserve_sibling: only the sibling's load differs. Under
    --policy static as is; under TACO (which picks expert and tool cores itself) only with a CORES
    that leaves CPU out and --pin_outside, which check_pin_policy enforces before the model loads.
"""
from __future__ import annotations

import glob
import os
import threading
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

BUSY = 0.3      # sibling busy share over a step above which it counts as busy

ReadFn = Callable[[str], str]


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def last_cpu(stat_text: str) -> int:
    """Field 39 (processor) of /proc/<pid>/task/<tid>/stat. comm (field 2) may hold spaces and
    parentheses, so count from the last ')': field 3 is the first after it."""
    rest = stat_text[stat_text.rindex(")") + 2:].split()
    return int(rest[39 - 3])


def parse_cpu_list(text: str) -> List[int]:
    """'0,20' or '0-1' or '3' -> [..]."""
    out: List[int] = []
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def cpu_times(proc_stat: str) -> Dict[int, Tuple[int, int]]:
    """Per CPU (busy, total) jiffies from /proc/stat. busy = user nice system irq softirq steal."""
    out = {}
    for line in proc_stat.splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            f = line.split()
            v = [int(x) for x in f[1:]] + [0] * 8
            user, nice, system, idle, iowait, irq, softirq, steal = v[:8]
            busy = user + nice + system + irq + softirq + steal
            out[int(f[0][3:])] = (busy, busy + idle + iowait)
    return out


class Topology:
    def __init__(self, read: ReadFn = _read):
        self._read = read
        self._sib: Dict[int, Optional[int]] = {}

    def sibling(self, cpu: int) -> Optional[int]:
        """The other hyperthread of cpu's core, or None (no SMT / unreadable)."""
        if cpu not in self._sib:
            try:
                sibs = parse_cpu_list(self._read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
            except (OSError, ValueError):
                sibs = []
            others = [c for c in sibs if c != cpu]
            self._sib[cpu] = others[0] if others else None
        return self._sib[cpu]


class SmtProbe:
    """start() before the first decode step, step(ms) after each one, summary() at the end."""

    def __init__(self, read: ReadFn = _read, task_stats: Optional[Callable[[], Iterable[str]]] = None,
                 self_tid: Optional[Callable[[], int]] = None):
        self._read = read
        self._tasks = task_stats or self._own_tasks
        self._tid = self_tid or (lambda: getattr(os, "gettid", lambda: -1)())
        self.topo = Topology(read)
        self.steps: List[Tuple[str, float, float]] = []      # (class, step_ms, sibling busy share)
        self.migrations = 0
        self._prev_cpu: Optional[int] = None
        self._prev_times: Optional[Dict[int, Tuple[int, int]]] = None
        self.ok = True

    def _own_tasks(self) -> Iterable[str]:
        me = str(self._tid())
        for d in glob.glob("/proc/self/task/*"):
            if os.path.basename(d) == me:
                continue
            try:
                yield _read(d + "/stat")
            except OSError:
                continue

    def _snap(self) -> Optional[Tuple[int, Dict[int, Tuple[int, int]]]]:
        try:
            return last_cpu(self._read("/proc/thread-self/stat")), cpu_times(self._read("/proc/stat"))
        except (OSError, ValueError, IndexError):
            self.ok = False
            return None

    def start(self) -> None:
        self.steps, self.migrations, self._prev_cpu, self._prev_times = [], 0, None, None
        s = self._snap()
        if s is not None:
            self._prev_cpu, self._prev_times = s

    def step(self, step_ms: float) -> None:
        if not self.ok or self._prev_times is None:
            return
        s = self._snap()
        if s is None:
            return
        cpu, times = s
        if self._prev_cpu is not None and cpu != self._prev_cpu:
            self.migrations += 1
        sib = self.topo.sibling(cpu)
        share = float("nan")
        cls = "nosmt"
        if sib is not None and sib in times and sib in self._prev_times:
            db = times[sib][0] - self._prev_times[sib][0]
            dt = times[sib][1] - self._prev_times[sib][1]
            share = db / dt if dt > 0 else 0.0
            if share < BUSY:
                cls = "idle"
            else:
                ours = False
                for text in self._tasks():
                    try:
                        if last_cpu(text) == sib:
                            ours = True
                            break
                    except (ValueError, IndexError):
                        continue
                cls = "ours" if ours else "foreign"
        self.steps.append((cls, step_ms, share))
        self._prev_cpu, self._prev_times = cpu, times

    def summary(self) -> Dict[str, float]:
        """turn_stats units: smt_frac_<class>, smt_ms_<class> (mean step ms, NaN when none),
        smt_sib_busy (mean sibling busy share), smt_migrations."""
        n = len(self.steps)
        if not n:
            return {}
        out: Dict[str, float] = {"smt_steps": float(n), "smt_migrations": float(self.migrations)}
        shares = [s for _, _, s in self.steps if s == s]
        out["smt_sib_busy"] = sum(shares) / len(shares) if shares else float("nan")
        for c in ("idle", "ours", "foreign"):
            ms = [m for k, m, _ in self.steps if k == c]
            out[f"smt_frac_{c}"] = len(ms) / n
            out[f"smt_ms_{c}"] = sum(ms) / len(ms) if ms else float("nan")
        return out


def check_pin_policy(policy: str, cpu: Optional[int], reserve_sibling: bool, pin_outside: bool,
                     own: Optional[Iterable[int]] = None, topo: Optional[Topology] = None) -> None:
    """Refuse --pin_decode where the policy could put other threads back on the pinned core.

    DecodePin moves every thread off CPU (and its sibling) once, at the first turn. Under any policy
    but static, TACO later picks expert cores (Backend::set_cores) and tool cores (taskset) itself,
    from this process's CPUs at start (src/cpu/cpu_side.py, src/cpu/tool_cores.py), and so could
    hand CPU or its sibling back to an expert thread or a tool. So there both must lie outside this
    process's CPUs: run with a CORES that leaves them out and --pin_outside. Called before the model
    loads; raises ValueError naming what to change."""
    if cpu is None or policy == "static":
        return
    topo = topo or Topology()
    sib = topo.sibling(cpu)
    reserved = {cpu} | ({sib} if (reserve_sibling and sib is not None) else set())
    if own is None:
        own = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else ()
    clash = sorted(reserved & set(own))
    if clash or not pin_outside:
        need = ",".join(str(c) for c in sorted(reserved))
        raise ValueError(
            f"--pin_decode {cpu} with --policy {policy}: TACO picks expert and tool cores from this "
            f"process's CPUs, so CPU {need} must be outside them"
            + (f" (CPU {','.join(map(str, clash))} is in them)" if clash else "")
            + f"; run with a CORES that leaves out {need} and add --pin_outside")


class DecodePin:
    """--pin_decode CPU [--reserve_sibling]. install() once after the model loads (every thread
    then exists: expert threads, CUDA's); enter()/leave() around one turn's generation, in the
    decoding thread."""

    def __init__(self, cpu: int, reserve_sibling: bool, topo: Optional[Topology] = None,
                 setaffinity=None, getaffinity=None, tids: Optional[Callable[[], Iterable[int]]] = None,
                 keep_free: Iterable[int] = (), allow_outside: bool = False):
        self.cpu, self.reserve_sibling = cpu, reserve_sibling
        # allow_outside: CPU may lie outside the process's CPUs (the job's CORES leave CPU and its
        # sibling out, so the experts, the tools and TACO's core groups never see them); the decoding
        # thread is still moved there, which affinity allows (it is not a cpuset)
        self.allow_outside = allow_outside
        self.keep_free = set(keep_free)     # also kept free of our threads (bench/tool_slowdown.py's stressors)
        self.topo = topo or Topology()
        self._set = setaffinity or os.sched_setaffinity
        self._get = getaffinity or os.sched_getaffinity
        self._tids = tids or (lambda: [int(os.path.basename(d)) for d in glob.glob("/proc/self/task/*")])
        self.reserved: Set[int] = set()
        self.others: Set[int] = set()
        self._known: Set[int] = set()
        self._saved: Optional[Set[int]] = None

    def install(self) -> Set[int]:
        allowed = set(self._get(0))
        if self.cpu not in allowed and not self.allow_outside:
            raise ValueError(f"--pin_decode {self.cpu}: not in this process's CPUs {sorted(allowed)}")
        sib = self.topo.sibling(self.cpu)
        self.reserved = {self.cpu} | ({sib} if (self.reserve_sibling and sib is not None) else set())
        self.others = allowed - self.reserved - self.keep_free
        if not self.others:
            raise ValueError("--pin_decode leaves no CPU for the other threads")
        self.sweep()
        return self.reserved

    def sweep(self, skip: Iterable[int] = ()) -> int:
        """Move every thread of the process (but `skip`) to the other CPUs; returns how many moved.
        install() does it once; --repin_each_turn again at every enter(), for threads born since
        (a thread the decoding thread starts while pinned inherits the pinned CPU, #186)."""
        skip = set(skip)
        n = 0
        seen = set()
        for tid in self._tids():
            seen.add(tid)
            if tid in skip:
                continue
            try:
                self._set(tid, self.others)
                n += 1
            except OSError:
                pass                                  # a thread that ended meanwhile
        self._known = seen
        return n

    def sweep_new(self, skip: Iterable[int] = ()) -> int:
        """Move only threads born since the last sweep (one directory listing when none is new):
        --repin_each_turn calls it after the prefill and after every decode step, so a thread the
        decoding thread starts while pinned leaves the pinned CPU within one step."""
        skip = set(skip)
        n = 0
        for tid in self._tids():
            if tid in self._known:
                continue
            self._known.add(tid)
            if tid in skip:
                continue
            try:
                self._set(tid, self.others)
                n += 1
            except OSError:
                pass
        return n

    def enter(self, sweep: bool = False) -> None:
        self._saved = set(self._get(0))
        if sweep:
            self.sweep(skip={threading.get_native_id()})
        self._set(0, {self.cpu})

    def leave(self) -> None:
        self._set(0, self._saved if self._saved else self.others)
        self._saved = None

