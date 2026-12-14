"""Live CPU load for CpuSide.get_cpu_status() (R1, issue #8).

    from src.cpu.cpu_status import CpuLoadReader
    reader = CpuLoadReader(cores=parse_cores("0-11,24-35"))   # the node the experts use
    busy = reader.busy_cores()        # cores' worth of CPU used by others since the last call
    bw = reader.mem_bw_gbs()          # None on devbox (see below)

busy_cores: CPU time used on `cores` by everything except this process (tools, other users,
the OS), divided by the elapsed time, rounded. 3 means "others kept about 3 cores busy". Our own
expert threads are left out, so the scheduler can compare it with the free cores directly.
It comes from per-CPU counters in /proc/stat minus this process's own time in /proc/self/stat
(both in clock ticks, 10 ms each). The window is the time since the previous call (the first call:
since the reader was made). A call less than `min_window_s` after the previous one returns the
previous value, because shorter windows are below the 10 ms tick resolution; only a first call
that comes that early waits for the rest of the window. Otherwise a call costs 0.2 ms in a tight
loop on devbox and 0.9 ms (max 1.3 ms) when called every 100 ms on the busy machine (two small
/proc reads), about the 1 ms budget of docs/workflow.md: call it per scheduling decision, not
per MoE layer (HSS reads CpuSide.current_threads() for that).
Only own threads running on `cores` should be subtracted; the experts are pinned to their set,
so this holds when `cores` is that set (it is an overestimate of "others" otherwise, never an
underestimate).

mem_bw_gbs: memory traffic of the whole machine in GB/s, from resctrl MBM counters
(/sys/fs/resctrl/mon_data/*/mbm_total_bytes) when they can be read. On devbox resctrl is not
mounted and perf_event_paranoid=2 blocks the uncore memory-controller counters, so this is None
there (CpuStatus allows None; roles/R1-cpu/notes/week2_cpu_status.md).

Linux only. On other systems busy_cores() returns 0 and mem_bw_gbs() None.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Dict, Iterable, Optional, Tuple

_RESCTRL = "/sys/fs/resctrl/mon_data/*/mbm_total_bytes"


def read_cpu_ticks(path: str = "/proc/stat") -> Dict[int, Tuple[int, int]]:
    """{cpu: (busy ticks, total ticks)} for every CPU line in /proc/stat.
    Busy = user + nice + system + irq + softirq + steal; idle and iowait count as free.
    guest/guest_nice are already inside user/nice, so they are not added again."""
    out = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("cpu"):
                break  # the cpu lines come first; the rest (intr, ...) is long and not needed
            if line.startswith("cpu "):
                continue
            name, *vals = line.split()
            v = [int(x) for x in vals[:8]] + [0] * (8 - min(len(vals), 8))
            user, nice, system, idle, iowait, irq, softirq, steal = v
            busy = user + nice + system + irq + softirq + steal
            out[int(name[3:])] = (busy, busy + idle + iowait)
    return out


def read_own_ticks(pid: int = 0) -> int:
    """utime + stime of the whole process (all threads) in clock ticks."""
    with open(f"/proc/{pid or 'self'}/stat") as f:
        # the command name may contain spaces and ')', so split after the last ')'
        fields = f.read().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])  # fields 14 and 15 of proc(5)


def read_mbm_bytes(pattern: str = _RESCTRL) -> Optional[int]:
    """Total memory traffic counted by resctrl MBM so far, or None if it cannot be read."""
    files = glob.glob(pattern)
    if not files:
        return None
    total = 0
    try:
        for p in files:
            with open(p) as f:
                total += int(f.read().strip())
    except (OSError, ValueError):  # "Unavailable" or no permission
        return None
    return total


class CpuLoadReader:
    def __init__(self, cores: Optional[Iterable[int]] = None, min_window_s: float = 0.05,
                 pid: int = 0):
        self.linux = sys.platform.startswith("linux")
        self.cores = sorted(set(cores)) if cores is not None else None
        self.min_window_s, self.pid = min_window_s, pid
        self._last = self._sample() if self.linux else None
        self._busy: Optional[int] = None
        self._mbm: Optional[Tuple[float, int]] = None
        self._bw: Optional[float] = None

    def _sample(self):
        return time.monotonic(), read_cpu_ticks(), read_own_ticks(self.pid)

    def busy_cores(self) -> int:
        if not self.linux:
            return 0
        t0, cpu0, own0 = self._last
        left = self.min_window_s - (time.monotonic() - t0)
        if left > 0:
            if self._busy is not None:
                return self._busy
            time.sleep(left)
        t1, cpu1, own1 = self._sample()
        cpus = self.cores if self.cores is not None else sorted(cpu1)
        busy = total = 0
        for c in cpus:
            if c in cpu0 and c in cpu1:
                busy += cpu1[c][0] - cpu0[c][0]
                total += cpu1[c][1] - cpu0[c][1]
        n = sum(1 for c in cpus if c in cpu1)
        if total > 0:
            # total ticks over n CPUs = n * elapsed; others = (busy - own) / elapsed
            others = max(0, busy - (own1 - own0)) * n / total
            self._busy = min(n, int(round(others)))
        self._last = (t1, cpu1, own1)
        return self._busy or 0

    def mem_bw_gbs(self) -> Optional[float]:
        if not self.linux:
            return None
        now, b = time.monotonic(), read_mbm_bytes()
        if b is None:
            return None
        if self._mbm is not None and now - self._mbm[0] >= self.min_window_s:
            self._bw = max(0, b - self._mbm[1]) / (now - self._mbm[0]) / 1e9
        if self._mbm is None or now - self._mbm[0] >= self.min_window_s:
            self._mbm = (now, b)
        return self._bw


if __name__ == "__main__":  # quick look: python -m src.cpu.cpu_status [cores] [seconds]
    from src.cpu.tool_cores import online_cpus, parse_cores
    sel = (parse_cores(sys.argv[1]) if len(sys.argv) > 1 else []) or None  # "" = all
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 5
    r = CpuLoadReader(sel)
    end = time.monotonic() + secs
    while time.monotonic() < end:
        t = time.perf_counter()
        b, bw = r.busy_cores(), r.mem_bw_gbs()
        cost_ms = (time.perf_counter() - t) * 1e3
        print(f"busy_cores={b} of {len(sel or online_cpus())} mem_bw_gbs={bw} call {cost_ms:.3f} ms")
        time.sleep(1)
