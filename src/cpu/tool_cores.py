"""Run agent tools on a given set of CPU cores (R1, issue #8). Used by CpuSide.run_tool.

    from src.cpu.tool_cores import run_tool, parse_cores
    code = run_tool("make -j8 && pytest -q", cwd="/work/repo", cores=parse_cores("12-23,36-47"),
                    timeout_s=600)

How the limit works: the command runs as `taskset -c <cores> /bin/sh -c <cmd>`. The CPU set is
inherited by every child (make -j8 starts 8 compilers, all stay on `cores`). The tool runs in its
own process group, so a timeout kills the whole tree (SIGTERM, then SIGKILL after `grace_s`) and
returns 124, like coreutils `timeout`.

cores=None means no limit: the tool inherits the CPU set of the calling process. If the driver
itself was started with `taskset -c 0-11,24-35` (docs/decisions.md), such a tool also stays on
node 0; pass the cores explicitly to move it.

Cores are checked before anything starts (check_cores), and a bad core raises ValueError:
- online, and inside this process's cgroup cpuset (Slurm on NCHC Nano4, or any cpuset);
  otherwise taskset would fail with "Invalid argument" and the failure would look like the
  tool's own exit code 1;
- inside this process's own CPUs (its affinity). Benchmarks run on one NUMA node (docs/decisions.md,
  2026-11-21): bench/pin.sh starts the process with `taskset` + `numactl --membind` on the node, and
  this check keeps a tool from being moved off it. Without it a tool could be put on the other node,
  because Linux lets a child use CPUs its parent may not. To run on other CPUs, start the process
  on them; `within_affinity=False` switches this check off (reference runs only, never paper data).

Only Linux can limit cores. On other systems (laptops) the tool runs without a limit and a warning
is printed once, so the driver can still be developed there.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import warnings
from typing import Callable, Dict, Iterable, List, Optional

TIMEOUT_EXIT = 124


def parse_cores(text: str) -> List[int]:
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]. Same syntax as taskset -c."""
    cores = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        lo_i, hi_i = int(lo), int(hi or lo)
        if lo_i < 0 or hi_i < lo_i:
            raise ValueError(f"bad core range {part!r}")
        cores.update(range(lo_i, hi_i + 1))
    return sorted(cores)


def format_cores(cores: Iterable[int]) -> str:
    """[0, 1, 2, 3, 8] -> '0-3,8'."""
    out, run = [], []
    for c in sorted(set(cores)):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def online_cpus() -> List[int]:
    """CPUs the kernel has online (not only the ones this process may use)."""
    try:
        with open("/sys/devices/system/cpu/online") as f:
            return parse_cores(f.read().strip())
    except OSError:
        return list(range(os.cpu_count() or 1))


def allowed_cpus(pid: int) -> List[int]:
    """CPUs a running process may use (Cpus_allowed_list in /proc). Linux only.
    The check `taskset -p <pid>` of workflow section 3.2 shows the same set."""
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("Cpus_allowed_list:"):
                return parse_cores(line.split(":", 1)[1].strip())
    raise RuntimeError(f"no Cpus_allowed_list for pid {pid}")


def cpuset_cpus() -> Optional[List[int]]:
    """CPUs this process's cgroup cpuset allows (cgroup v2 cpuset.cpus.effective, walking up to
    the nearest cgroup that has the file; cgroup v1 cpuset.effective_cpus). None when there is no
    cpuset to read (not Linux, no cgroup fs): then only online CPUs are checked."""
    try:
        with open("/proc/self/cgroup") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        hid, ctrls, path = (line.split(":", 2) + ["", ""])[:3]
        if hid == "0" and ctrls == "":            # cgroup v2
            base, name = "/sys/fs/cgroup", "cpuset.cpus.effective"
        elif "cpuset" in ctrls.split(","):        # cgroup v1
            base, name = "/sys/fs/cgroup/cpuset", "cpuset.effective_cpus"
        else:
            continue
        d = path.rstrip("/")
        while True:
            try:
                with open(f"{base}{d}/{name}") as f:
                    text = f.read().strip()
                if text:
                    return parse_cores(text)
            except OSError:
                pass
            if not d:
                break
            d = d.rsplit("/", 1)[0]
    return None


def own_cpus() -> Optional[List[int]]:
    """CPUs the calling thread may run on (its affinity), or None where that cannot be read."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    return sorted(os.sched_getaffinity(0))


def usable_cpus() -> List[int]:
    """CPUs check_cores accepts: online, in the cgroup cpuset and in this process's own CPUs."""
    cpus = set(online_cpus())
    for limit in (cpuset_cpus(), own_cpus()):
        if limit is not None:
            cpus &= set(limit)
    return sorted(cpus)


def check_cores(cores: Iterable[int], within_affinity: bool = True) -> List[int]:
    """Sorted unique `cores`, or ValueError if one is offline, outside the cgroup cpuset, or
    (within_affinity) outside this process's own CPUs, i.e. off the NUMA node it was started on."""
    cores = sorted(set(cores))
    if not cores:
        raise ValueError("cores is empty")
    bad = sorted(set(cores) - set(online_cpus()))
    if bad:
        raise ValueError(f"cores {format_cores(bad)} are not online CPUs")
    allowed = cpuset_cpus()
    if allowed is not None:
        bad = sorted(set(cores) - set(allowed))
        if bad:
            raise ValueError(f"cores {format_cores(bad)} are online but not allowed for this "
                             f"process (cgroup cpuset: {format_cores(allowed)})")
    mine = own_cpus() if within_affinity else None
    if mine is not None:
        bad = sorted(set(cores) - set(mine))
        if bad:
            raise ValueError(f"cores {format_cores(bad)} are outside this process's CPUs "
                             f"({format_cores(mine)}). Benchmarks stay on one NUMA node "
                             "(docs/decisions.md, 2026-11-21): start the process on the CPUs you "
                             "want with bench/pin.sh")
    return cores


_warned = False


def _command(cmd: str, cores: Optional[List[int]], within_affinity: bool = True) -> List[str]:
    global _warned
    if cores is None:
        return ["/bin/sh", "-c", cmd]
    if not cores:
        raise ValueError("cores is empty: pass None for no limit")
    cores = check_cores(cores, within_affinity)
    if not sys.platform.startswith("linux"):
        if not _warned:
            warnings.warn("run_tool: core limits need Linux, running the tool without one")
            _warned = True
        return ["/bin/sh", "-c", cmd]
    taskset = shutil.which("taskset")
    if taskset is None:
        raise RuntimeError("taskset not found (util-linux)")
    return [taskset, "-c", format_cores(cores), "/bin/sh", "-c", cmd]


def start_tool(cmd: str, cwd: str, cores: Optional[List[int]], within_affinity: bool = True,
               **popen_kw) -> subprocess.Popen:
    """Start the tool and return at once (for callers that wait themselves)."""
    return subprocess.Popen(_command(cmd, cores, within_affinity), cwd=cwd, start_new_session=True,
                            **popen_kw)


def kill_tree(proc: subprocess.Popen, grace_s: float = 2.0) -> None:
    """SIGTERM to the tool's process group, SIGKILL if it is still there after grace_s."""
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):  # macOS: EPERM once the group is gone
            return
        try:
            proc.wait(timeout=wait_s)
            if sig == signal.SIGTERM:
                # the shell may be gone while children it started still run: kill the group anyway
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):  # macOS: EPERM once the group is gone
                    pass
            return
        except subprocess.TimeoutExpired:
            continue


def session_tids(sids: Iterable[int]) -> Dict[int, List[int]]:
    """Every thread of every process in each session of `sids`, in one scan of /proc (a tool is
    started with start_new_session, so its sid is the tool's pid; make, sh and each gcc it forks
    stay in it). Linux /proc only; sessions with no process left map to []."""
    want = set(sids)
    out: Dict[int, List[int]] = {s: [] for s in want}
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                stat = f.read()
            fields = stat[stat.rindex(")") + 2:].split()   # after "pid (comm) ": state ppid pgrp session
            sid = int(fields[3])
            if sid not in want:
                continue
            out[sid].extend(int(t) for t in os.listdir(f"/proc/{name}/task"))
        except (OSError, ValueError, IndexError):          # the process ended meanwhile
            continue
    return out


def set_trees_affinity(targets: Dict[int, Iterable[int]], passes: int = 2) -> int:
    """Move running tools (each tool's whole session: every process and thread) to their cores,
    `targets` = {sid: cores}. One /proc scan per pass for all of them. A process forked during a
    pass inherits its parent's old set, so the scan runs `passes` times; children forked later
    inherit the new set. Needs no root (same user). Returns the threads moved."""
    targets = {sid: set(c) for sid, c in targets.items()}
    moved = 0
    if not targets:
        return moved
    for _ in range(passes):
        for sid, tids in session_tids(targets).items():
            for tid in tids:
                try:
                    os.sched_setaffinity(tid, targets[sid])
                    moved += 1
                except (OSError, ValueError):              # gone, or not ours
                    pass
    return moved


def set_tree_affinity(sid: int, cores: Iterable[int], passes: int = 2) -> int:
    """One tool: set_trees_affinity({sid: cores})."""
    return set_trees_affinity({sid: cores}, passes)


def run_tool(cmd: str, cwd: str, cores: Optional[List[int]], timeout_s: float,
             grace_s: float = 2.0, within_affinity: bool = True,
             on_start: Optional[Callable[[subprocess.Popen], None]] = None,
             on_end: Optional[Callable[[subprocess.Popen], None]] = None, **popen_kw) -> int:
    """Run `cmd` (a shell string) in `cwd` on `cores` (None = no limit), wait for it and return
    its exit code; TIMEOUT_EXIT (124) after timeout_s seconds, with the whole process tree killed.
    Wrong cores raise ValueError before anything starts (interfaces.py, Errors).
    on_start / on_end see the process (CpuSide keeps running tools to move them, lend_tools)."""
    proc = start_tool(cmd, cwd, cores, within_affinity, **popen_kw)
    if on_start is not None:
        on_start(proc)
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        kill_tree(proc, grace_s)
        return TIMEOUT_EXIT
    except BaseException:  # e.g. KeyboardInterrupt in the driver: never leave the tool running
        kill_tree(proc, grace_s)
        raise
    finally:
        if on_end is not None:
            on_end(proc)
