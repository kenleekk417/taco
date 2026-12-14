"""Moving a running tool's whole process tree (src/cpu/tool_cores.set_tree_affinity), Linux only."""
import os
import sys
import time

import pytest

from src.cpu import tool_cores

linux = pytest.mark.skipif(not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) < 2,
                           reason="needs Linux and two CPUs")


@linux
def test_set_tree_affinity_moves_children_and_later_forks():
    mine = sorted(os.sched_getaffinity(0))
    a, b = [mine[0]], [mine[1]]
    proc = tool_cores.start_tool("sleep 5 & sleep 5 & wait", "/tmp", a)
    try:
        time.sleep(0.3)
        tids = tool_cores.session_tids([proc.pid])[proc.pid]
        assert len(tids) >= 3                                  # sh and two sleeps
        assert tool_cores.set_tree_affinity(proc.pid, b) >= 3
        for t in tool_cores.session_tids([proc.pid])[proc.pid]:
            assert sorted(os.sched_getaffinity(t)) == b
    finally:
        tool_cores.kill_tree(proc)


@linux
def test_run_tool_reports_start_and_end():
    seen = []
    code = tool_cores.run_tool("true", "/tmp", None, 10, on_start=lambda p: seen.append(("s", p.pid)),
                               on_end=lambda p: seen.append(("e", p.pid)))
    assert code == 0 and [k for k, _ in seen] == ["s", "e"] and seen[0][1] == seen[1][1]


class _Pool:
    def max_threads(self): return 2
    def active_threads(self): return 2
    def set_active_threads(self, n): pass
    def set_cores(self, text): return True


class _Log:
    def __init__(self): self.events = []
    def emit(self, src, event, **kw): self.events.append((event, kw.get("value"), kw.get("unit")))


def test_lend_and_reclaim_move_under_the_tools_lock(monkeypatch):
    """R1 on #200: a tool that starts while the cores are lent is moved under _tools_lock, so a
    reclaim of a turn that starts at the same moment waits and then moves it back. Checked here by
    recording, for every move, whether the lock is held."""
    from src.cpu import cpu_side
    log = _Log()
    side = cpu_side.HybrimoeCpuSide(log, _Pool(), cores=[0, 1, 2, 3], tool_aware=True, within_affinity=False)
    monkeypatch.setattr(cpu_side, "check_cores", lambda cores, within=True: sorted(cores))
    moves = []
    monkeypatch.setattr(cpu_side, "set_trees_affinity",
                        lambda t, passes=2: moves.append((dict(t), side._tools_lock.locked())) or 0)

    class P:
        pid = 4242

    def fake_run(cmd, cwd, cores, timeout_s, within_affinity=True, on_start=None, on_end=None):
        on_start(P())
        side.reclaim_tools()                 # a turn starts while the tool runs
        on_end(P())
        return 0

    monkeypatch.setattr(cpu_side, "_run_tool", fake_run)
    side.lend_tools([0, 1, 2, 3])            # nobody decodes
    assert side.run_tool("make", "/tmp", [2, 3], 10) == 0
    assert [m[0] for m in moves] == [{}, {4242: [0, 1, 2, 3]}, {4242: [2, 3]}]
    assert all(locked for _, locked in moves)
    assert ("tools_move_ms", None, "ms") not in log.events            # every move time is a number
    assert sum(1 for e in log.events if e[0] == "tools_move_ms") == 2


def test_lend_events_go_through_a_real_event_log(monkeypatch):
    """12/10 queue: tools_lent was not in EVENTS, so the first lend raised in the driver."""
    import io
    import json
    from src.cpu import cpu_side
    from src.interfaces import EventLog
    out = io.StringIO()
    side = cpu_side.HybrimoeCpuSide(EventLog(out), _Pool(), cores=[0, 1, 2, 3], tool_aware=True,
                                    within_affinity=False)
    monkeypatch.setattr(cpu_side, "check_cores", lambda cores, within=True: sorted(cores))
    monkeypatch.setattr(cpu_side, "set_trees_affinity", lambda t, passes=2: 0)
    with side._tools_lock:
        side._tools[4242] = [2, 3]
    side.lend_tools([0, 1, 2, 3])
    side.reclaim_tools()
    events = [json.loads(l)["event"] for l in out.getvalue().splitlines()]
    assert events == ["tools_lent", "tools_move_ms", "tools_reclaimed", "tools_move_ms"]
