"""Which part of a driver run Nsight Systems records (R3, bench/nsys_decode.sh timeline).

A fixed `nsys --delay` guessed when decoding would happen and missed it (#155 job 10: the 60 s it
recorded fell while both sessions ran tools, 0.07 s of GPU work). Instead the driver opens the
capture itself, on events (nsys --capture-range=cudaProfilerApi):

    first_tool   opens at the first tool_start (session s) and closes at s's next turn_end after
                 its tool_end. The window holds: the tool start and the scheduler's moves (KV offload,
                 cache growth), the other sessions decoding while the tool runs, the tool end, the KV
                 coming back, and s's next turn (prefill and decode).

While open, every event also becomes an NVTX mark ("s0 tool_start"), and each turn and tool an NVTX
range ("s0 turn3", "s1 tool2"), pushed and popped by the session's own thread, so the timeline and
bench/nsys_summary.py's per-range rows line up with the event log.
"""
from __future__ import annotations

import sys
import time
from typing import Callable, Dict, Optional

WINDOWS = ("first_tool",)


class ProfileWindow:
    """Called with every event the driver emits (EventLog listener)."""

    def __init__(self, mode: str, start: Callable[[], None], stop: Callable[[], None],
                 push: Optional[Callable[[str], None]] = None, pop: Optional[Callable[[], None]] = None,
                 mark: Optional[Callable[[str], None]] = None):
        if mode not in WINDOWS:
            raise ValueError(f"unknown profile window {mode!r} (one of {', '.join(WINDOWS)})")
        self.mode = mode
        self._start, self._stop = start, stop
        self._push, self._pop, self._mark = push, pop, mark
        self.state = "armed"                    # armed -> open -> closed
        self.session: Optional[int] = None      # the session whose tool opened the window
        self._tool_done = False
        self._open_ranges: Dict[int, int] = {}  # session -> ranges this thread pushed while open
        self._count: Dict[tuple, int] = {}
        self.opened_at: Optional[float] = None
        self.closed_at: Optional[float] = None

    def _name(self, session, kind: str) -> str:
        k = self._count.get((session, kind), 0) + 1
        self._count[(session, kind)] = k
        return f"s{session} {kind}{k}"

    def __call__(self, rec: dict) -> None:
        ev, s = rec.get("event"), rec.get("session")
        if self.state == "armed" and ev == "tool_start":
            self.state, self.session = "open", s
            self.opened_at = time.time()
            self._start()
            print(f"[driver] cuda profiler started at session {s}'s first tool_start", file=sys.stderr)
        if self.state != "open":
            if ev in ("turn_start", "tool_start"):          # numbering counts every turn and tool
                self._name(s, ev[:-6])
            return
        if self._mark is not None:
            self._mark(f"s{s} {ev}")
        if ev in ("turn_start", "tool_start") and self._push is not None:
            self._push(self._name(s, ev[:-6]))
            self._open_ranges[s] = self._open_ranges.get(s, 0) + 1
        elif ev in ("turn_end", "tool_end") and self._pop is not None and self._open_ranges.get(s, 0) > 0:
            self._pop()
            self._open_ranges[s] -= 1
        if s == self.session and ev == "tool_end":
            self._tool_done = True
        elif s == self.session and ev == "turn_end" and self._tool_done:
            self.state = "closed"
            self.closed_at = time.time()
            self._stop()
            print(f"[driver] cuda profiler stopped at session {s}'s turn_end "
                  f"({self.closed_at - self.opened_at:.1f} s recorded)", file=sys.stderr)

    def close(self) -> None:
        """At the end of the run: stop a window that never reached its end event."""
        if self.state == "open":
            self.state = "closed"
            self._stop()


def cuda_window(mode: str) -> ProfileWindow:
    """The real thing: cudaProfilerStart/Stop and NVTX through torch."""
    import torch
    nvtx = torch.cuda.nvtx
    return ProfileWindow(mode, torch.cuda.profiler.start, torch.cuda.profiler.stop,
                         push=nvtx.range_push, pop=nvtx.range_pop, mark=nvtx.mark)
