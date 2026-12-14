"""src/driver/profile_window.py: the Nsight capture opens at the first tool_start and closes at that
session's next turn_end after its tool_end; NVTX ranges per turn and tool while open. No GPU."""
import io

import pytest

from src.driver.profile_window import ProfileWindow
from src.interfaces import EventLog


def make():
    calls = []
    w = ProfileWindow("first_tool", lambda: calls.append("start"), lambda: calls.append("stop"),
                      push=lambda n: calls.append(("push", n)), pop=lambda: calls.append("pop"),
                      mark=lambda n: None)
    log = EventLog(io.StringIO())
    log.listeners.append(w)
    return w, log, calls


def test_window_spans_one_tool_and_the_next_turn():
    w, log, calls = make()
    log.emit("driver", "turn_start", session=0)
    log.emit("driver", "turn_end", session=0)
    assert calls == [] and w.state == "armed"
    log.emit("driver", "tool_start", session=0)            # opens
    log.emit("driver", "turn_start", session=1)            # the other session decodes meanwhile
    log.emit("driver", "turn_end", session=1)
    log.emit("driver", "tool_end", session=0)
    log.emit("driver", "turn_start", session=0)
    assert "stop" not in calls
    log.emit("driver", "turn_end", session=0)              # closes
    assert calls == ["start", ("push", "s0 tool1"), ("push", "s1 turn1"), "pop", "pop",
                     ("push", "s0 turn2"), "pop", "stop"]
    assert w.state == "closed"
    log.emit("driver", "tool_start", session=1)            # nothing after the window
    assert calls[-1] == "stop"


def test_turn_end_of_the_session_before_its_tool_ends_does_not_close():
    w, log, calls = make()
    log.emit("driver", "tool_start", session=0)
    log.emit("driver", "turn_end", session=0)               # not after tool_end: stays open
    assert w.state == "open"
    w.close()
    assert calls[-1] == "stop" and w.state == "closed"
    w.close()
    assert calls.count("stop") == 1


def test_unknown_mode():
    with pytest.raises(ValueError):
        ProfileWindow("whenever", lambda: None, lambda: None)
