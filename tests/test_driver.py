"""Driver checks with mocks only (no GPU, no model). R3 checklist in docs/workflow.md 3.2."""
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from src.driver.driver import (TIMEOUT_EXIT, Driver, MockEngine, event_signature, valid_order)
from src.driver.trace import load_trace, parse_trace
from src.interfaces import EventLog, MockCpuSide, MockScheduler

PY = f'"{sys.executable}"'


def make_trace(cwd="."):
    return parse_trace({
        "session": "unit",
        "turns": [
            {"user": "First question, long enough for the model.",
             "tool": {"cmd": f'{PY} -c "print(\'hello from tool\')"', "cwd": cwd, "est_seconds": 0.1}},
            {"user": None,
             "tool": {"cmd": f'{PY} -c "import sys; print(\'bad\'); sys.exit(3)"', "cwd": cwd, "est_seconds": 0.1}},
            {"user": "Last question, no tool after it.", "tool": None},
        ],
    })


def run_once(tmp_path, trace, timeout=30.0):
    buf = io.StringIO()
    log = EventLog(buf)
    d = Driver(MockEngine(), MockScheduler(log), MockCpuSide(log), log,
               repo_root=tmp_path, tool_timeout_s=timeout)
    res = d.run([trace])[0]
    return res, event_signature(buf.getvalue().splitlines())


def test_events_in_valid_order_and_exit_codes(tmp_path):
    res, sig = run_once(tmp_path, make_trace())
    assert [t.exit_code for t in res.tools] == [0, 3]
    assert valid_order(sig, 0)
    driver_events = [e for (src, e, _s, _v) in sig if src == "driver"]
    assert driver_events == ["turn_start", "turn_end", "tool_start", "tool_end",
                             "turn_start", "turn_end", "tool_start", "tool_end",
                             "turn_start", "turn_end"]


def test_tool_output_goes_into_next_user_message(tmp_path):
    res, _ = run_once(tmp_path, make_trace())
    second_user = res.messages[2]
    assert second_user["role"] == "user"
    assert "hello from tool" in second_user["content"] and "exit code 0" in second_user["content"]
    third_user = res.messages[4]["content"]
    assert "exit code 3" in third_user and "bad" in third_user and "Last question" in third_user
    assert [m["role"] for m in res.messages] == ["user", "assistant"] * 3


def test_same_trace_twice_same_events(tmp_path):
    _, a = run_once(tmp_path, make_trace())
    _, b = run_once(tmp_path, make_trace())
    assert a == b


def test_timeout_reported_not_swallowed(tmp_path):
    trace = parse_trace({"session": "slow", "turns": [
        {"user": "Run something slow.",
         "tool": {"cmd": f'{PY} -c "import time; time.sleep(5)"', "cwd": ".", "est_seconds": 5}}]})
    res, sig = run_once(tmp_path, trace, timeout=0.5)
    assert res.tools[0].exit_code == TIMEOUT_EXIT
    assert ("driver", "tool_end", 0, TIMEOUT_EXIT) in sig


@pytest.mark.parametrize("bad, msg", [
    ({"turns": [{"user": "x"}]}, "session"),
    ({"session": "s", "turns": []}, "turns"),
    ({"session": "s", "turns": [{"user": None}]}, "first turn"),
    ({"session": "s", "turns": [{"user": "x", "tool": {"cmd": ""}}]}, "cmd"),
    ({"session": "s", "turns": [{"user": "x", "tool": {"cmd": "ls", "est_seconds": -1}}]}, "est_seconds"),
])
def test_bad_traces_rejected(bad, msg):
    with pytest.raises(ValueError, match=msg):
        parse_trace(bad)


def test_r5_toy_trace_parses():
    t = load_trace("bench/traces/toy_c.json")
    assert t.name == "toy_c" and len(t.turns) == 5
    assert [c.tool.name for c in t.turns] == ["make", "make", "grep", "sed", "make"]


@pytest.mark.skipif(shutil.which("make") is None or shutil.which("cc") is None or sys.platform == "win32",
                    reason="needs make and a C compiler (Linux/WSL)")
def test_r5_toy_trace_runs(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree("bench", repo / "bench")
    res, sig = run_once(repo, load_trace("bench/traces/toy_c.json"), timeout=120)
    codes = [t.exit_code for t in res.tools]
    assert codes[0] == 0 and codes[1] != 0 and codes[-1] == 0   # build ok, test fails, fixed test passes
    assert valid_order(sig, 0)


APPEND = "open('f.txt', 'a').write('x')\n"
CHECK = "import sys\nsys.exit(len(open('f.txt').read()))\n"


def make_proj(root):
    """A repo with an empty f.txt, a script that appends to it and one that exits with its length."""
    (root / "proj" / "sub").mkdir(parents=True)
    (root / "proj" / "f.txt").write_text("")
    (root / "proj" / "append.py").write_text(APPEND)
    (root / "proj" / "check.py").write_text(CHECK)


def edit_trace(name="edit"):
    """Like toy_c: one tool changes a file of the repo (sed -i), the next reads it back."""
    return parse_trace({"session": name, "repo": "proj", "turns": [
        {"user": "Change the file.", "tool": {"cmd": f"{PY} append.py", "cwd": "proj"}},
        {"user": "Check the file.", "tool": {"cmd": f"{PY} check.py", "cwd": "proj/sub/.."}}]})


def workspaces(name):
    return list(Path(tempfile.gettempdir()).glob(f"taco_{name}_*"))


def test_tools_run_in_a_copy_of_the_repo(tmp_path):
    make_proj(tmp_path)
    codes = [[t.exit_code for t in run_once(tmp_path, edit_trace())[0].tools] for _ in range(2)]
    assert codes == [[0, 1], [0, 1]]                         # each replay starts from the same files
    assert (tmp_path / "proj" / "f.txt").read_text() == ""   # the checkout is untouched
    assert workspaces("edit") == []                          # copies removed


def test_keep_workspace(tmp_path):
    make_proj(tmp_path)
    log = EventLog(io.StringIO())
    d = Driver(MockEngine(), MockScheduler(log), MockCpuSide(log), log, repo_root=tmp_path,
               keep_workspace=True)
    d.run([edit_trace("keep")])
    kept = workspaces("keep")
    try:
        assert len(kept) == 1 and (kept[0] / "proj" / "f.txt").read_text() == "x"
    finally:
        for k in kept:
            shutil.rmtree(k)


def test_cwd_outside_repo_rejected_before_running(tmp_path):
    make_proj(tmp_path)
    tr = parse_trace({"session": "out", "repo": "proj", "turns": [
        {"user": "x", "tool": {"cmd": f"{PY} append.py", "cwd": "proj"}},
        {"user": "y", "tool": {"cmd": "echo hi", "cwd": "."}}]})
    buf = io.StringIO()
    log = EventLog(buf)
    with pytest.raises(ValueError, match="outside"):
        Driver(MockEngine(), MockScheduler(log), MockCpuSide(log), log, repo_root=tmp_path).run([tr])
    assert buf.getvalue() == "" and (tmp_path / "proj" / "f.txt").read_text() == ""   # nothing ran
    assert workspaces("out") == []
