"""Agent traces (format: bench/WORKLOADS.md, "Trace format"). R3 reads, R5 writes them.

    {"session": "toy_c", "repo": "bench/toy_repos/c_proj", "turns": [
      {"user": "...", "tool": {"cmd": "make -j4", "cwd": "bench/toy_repos/c_proj", "est_seconds": 2.1}},
      {"user": null, "tool": null}
    ]}

`session` is the trace's name (a string). The driver gives each replayed session its own
integer id (the session_id of src/interfaces.py), so one trace can run as several sessions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class ToolCall:
    cmd: str
    cwd: str                  # relative to the repo root
    est_seconds: float

    @property
    def name(self) -> str:
        """Short tool name for Scheduler.on_tool_start: the first word of the command."""
        words = self.cmd.split()
        return words[0] if words else ""


@dataclass(frozen=True)
class Turn:
    user: Optional[str]       # None: the model continues from the previous tool output
    tool: Optional[ToolCall]  # None: no tool call after this model turn


@dataclass(frozen=True)
class Trace:
    name: str
    repo: Optional[str]
    turns: List[Turn]


def parse_trace(data: dict, where: str = "trace") -> Trace:
    """Check every field before anything runs, so a bad trace fails at once with its location."""
    if not isinstance(data, dict):
        raise ValueError(f"{where}: top level must be an object")
    name = data.get("session")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{where}: 'session' must be a non-empty string")
    turns_in = data.get("turns")
    if not isinstance(turns_in, list) or not turns_in:
        raise ValueError(f"{where}: 'turns' must be a non-empty list")
    turns = []
    for i, t in enumerate(turns_in):
        at = f"{where}, turn {i}"
        if not isinstance(t, dict):
            raise ValueError(f"{at}: must be an object")
        user = t.get("user")
        if user is not None and not isinstance(user, str):
            raise ValueError(f"{at}: 'user' must be a string or null")
        if i == 0 and not user:
            raise ValueError(f"{at}: the first turn needs a 'user' message")
        tool = t.get("tool")
        call = None
        if tool is not None:
            if not isinstance(tool, dict) or not isinstance(tool.get("cmd"), str) or not tool["cmd"].strip():
                raise ValueError(f"{at}: 'tool' needs a non-empty 'cmd'")
            cwd = tool.get("cwd", ".")
            est = tool.get("est_seconds", 0.0)
            if not isinstance(cwd, str):
                raise ValueError(f"{at}: 'tool.cwd' must be a string")
            if isinstance(est, bool) or not isinstance(est, (int, float)) or est < 0:
                raise ValueError(f"{at}: 'tool.est_seconds' must be a number >= 0")
            call = ToolCall(tool["cmd"], cwd, float(est))
        turns.append(Turn(user, call))
    repo = data.get("repo")
    return Trace(name, repo if isinstance(repo, str) else None, turns)


def load_trace(path) -> Trace:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not valid JSON ({e})") from e
    return parse_trace(data, str(path))
