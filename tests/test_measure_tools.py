"""bench/measure_tools.py: the machine column and the trace note take --machine, else $MACHINE, else the hostname."""
import csv
import json
import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("resource")  # Unix only; bench/measure_tools.py imports it

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import measure_tools  # noqa: E402

TRACE = {"session": "tiny", "turns": [{"user": "run it", "tool": {"cmd": "true", "cwd": ".", "est_seconds": 1.0}}]}


def run(tmp_path, monkeypatch, env, extra):
    if env is None:
        monkeypatch.delenv("MACHINE", raising=False)
    else:
        monkeypatch.setenv("MACHINE", env)
    trace = tmp_path / "tiny.json"
    trace.write_text(json.dumps(TRACE))
    out, tout = tmp_path / "t.csv", tmp_path / "tiny_out.json"
    assert measure_tools.main([str(trace), "--runs", "1", "--out", str(out), "--trace-out", str(tout)] + extra) == 0
    rows = list(csv.DictReader(out.open()))
    return {r["machine"] for r in rows}, json.loads(tout.read_text())["note"]


@pytest.mark.parametrize("env,extra,want", [
    ("r5", [], "r5"),
    ("r5", ["--machine", "other"], "other"),
    ("", [], None),
    (None, [], None),
])
def test_machine_column(tmp_path, monkeypatch, env, extra, want):
    want = want or socket.gethostname().split(".")[0]
    machines, note = run(tmp_path, monkeypatch, env, extra)
    assert machines == {want}
    assert f"on {want} (median of 1" in note
