"""bench/make_traces.py and the -j / --seconds of bench/stressors.py (runs 4 and 5)."""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
import make_traces as mt  # noqa: E402
from src.driver.trace import parse_trace  # noqa: E402
from src.scheduler.policies import tool_cores_wanted  # noqa: E402

BUILD_C = json.loads((REPO / "bench/traces/build_c.json").read_text())


def est(data):
    return [t["est_seconds"] for t in mt.tools(data)]


def test_scale_est_changes_estimates_only():
    before = est(BUILD_C)
    out = mt.scale_est(BUILD_C, 0.5)
    assert est(out) == [round(e * 0.5, 3) for e in est(BUILD_C)]
    assert [t["cmd"] for t in mt.tools(out)] == [t["cmd"] for t in mt.tools(BUILD_C)]
    assert [t["user"] for t in out["turns"]] == [t["user"] for t in BUILD_C["turns"]]
    assert out["session"] == "build_c_est_x0.5" and out["repo"] == BUILD_C["repo"]
    parse_trace(out)
    assert est(BUILD_C) == before                    # the input is not changed


def stressor_args(cmd):
    """The stressor's arguments after the script, and the script path, from a tool command.
    shlex.split, not string matching: on Windows shlex.quote puts the path in quotes (R3 on #89)."""
    argv = shlex.split(cmd)
    return argv[2:], argv[1]


def test_swap_tools_keeps_lengths_and_prompts():
    for kind in mt.KINDS:
        out = mt.swap_tools(BUILD_C, kind)
        assert est(out) == est(BUILD_C)
        assert [t["user"] for t in out["turns"]] == [t["user"] for t in BUILD_C["turns"]]
        parse_trace(out)
    first, grep = est(BUILD_C)[0], est(BUILD_C)[2]    # the full build; grep, under 1 s (#83: measured)
    assert first > 1 > grep
    wait = [t["cmd"] for t in mt.tools(mt.swap_tools(BUILD_C, "wait"))]
    assert wait[0] == f"sleep {first:g}" and wait[2] == f"sleep {grep:g}"
    mem = [t["cmd"] for t in mt.tools(mt.swap_tools(BUILD_C, "mem"))]
    args, script = stressor_args(mem[0])
    assert Path(script).name == "stressors.py"
    assert args == ["vm", "-j", "4", "--bytes", "1G", "--seconds", f"{first:g}"]
    assert Path(script).is_absolute()                # tools run in a copy of the repo
    assert mem[2] == f"sleep {grep:g}"               # under 1 s: no Python start-up in the tool time


def test_stressor_commands_get_their_cores_from_the_scheduler():
    """-j 4 in the command: the scheduler gives it 4 cores, as for make -j4."""
    for kind in ("mem", "cpu"):
        cmd = mt.tools(mt.swap_tools(BUILD_C, kind))[0]["cmd"]
        assert tool_cores_wanted(cmd, cmd.split()[0], {}) == 4
    assert tool_cores_wanted("sleep 60", "sleep", {}) == 1


@pytest.mark.parametrize("target", [0.10, 0.25, 0.50, 0.75])
def test_share_hits_the_target_in_the_input_proportions(target):
    out = mt.share(BUILD_C, target, decode_s=240)
    w = sum(est(out))
    assert abs(w / (w + 240) - target) < 0.005
    a, b = est(BUILD_C), est(out)
    assert abs(b[0] / b[1] - a[0] / a[1]) < 0.01     # build : test stays 60 : 40
    assert out["session"] == f"build_c_share{round(target * 100)}"
    parse_trace(out)


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        mt.share(BUILD_C, 1.0, decode_s=240)
    with pytest.raises(ValueError):
        mt.share(BUILD_C, 0.5, decode_s=0)
    with pytest.raises(ValueError):
        mt.scale_est(BUILD_C, 0)
    with pytest.raises(ValueError):
        mt.swap_tools(BUILD_C, "gpu")


def test_cli_writes_a_trace_the_driver_runs(tmp_path):
    """share with tiny lengths, then the real driver (mock engine) replays it, tools included."""
    out = tmp_path / "t.json"
    subprocess.run([sys.executable, str(REPO / "bench/make_traces.py"), "share", str(REPO / "bench/traces/build_c.json"),
                    "0.5", "--decode-s", "3", "--min-stressor-s", "0.5", "-o", str(out)], check=True, cwd=tmp_path)
    data = json.loads(out.read_text())
    assert abs(sum(est(data)) - 3) < 0.05
    assert any(t["cmd"].startswith(shlex.quote(sys.executable)) and stressor_args(t["cmd"])[0][:3] == ["cpu", "-j", "4"]
               for t in mt.tools(data))
    env = dict(os.environ, JOB_DIR=str(tmp_path))
    p = subprocess.run([sys.executable, "-m", "src.driver.driver", str(out), "--engine", "mock",
                        "--policy", "tool_aware", "--set", "tool_aware_cpu=true", "--log", str(tmp_path / "e.jsonl")],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "tool exit codes [0, 0, 0, 0, 0, 0]" in p.stderr


def test_stressor_stops_by_itself_and_reads_j(tmp_path):
    t = time.perf_counter()
    subprocess.run([sys.executable, str(REPO / "bench/stressors.py"), "cpu", "-j", "2", "--seconds", "0.3"],
                   check=True, timeout=30)
    assert time.perf_counter() - t < 10
    p = subprocess.run([sys.executable, str(REPO / "bench/stressors.py"), "cpu", "2", "-j", "3"],
                       capture_output=True, text=True, timeout=30)
    assert p.returncode == 2 and "differ" in p.stderr


def test_nice_wraps_every_tool_and_keeps_the_core_count():
    from src.scheduler.policies import tool_cores_wanted
    data = json.loads((REPO / "bench/traces/build_c_heavy.json").read_text())
    out = mt.renice(data, 19)
    before, after = mt.tools(data), mt.tools(out)
    assert len(before) == len(after)
    for a, b in zip(before, after):
        assert b["cmd"].startswith("nice --adjustment=19 sh -c ")
        assert b["est_seconds"] == a["est_seconds"]
        assert tool_cores_wanted(b["cmd"], "", {}) == tool_cores_wanted(a["cmd"], "", {})   # -j10 still 10
    assert out["session"].endswith("_nice19")
    with pytest.raises(ValueError):
        mt.renice(data, 25)


def test_node_wraps_every_tool_in_numactl():
    data = json.loads((REPO / "bench/traces/build_c_heavy.json").read_text())
    out = mt.to_node(data, 1)
    before, after = mt.tools(data), mt.tools(out)
    assert len(before) == len(after)
    for a, b in zip(before, after):
        assert b["cmd"].startswith("numactl --cpunodebind=1 --membind=1 sh -c ")
        assert b["est_seconds"] == a["est_seconds"]
    assert out["session"].endswith("_node1")
    with pytest.raises(ValueError):
        mt.to_node(data, -1)
    mt.main(["node", str(REPO / "bench/traces/build_c_heavy.json"), "1", "-o", str(REPO / "results/_t_node1.json")])
    (REPO / "results/_t_node1.json").unlink()


def test_cores_wraps_every_tool_in_taskset():
    data = json.loads((REPO / "bench/traces/build_c.json").read_text())
    out = mt.to_cores(data, "3-8,23-28")
    for a, b in zip(mt.tools(data), mt.tools(out)):
        assert b["cmd"].startswith("taskset -c 3-8,23-28 sh -c ")
        assert b["est_seconds"] == a["est_seconds"]
    assert out["session"] == "build_c_cores3-8_23-28"
    with pytest.raises(ValueError):
        mt.to_cores(data, "3-8; rm -rf /")
    mt.main(["cores", str(REPO / "bench/traces/build_c_heavy.json"), "3-8,23-28", "-o", str(REPO / "results/_t_cores.json")])
    (REPO / "results/_t_cores.json").unlink()
