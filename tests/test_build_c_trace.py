"""bench/traces/build_c.json and its project (bench/toy_repos/c_build): the trace loads, every tool
runs inside the project, and the module generator is deterministic. The real build runs on the
measurement machine (bench/measure_tools.py); here only a 2-module build, if a C compiler exists."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.driver.trace import load_trace  # noqa: E402

PROJ = REPO / "bench/toy_repos/c_build"


def test_trace_loads_and_stays_in_project():
    t = load_trace(str(REPO / "bench/traces/build_c.json"))
    assert t.repo == "bench/toy_repos/c_build"
    tools = [x.tool for x in t.turns if x.tool]
    assert len(tools) == 6
    for call in tools:
        assert (REPO / call.cwd).resolve().is_relative_to(PROJ.resolve())
    assert sum(c.est_seconds for c in tools) > 100      # long tools: the point of this trace


def test_every_tool_states_its_cores():
    """The scheduler reads a tool's cores from -jN (src/scheduler/policies.py tool_cores_wanted):
    every build or test command says it, 4 in build_c and 10 in build_c_heavy (r1b, #79)."""
    sys.path.insert(0, str(REPO))
    from src.scheduler.policies import tool_cores_wanted
    for name, n in (("build_c", 4), ("build_c_heavy", 10)):
        t = load_trace(str(REPO / f"bench/traces/{name}.json"))
        assert t.repo == "bench/toy_repos/c_build"
        for call in (x.tool for x in t.turns if x.tool):
            if "make" in call.cmd:
                assert tool_cores_wanted(call.cmd, call.name, {}) == n, call.cmd



def test_test_memory_fits_next_to_the_model():
    """A test tool holds (shards running at once) x 3 arrays x MB. Node 0 has 62.5 GiB and the model
    32.6 to 46.1 GiB of it (run 1), so at 4 sessions a test may hold about 3 GiB (#83, R4): build_c's
    make -j4 test at MB=256, and build_c_heavy's -j10 with MB=100."""
    import re
    for name in ("build_c", "build_c_heavy"):
        t = load_trace(str(REPO / f"bench/traces/{name}.json"))
        for call in (x.tool for x in t.turns if x.tool):
            for part in call.cmd.split("&&"):
                if not re.search(r"\bmake\b.*\btest\b", part):
                    continue
                var = lambda k, d: int((re.search(rf"\b{k}=(\d+)", part) or [None, d])[1])
                jobs = int(re.search(r"-j(\d+)", part)[1])
                mb = min(jobs, var("SHARDS", 4)) * 3 * var("MB", 256)
                assert mb <= 3100, (name, part, mb)

def test_generator_is_deterministic(tmp_path):
    shutil.copytree(PROJ, tmp_path / "p")
    run = lambda: subprocess.run([sys.executable, "tools/gen.py", "3"], cwd=tmp_path / "p",
                                 capture_output=True, text=True, check=True).stdout.split()
    first = run()
    text = (tmp_path / "p/src/gen/mod_0002.c").read_text()
    assert first == ["src/gen/all.c"] + [f"src/gen/mod_{m:04d}.c" for m in range(3)]
    assert run() == first and (tmp_path / "p/src/gen/mod_0002.c").read_text() == text


@pytest.mark.skipif(not shutil.which("make"), reason="needs make")
def test_each_shard_is_its_own_target(tmp_path):
    """make test is one make target per shard, so `make -jN test` runs N of them at once."""
    p = tmp_path / "p"
    shutil.copytree(PROJ, p)
    out = subprocess.run(["make", "-n", "test", "SHARDS=3", "FILES=2"], cwd=p, capture_output=True,
                         text=True, env=dict(os.environ, CC="cc")).stdout
    shards = [ln for ln in out.splitlines() if "./test_main" in ln]
    assert [ln.split()[-1] for ln in shards] == ["0", "1", "2"], out


@pytest.mark.skipif(not shutil.which("cc") or not shutil.which("make"), reason="needs cc and make")
def test_small_build_fails_then_passes(tmp_path):
    p = tmp_path / "p"
    shutil.copytree(PROJ, p)
    env = dict(os.environ, FILES="2", MB="8", REPS="2", CC="cc")
    sh = lambda cmd: subprocess.run(["bash", "-c", cmd], cwd=p, env=env, capture_output=True, text=True)
    assert sh("make -j4").returncode == 0
    assert sh("make -j4 test").returncode != 0              # the bug
    assert sh("sed -i.bak 's/a\\[i\\] >= threshold/a[i] > threshold/' src/stats.c && make -j4").returncode == 0
    assert sh("make -j4 test").returncode == 0
    assert sh("make test SHARDS=3").returncode == 0           # without -j the shards run one by one
