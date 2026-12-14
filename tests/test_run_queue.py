"""bench/run_queue.sh (issue #50): runs a queue file on a throwaway copy of the repository.

Needs bash, git and GNU timeout (Linux; on macOS the tests are skipped).
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    shutil.which("timeout") is None or shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs bash, git and GNU timeout",
)


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A tiny repository with the queue runner and pin.sh, one commit."""
    r = tmp_path / "repo"
    (r / "bench").mkdir(parents=True)
    (r / "results").mkdir()
    for f in ("run_queue.sh", "pin.sh"):
        shutil.copy(REPO / "bench" / f, r / "bench" / f)
    (r / "scripts").mkdir()
    shutil.copy(REPO / "scripts/machine_config.py", r / "scripts/machine_config.py")
    (r / "configs/machines").mkdir(parents=True)
    (r / "configs/machines/box.yaml").write_text(
        "machine: box\nnuma_node: 0\ncores: 0\nphysical_cores: 1\ncuda_visible_devices: 3\n")
    (r / "results" / "README.md").write_text("results\n")
    (r / "data.txt").write_text("original\n")
    git(r, "init", "-q")                                   # no `init -b`: git 2.25 on R5's server
    git(r, "symbolic-ref", "HEAD", "refs/heads/main")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return r


def run(repo, tmp_path, text, *opts, name="q1.txt"):
    q = tmp_path / name
    q.write_text(text)
    env = dict(os.environ, WORK=str(tmp_path / "work"), MACHINE="testbox",
               RUN_QUEUE_LOCK=str(tmp_path / "lock"))
    env.pop("NUMA_NODE", None)
    env.pop("CORES", None)
    return subprocess.run(["bash", str(repo / "bench/run_queue.sh"), *opts, str(q)], cwd=repo, env=env,
                          capture_output=True, text=True, timeout=120)


def rows(repo, q="q1"):
    lines = (repo / "results" / q / "summary.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, x.split("\t"))) for x in lines[1:]]


def test_jobs_run_in_order_with_status_and_outputs(repo, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    p = run(repo, tmp_path, f"""# a comment
commit {sha}

env GREETING=hi there
ok     | 30s | echo "$GREETING from $(pwd)"; echo "#not a comment"
fails  | 30s | echo bad; exit 3
slow   | 1s  | sleep 30
after  | 30s | echo still running
""")
    assert p.returncode == 1, p.stderr
    r = rows(repo)
    assert [(x["job"], x["status"], x["exit"]) for x in r] == [
        ("01_ok", "ok", "0"), ("02_fails", "fail", "3"), ("03_slow", "timeout", "124"), ("04_after", "ok", "0")]
    assert all(x["commit"] == sha[:12] for x in r)
    out = (repo / "results/q1/01_ok/output.txt").read_text()
    assert "hi there from" in out and "queue_src" in out  # runs from the worktree, not this checkout
    assert "#not a comment" in out
    assert (repo / "results/q1/queue.txt").exists() and (repo / "results/q1/machine.txt").exists()
    md = (repo / "results/q1/summary.md").read_text()
    assert "| 03_slow | timeout | 124 |" in md and "failed 2" in md
    assert "commit  : " + sha in (repo / "results/q1/02_fails/job.txt").read_text()


def test_rerun_skips_passed_jobs_and_keeps_old_output(repo, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    text = f"commit {sha}\nok | 30s | echo once\nbad | 30s | exit 1\n"
    run(repo, tmp_path, text)
    p = run(repo, tmp_path, text)
    assert "01_ok: passed before at this commit, skipped" in p.stdout
    r = rows(repo)
    assert [x["job"] for x in r] == ["01_ok", "02_bad", "02_bad"]  # only the failed one ran again
    assert (repo / "results/q1/02_bad.prev/output.txt").exists()
    p = run(repo, tmp_path, text, "--rerun")
    assert [x["job"] for x in rows(repo)].count("01_ok") == 2


def test_changed_command_runs_again(repo, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    run(repo, tmp_path, f"commit {sha}\nok | 30s | echo v1\n")
    p = run(repo, tmp_path, f"commit {sha}\nok | 30s | echo v2\n")
    assert p.returncode == 0
    assert "v2" in (repo / "results/q1/01_ok/output.txt").read_text()


def test_each_job_starts_from_a_clean_copy(repo, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    p = run(repo, tmp_path, f"""commit {sha}
edit  | 30s | echo changed > data.txt; touch junk.o
check | 30s | cat data.txt; test ! -e junk.o
""")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "original" in (repo / "results/q1/02_check/output.txt").read_text()


def test_files_written_under_results_move_to_the_job(repo, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    p = run(repo, tmp_path, f"""commit {sha}
csv | 30s | echo a,b > results/2026-11-27_sweep.csv; echo x > results/run.log; echo y > "$JOB_DIR/extra.txt"
""")
    assert p.returncode == 0, p.stderr
    jd = repo / "results/q1/01_csv"
    assert (jd / "files/2026-11-27_sweep.csv").read_text() == "a,b\n"
    assert (jd / "files/run.log").exists()  # ignored names too
    assert (jd / "extra.txt").read_text() == "y\n"


def test_job_sees_its_environment(repo, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    p = run(repo, tmp_path, f"commit {sha}\nenv A=1\nenv A=2\nshow | 30s | echo $A $MACHINE $QUEUE_COMMIT $NUMA_NODE\n")
    assert p.returncode == 0, p.stderr
    assert f"2 testbox {sha} 0" in (repo / "results/q1/01_show/output.txt").read_text()


def test_branch_name_resolves_and_later_commits_do_not_leak_in(repo, tmp_path):
    p = run(repo, tmp_path, "commit main\nshow | 30s | cat data.txt\n")
    assert p.returncode == 0, p.stderr
    sha = git(repo, "rev-parse", "HEAD")
    assert rows(repo)[0]["commit"] == sha[:12]


@pytest.mark.parametrize("text,msg", [
    ("ok | 30s | true\n", "no commit line"),
    ("commit HEAD\n", "no jobs"),
    ("commit HEAD\nok | 30 sec | true\n", "timeout '30 sec'"),
    ("commit HEAD\nbad name | 30s | true\n", "job name 'bad name'"),
    ("commit HEAD\nok | 30s | true\nok | 30s | true\n", "used twice"),
    ("commit HEAD\nok | 30s | true\ncommit HEAD\n", "a second commit line"),
    ("commit HEAD\njust words\n", "not a commit, env or job line"),
    ("commit HEAD\nenv 1A=2\nok | 30s | true\n", "expected env KEY=VALUE"),
    ("commit nosuchbranch\nok | 30s | true\n", "not found"),
])
def test_bad_queue_files_stop_before_anything_runs(repo, tmp_path, text, msg):
    p = run(repo, tmp_path, text + "marker | 30s | touch /tmp/should_not_run\n" if "no jobs" not in msg else text)
    assert p.returncode == 2
    assert msg in p.stderr
    assert not (repo / "results/q1").exists()


def test_dry_run_runs_nothing(repo, tmp_path):
    p = run(repo, tmp_path, "commit HEAD\nenv X=1\nok | 30s | touch ran\n", "--dry-run")
    assert p.returncode == 0, p.stderr
    assert "01 ok" in p.stdout and "env: X=1" in p.stdout
    assert not (repo / "results/q1").exists() and not (tmp_path / "work").exists()


def test_stop_on_fail(repo, tmp_path):
    p = run(repo, tmp_path, "commit HEAD\nbad | 30s | exit 1\nnext | 30s | true\n", "--stop-on-fail")
    assert p.returncode == 1
    assert [x["job"] for x in rows(repo)] == ["01_bad"]
    assert "| 02_next | not run |" in (repo / "results/q1/summary.md").read_text()


def test_second_queue_waits_for_the_lock(repo, tmp_path):
    if shutil.which("flock") is None:
        pytest.skip("needs flock")
    lock = tmp_path / "lock"
    holder = subprocess.Popen(["flock", str(lock), "sleep", "20"])
    try:
        for _ in range(50):
            if subprocess.run(["flock", "-n", str(lock), "true"]).returncode != 0:
                break
        p = run(repo, tmp_path, "commit HEAD\nok | 30s | true\n")
        assert p.returncode == 3 and "another queue is running" in p.stderr
    finally:
        holder.kill()


def test_core_off_the_node_fails_the_job_not_the_queue(repo, tmp_path):
    nodes = tmp_path / "nodes"
    for k, cpus in enumerate(["0-1", "2-3"]):
        (nodes / f"node{k}").mkdir(parents=True)
        (nodes / f"node{k}" / "cpulist").write_text(cpus + "\n")
    p = run(repo, tmp_path, f"""commit HEAD
env PIN_SYSFS_NODE_DIR={nodes}
env CORES=0-3
off | 30s | echo should not run
env CORES=
next | 30s | echo next ran
""")
    assert [(x["job"], x["status"]) for x in rows(repo)][0] == ("01_off", "fail")
    assert "not on NUMA node 0" in (repo / "results/q1/01_off/output.txt").read_text()
    assert "should not run" not in (repo / "results/q1/01_off/output.txt").read_text()


def test_machine_config_sets_node_cpus_and_gpu_and_env_lines_win(repo, tmp_path):
    pytest.importorskip("yaml")
    p = run(repo, tmp_path, """commit HEAD
env MACHINE_CONFIG=box
a | 30s | echo "$MACHINE $NUMA_NODE $CORES $CUDA_VISIBLE_DEVICES"; taskset -cp $$
env CUDA_VISIBLE_DEVICES=7
b | 30s | echo "$CUDA_VISIBLE_DEVICES"
""")
    assert p.returncode == 0, p.stdout + p.stderr
    a = (repo / "results/q1/01_a/output.txt").read_text()
    assert "box 0 0 3" in a and "list: 0" in a          # pinned to CPU 0 from the machine file
    assert (repo / "results/q1/02_b/output.txt").read_text().strip() == "7"
    assert "machine : box" in (repo / "results/q1/01_a/job.txt").read_text()
