"""bench/r5_run.sh (issue #50): pending queue -> run -> results branch, with a stand-in for run_queue."""
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUB = """#!/bin/sh
# stand-in for run_queue.sh: write a summary for the queue named in the last argument
for q; do :; done
n=$(basename "$q" .txt)
[ "$1" = --dry-run ] && { echo "dry $n"; exit 0; }
mkdir -p results/$n/01_job
echo "| job | ok |" > results/$n/summary.md
echo out > results/$n/01_job/output.txt
"""


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def setup(tmp_path):
    origin = tmp_path / "origin.git"
    # no `init -b`: R5's server has git 2.25 (-b needs 2.28)
    git(tmp_path, "init", "-q", "--bare", str(origin))
    git(origin, "symbolic-ref", "HEAD", "refs/heads/main")
    co = tmp_path / "co"
    git(tmp_path, "clone", "-q", str(origin), str(co))
    git(co, "symbolic-ref", "HEAD", "refs/heads/main")   # an empty clone starts on git's default branch
    for k, v in (("user.name", "t"), ("user.email", "t@t")):
        git(co, "config", k, v)
    (co / "bench/queue/pending").mkdir(parents=True)
    shutil.copy(REPO / "bench/r5_run.sh", co / "bench/r5_run.sh")
    (co / "bench/queue/pending/2026-11-25_a.txt").write_text("commit main\njob | 1m | true\n")
    git(co, "add", "-A")
    git(co, "commit", "-q", "-m", "init")
    git(co, "push", "-q", "origin", "main")
    stub = tmp_path / "stub.sh"
    stub.write_text(STUB)
    stub.chmod(0o755)
    env = dict(os.environ, RUN_QUEUE=f"sh {stub}", R5_RUN_NO_GH="1")
    return origin, co, env


def run(co, env, *a):
    return subprocess.run(["bash", "bench/r5_run.sh", *a], cwd=co, env=env, capture_output=True, text=True)


def test_runs_pending_queue_and_pushes_a_results_branch(tmp_path):
    origin, co, env = setup(tmp_path)
    p = run(co, env)
    assert p.returncode == 0, p.stdout + p.stderr
    files = git(origin, "ls-tree", "-r", "--name-only", "results/2026-11-25_a").split("\n")
    assert "results/2026-11-25_a/summary.md" in files and "results/2026-11-25_a/01_job/output.txt" in files
    assert "bench/queue/done/2026-11-25_a.txt" in files and "bench/queue/pending/2026-11-25_a.txt" not in files
    assert "results/2026-11-25_a/PR.md" in files
    assert (co / "results/.published/2026-11-25_a/summary.md").exists() and not (co / "results/2026-11-25_a").exists()
    assert "pull/new/results/2026-11-25_a" in p.stdout
    p2 = run(co, env)                                   # already run: skipped, nothing pushed again
    assert p2.returncode == 0 and "skip 2026-11-25_a" in p2.stdout


def test_dry_run_publishes_nothing(tmp_path):
    origin, co, env = setup(tmp_path)
    p = run(co, env, "--dry-run")
    assert p.returncode == 0 and "dry 2026-11-25_a" in p.stdout
    assert "results/2026-11-25_a" not in git(origin, "branch", "--list")


def test_local_changes_stop_it(tmp_path):
    origin, co, env = setup(tmp_path)
    (co / "bench/r5_run.sh").write_text((co / "bench/r5_run.sh").read_text() + "\n# edit\n")
    p = run(co, env)
    assert p.returncode == 2 and "local changes" in p.stderr


def test_no_push_access_stops_before_running(tmp_path):
    origin, co, env = setup(tmp_path)
    git(co, "remote", "set-url", "--push", "origin", str(tmp_path / "missing.git"))
    p = run(co, env)
    assert p.returncode == 2 and "cannot push" in p.stderr
    assert not (co / "results").exists()                # nothing ran
    p = run(co, env, "--dry-run")                        # the dry run reports it too
    assert p.returncode == 2 and "cannot push" in p.stderr


def test_ran_but_unpublished_is_published_without_running_again(tmp_path):
    origin, co, env = setup(tmp_path)
    (co / "results/2026-11-25_a").mkdir(parents=True)    # a night's results whose push failed
    (co / "results/2026-11-25_a/summary.md").write_text("| job | from the night |\n")
    p = run(co, env, "--dry-run")
    assert p.returncode == 0 and "publish only" in p.stdout and "dry 2026-11-25_a" not in p.stdout
    p = run(co, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "running" not in p.stdout                     # the stub would have overwritten the summary
    assert git(origin, "show", "results/2026-11-25_a:results/2026-11-25_a/summary.md") == "| job | from the night |"
    assert (co / "results/.published/2026-11-25_a/summary.md").exists()
