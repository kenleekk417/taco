"""bench/cost_model.sh (issue #50 section 5) with a stand-in for the CPU kernel benchmark.

The stand-in writes bench_cpu_moe.py's CSV columns with a known cost line, so the job's loop,
file names and the fit can be checked without cpuinfer_ext.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
STUB = r'''
import argparse, csv, os
p = argparse.ArgumentParser()
p.add_argument("--ext"); p.add_argument("--cpu-infer", type=int); p.add_argument("--mode")
p.add_argument("--experts"); p.add_argument("--tokens"); p.add_argument("--iters"); p.add_argument("--warmup")
p.add_argument("--run", type=int); p.add_argument("--tag"); p.add_argument("--csv")
a = p.parse_args()
t = a.cpu_infer - 1
rows = [dict(cpu_infer=a.cpu_infer, compute_threads=t, run=a.run, tag=a.tag, host="stub", load1=0.0,
             mode="layer", experts=k, tokens=n, us_per_layer=(2.0 / t * k * n + 0.5) * 1000)
        for k in map(int, a.experts.split(",")) for n in map(int, a.tokens.split(","))]
f = open(a.csv, "a", newline="")
w = csv.DictWriter(f, fieldnames=list(rows[0]))
if f.tell() == 0:
    w.writeheader()
w.writerows(rows)
'''


def run(tmp_path, *args, **env_extra):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    job = tmp_path / "job"
    env = dict(os.environ, COST_BENCH=str(stub), PYTHON=sys.executable, JOB_DIR=str(job), MACHINE="box",
               WORK=str(tmp_path / "work"), **env_extra)
    for k in ("NUMA_NODE", "CORES", "THREADS", "RUNS", "CONDA_PREFIX"):
        env.pop(k, None) if k not in env_extra else None
    env["CONDA_PREFIX"] = "x"  # do not look for hybrimoe_env.sh
    p = subprocess.run(["bash", str(REPO / "bench/cost_model.sh"), *args], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=120)
    return p, job


def needs_cpus(n):
    have = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if have < n:
        pytest.skip(f"needs {n} CPUs")


def test_smoke_writes_csv_fit_and_facts(tmp_path):
    needs_cpus(5)
    p, job = run(tmp_path, "--smoke")
    assert p.returncode == 0, p.stdout + p.stderr
    files = sorted(x.name for x in job.iterdir())
    assert any(f.endswith("_r1_thread_scaling_box_smoke.csv") for f in files), files
    table = json.loads(next(job.glob("*_r1_cost_table_box_smoke.json")).read_text())["by_compute_threads"]
    assert sorted(table, key=int) == ["1", "4"]
    assert table["4"]["coef_ms_per_expert_token"] == pytest.approx(0.5, abs=1e-3)  # 2.0 / 4 threads
    assert table["1"]["intercept_ms"] == pytest.approx(0.5, abs=1e-3)
    facts = next(job.glob("*_r1_cost_model_box_smoke.txt")).read_text()
    assert "throttled" in facts and "(after)" in facts
    rows = list(csv.DictReader(open(next(job.glob("*.csv")))))
    assert {r["tag"].split()[0] for r in rows} == {"machine=box"}


def test_threads_and_rounds_from_the_environment(tmp_path):
    needs_cpus(4)
    p, job = run(tmp_path, THREADS="1 3", RUNS="2")
    assert p.returncode == 0, p.stdout + p.stderr
    rows = list(csv.DictReader(open(next(job.glob("*.csv")))))
    assert sorted({(r["compute_threads"], r["run"]) for r in rows}) == [("1", "0"), ("1", "1"), ("3", "0"), ("3", "1")]
    assert len(rows) == 2 * 2 * 4 * 3  # threads x rounds x experts x tokens


def test_a_second_run_does_not_overwrite(tmp_path):
    needs_cpus(5)
    run(tmp_path, "--smoke")
    p, job = run(tmp_path, "--smoke")
    assert p.returncode == 0
    assert len(list(job.glob("*_thread_scaling_box_smoke*.csv"))) == 2


def test_too_many_threads_for_the_cpu_set_stops_before_running(tmp_path):
    p, job = run(tmp_path, THREADS="1 4096")
    assert p.returncode == 2 and "do not fit" in p.stderr
    assert not list(job.glob("*.csv")) if job.exists() else True


def test_unknown_argument(tmp_path):
    p, _ = run(tmp_path, "--fast")
    assert p.returncode == 2 and "usage" in p.stderr
