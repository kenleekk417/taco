"""src/cpu/shared_vs_partitioned.py: placements, checks and summary (no cpuinfer_ext needed)."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "cpu"))
import shared_vs_partitioned as svp  # noqa: E402


def fake_sysfs(tmp_path, node_cpus, smt_offset):
    """CPUs c and c + smt_offset are SMT siblings on one physical core (like R5: 0 and 20)."""
    for c in node_cpus:
        d = tmp_path / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "physical_package_id").write_text("0\n")
        (d / "core_id").write_text(f"{c % smt_offset}\n")
    return str(tmp_path)


R5_NODE0 = svp.parse_cores("0-9,20-29")


def test_r5_node0_split(tmp_path):
    groups = svp.physical_groups(R5_NODE0, fake_sysfs(tmp_path, R5_NODE0, 20))
    assert groups[0] == [0, 20] and len(groups) == 10
    plan, bad = svp.make_plan(groups)
    assert bad == []
    assert (plan["expert_threads"], plan["tool_workers"]) == (4, 5)
    e, t = plan["placements"]["partitioned"]
    assert svp.format_cores(e) == "0-4,20-24" and svp.format_cores(t) == "5-9,25-29"
    assert plan["placements"]["shared"] == (R5_NODE0, R5_NODE0)


def test_r5_node0_siblings(tmp_path):
    """#57 question 2: the tool on the hyperthread siblings of the expert cores."""
    plan, bad = svp.make_plan(svp.physical_groups(R5_NODE0, fake_sysfs(tmp_path, R5_NODE0, 20)))
    assert bad == [] and plan["notes"] == []
    e, t = plan["placements"]["siblings"]
    assert svp.format_cores(e) == "0-4" and svp.format_cores(t) == "20-24"
    assert plan["expert_threads"] + 1 <= len(e) and plan["tool_workers"] <= len(t)
    assert list(plan["placements"]) == ["shared", "partitioned", "siblings"]
    assert "siblings    experts on 0-4, tool on 20-24" in svp.plan_text(plan, None)


def test_siblings_left_out_without_smt_or_when_the_tool_does_not_fit(tmp_path):
    groups = [[c] for c in range(8)]                      # no SMT
    plan, bad = svp.make_plan(groups)
    assert bad == [] and "siblings" not in plan["placements"]
    assert plan["notes"] == ["siblings placement left out: no SMT siblings on every core of the expert half"]
    plan, _ = svp.make_plan(svp.physical_groups(R5_NODE0, fake_sysfs(tmp_path, R5_NODE0, 20)), tool_workers=6)
    assert "siblings" not in plan["placements"] and "6 do not fit the 5 sibling CPUs" in plan["notes"][0]


def test_devbox_quota_fits(tmp_path):
    node0 = svp.parse_cores("0-11,24-35")
    plan, bad = svp.make_plan(svp.physical_groups(node0, fake_sysfs(tmp_path, node0, 24)), quota=16)
    assert bad == [] and (plan["expert_threads"], plan["tool_workers"]) == (5, 6)  # 5 + 1 + 6 = 12 <= 16


def test_over_quota_is_refused(tmp_path):
    plan, bad = svp.make_plan(svp.physical_groups(R5_NODE0, fake_sysfs(tmp_path, R5_NODE0, 20)),
                              tool_workers=10, quota=12)
    assert any("above the cgroup CPU quota of 12" in b for b in bad)


def test_too_many_expert_threads_for_the_half(tmp_path):
    plan, bad = svp.make_plan(svp.physical_groups(R5_NODE0, fake_sysfs(tmp_path, R5_NODE0, 20)),
                              expert_threads=5)
    assert any("--expert-threads 4 or less" in b for b in bad)


def test_unknown_topology_counts_each_cpu_and_small_sets_are_refused(tmp_path):
    groups = svp.physical_groups([0, 1, 2], str(tmp_path / "none"))
    assert groups == [[0], [1], [2]]
    assert any("at least 4" in b for b in svp.make_plan(groups)[1])


def test_summary_table(tmp_path):
    p = tmp_path / "x.csv"
    rows = []
    for rnd in range(3):
        for pl, both_ms, tool_s in (("shared", 3.0 + rnd, 12.0), ("partitioned", 1.5, 9.0)):
            common = dict(machine="r5", cores="0-9,20-29", mem_nodes="0", nr_throttled=0, round=rnd,
                          placement=pl, expert_threads=4)
            rows += [dict(common, tool="cpu", condition="tool_alone", tool_s=8.0),
                     dict(common, tool="none", condition="experts_alone", layer_ms_mean=1.0, layer_ms_p99=2.0),
                     dict(common, tool="cpu", condition="both", layer_ms_mean=both_ms, layer_ms_p99=9.0,
                          tool_s=tool_s)]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=svp.COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)
    out = svp.summary(str(p))
    assert "3 round(s)" in out and "throttling events 0" in out
    assert "| cpu | shared | 4.00 (1.00) | 9.00 (2.00) | 4.00 | 12.0 (8.0) | 1.50 |" in out
    assert "| cpu | partitioned | 1.50 (1.00) | 9.00 (2.00) | 1.50 | 9.0 (8.0) | 1.12 |" in out


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux only")
def test_plan_flag_runs_without_cpuinfer_ext():
    p = subprocess.run([sys.executable, str(REPO / "src/cpu/shared_vs_partitioned.py"), "--plan"],
                       capture_output=True, text=True)
    if len(os.sched_getaffinity(0)) < 4:
        assert p.returncode == 2
    else:
        assert "partitioned" in p.stdout


def test_wrapper_rejects_unknown_arguments():
    p = subprocess.run(["bash", str(REPO / "bench/shared_vs_partitioned.sh"), "--fast"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "usage" in p.stderr


class _T:
    """Enough of a torch tensor for the benchmark setup."""
    def __getattr__(self, name):
        return lambda *a, **k: self

    def __getitem__(self, i):
        return self

    def data_ptr(self):
        return 0


class _Pool:
    def __init__(self, n):
        self.n, self.cores = n, []

    def set_cores(self, s):
        self.cores.append(s)
        return True

    def submit(self, task):
        pass

    def sync(self):
        import time
        time.sleep(0.0002)


def test_whole_run_with_stand_ins(tmp_path, monkeypatch):
    _whole_run(tmp_path, monkeypatch, smt=False)


def _whole_run(tmp_path, monkeypatch, smt):
    """The loop, the incremental CSV and the summary, with fake torch / cpuinfer_ext and a taskset
    that only drops its CPU list. The cpu tool is real (a tiny amount of work)."""
    import types
    torch = types.SimpleNamespace(manual_seed=lambda s: None, uint8=0, bfloat16=0, float32=0, int64=0,
                                  **{f: (lambda *a, **k: _T()) for f in ("randint", "randn", "zeros", "randperm", "rand", "full")})
    pools = []
    moe = types.SimpleNamespace(MOEConfig=lambda *a: None, MOE=lambda cfg: types.SimpleNamespace(forward=lambda *a: None))
    ext = types.SimpleNamespace(CPUInfer=lambda n: pools.append(_Pool(n)) or pools[-1], moe=moe)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "cpuinfer_ext", ext)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, s: None, raising=False)
    groups = (lambda cpus, sysfs=None: [[c, c + 4] for c in cpus if c < 4]) if smt else \
        (lambda cpus, sysfs=None: [[c] for c in cpus])
    monkeypatch.setattr(svp, "physical_groups", groups)
    monkeypatch.setattr(svp, "cpu_quota", lambda: None)
    monkeypatch.setattr(svp, "calibrate", lambda kind, s: 20_000)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "taskset").write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
    (bindir / "taskset").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    out = tmp_path / "x.csv"
    assert svp.main(["--csv", str(out), "--rounds", "2", "--tools", "cpu", "--alone-s", "0.2",
                     "--layers", "2", "--machine", "box"]) == 0
    rows = list(csv.DictReader(open(out)))
    if smt:   # 4 cores: 1 expert thread, 2 tool workers; siblings = experts on 0-1, tool on 4-5
        assert len(rows) == 2 * 3 * 3  # rounds x placements x conditions
        sib = next(r for r in rows if r["placement"] == "siblings" and r["condition"] == "both")
        assert (sib["expert_cores"], sib["tool_cores"], sib["tool_workers"], sib["expert_threads"]) == ("0-1", "4-5", "2", "1")
        assert pools[0].n == 2 and pools[0].cores[:3] == ["0-7", "0-1,4-5", "0-1"]
        assert int(sib["layers"]) > 0 and "| cpu | siblings |" in svp.summary(str(out))
        return
    assert len(rows) == 2 * 2 * 3  # rounds x placements x conditions
    assert {(r["placement"], r["condition"]) for r in rows} >= {("shared", "both"), ("partitioned", "both")}
    assert pools[0].n == 4 and pools[0].cores[:2] == ["0-7", "0-3"]  # 3 compute threads + 1; shared, then half
    part = next(r for r in rows if r["placement"] == "partitioned" and r["condition"] == "both")
    assert (part["expert_cores"], part["tool_cores"], part["tool_workers"], part["expert_threads"]) == ("0-3", "4-7", "4", "3")
    assert int(part["layers"]) > 0 and float(part["tool_s"]) > 0
    assert "| cpu | partitioned |" in svp.summary(str(out))


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux only")
def test_whole_run_with_siblings(tmp_path, monkeypatch):
    """With SMT (CPUs c and c + 4 on one core) the loop also runs the siblings placement."""
    _whole_run(tmp_path, monkeypatch, smt=True)
