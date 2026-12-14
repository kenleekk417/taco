"""scripts/plot_cache_size.py (Fig. 5b, R2): the table behind the figure, and the figure when
matplotlib is installed."""
import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_cache_size as pcs  # noqa: E402

COLS = ["commit", "machine", "sweep", "value", "variant", "cpu_infer", "tool", "tokens", "decode_tok_s",
        "cpu_experts", "gpu_experts", "gpu_reserved_gib"]
#        variant    tool    slots  tokens/s of the runs    CPU experts per run
POINTS = [("static", "none", 8, [4.0, 4.2, 4.1], 20),
          ("static", "vm", 8, [3.6, 3.7, 3.69], 20),
          ("all_gpu", "none", 8, [3.9, 3.95, 3.99], 0),       # below static, runs separate
          ("all_gpu", "vm", 8, [3.5, 3.65, 3.8], 0),          # runs overlap static's
          ("static", "none", 64, [5.0, 5.0, 5.0], 10),
          ("all_gpu", "none", 64, [5.5, 5.6, 5.4], 0)]


def write(path, points=POINTS, sweep="cache_size"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for variant, tool, slots, runs, cpu in points:
            for tps in runs:
                w.writerow(dict(commit="abc1234", machine="box", sweep=sweep, value=slots, variant=variant,
                                cpu_infer=8, tool=tool, tokens=128, decode_tok_s=tps, cpu_experts=cpu,
                                gpu_experts=100 - cpu, gpu_reserved_gib=2.0 + 0.1 * slots))
    return path


def point(rows, variant, tool, slots):
    return next(p for p in pcs.summary(rows) if (p["variant"], p["tool"], p["slots"]) == (variant, tool, slots))


def test_summary_medians_slowdown_and_cpu_share(tmp_path):
    rows = pcs.load(write(tmp_path / "a.csv"))
    p = point(rows, "static", "none", 8)
    assert (p["runs"], p["tps"], p["lo"], p["hi"]) == (3, 4.1, 4.0, 4.2)
    assert p["ms"] == pytest.approx(1000 / 4.1) and p["lost"] is None
    assert p["gib"] == pytest.approx(2.8) and p["cpu_share"] == pytest.approx(20.0)
    vm = point(rows, "static", "vm", 8)
    assert vm["lost"] == pytest.approx(100 * (1 - 3.69 / 4.1))        # throughput lost, the paper's definition
    assert point(rows, "all_gpu", "vm", 8)["lost"] == pytest.approx(100 * (1 - 3.65 / 3.95))   # its own baseline
    assert point(rows, "all_gpu", "none", 64)["cpu_share"] == 0
    assert [p["variant"] for p in pcs.summary(rows)][:3] == ["static"] * 3    # static first, as in the legend


def test_compare_claims_a_difference_only_where_the_runs_do_not_overlap(tmp_path):
    rows = pcs.load(write(tmp_path / "a.csv"))
    got = {(slots, tool): (round(pct, 1), overlap) for slots, tool, pct, overlap in pcs.compare(rows)}
    assert got[(8, "none")] == (round(100 * (3.95 / 4.1 - 1), 1), False)    # 3.9-3.99 against 4.0-4.2
    assert got[(8, "vm")][1] is True                                        # 3.5-3.8 against 3.6-3.7
    assert got[(64, "none")] == (10.0, False)
    assert (64, "vm") not in got                                            # static has no such point


def test_other_sweeps_and_failed_runs_are_left_out(tmp_path):
    write(tmp_path / "cores.csv", sweep="cpu_infer")
    with pytest.raises(SystemExit):
        pcs.load(tmp_path / "cores.csv")
    rows = pcs.load(write(tmp_path / "nan.csv", [("static", "none", 8, [4.0, float("nan"), 4.2], 20)]))
    assert point(rows, "static", "none", 8)["runs"] == 2


def test_all_gpu_rows_with_cpu_experts_are_not_valid(tmp_path, capsys):
    bad = POINTS[:2] + [("all_gpu", "none", 8, [3.9, 3.95, 3.99], 1)]
    assert len(pcs.invalid(pcs.load(write(tmp_path / "bad.csv", bad)))) == 3
    assert pcs.main([str(tmp_path / "bad.csv"), "--out", str(tmp_path / "f.pdf")]) == 1
    assert "NOT VALID" in capsys.readouterr().err and not (tmp_path / "f.pdf").exists()


def test_main_prints_the_table_and_writes_the_figure(tmp_path, capsys):
    a, b = write(tmp_path / "a.csv"), write(tmp_path / "night_before.csv", POINTS[:2] + POINTS[4:5])
    out = tmp_path / "fig" / "f.pdf"
    assert pcs.main([str(a), "--check", str(b), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "a.csv: machine box, commit abc1234, cpu_infer 8, 128 tokens per run" in text
    assert "night_before.csv" in text and "all_gpu against static" in text
    assert "none    64 slots: +10.0%  separate" in text
    pytest.importorskip("matplotlib")           # without it: the table only
    assert out.stat().st_size > 1000 and out.with_suffix(".png").stat().st_size > 1000
