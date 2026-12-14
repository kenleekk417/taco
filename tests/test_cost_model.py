"""No-GPU checks for the thread-aware CPU cost model (src/cpu/cost_model.py, R1, #7 / #28).

Expected values are read from cost_table.json itself, so the tests still hold after a refit.
"""
import json
from pathlib import Path

import pytest

from src.cpu.cost_model import CpuCostModel

TABLE = Path(__file__).resolve().parent.parent / "src" / "cpu" / "cost_table.json"


@pytest.fixture(scope="module")
def raw():
    return json.loads(TABLE.read_text())["by_compute_threads"]


@pytest.fixture(scope="module")
def model():
    return CpuCostModel.load(TABLE)


def _row(raw, p):
    r = raw[str(p)]
    return r["coef_ms_per_expert_token"], r["intercept_ms"]


def test_table_loads(model, raw):
    assert model.threads == sorted(int(p) for p in raw)
    assert all(c > 0 for c in model.coef)
    assert all(b >= 0 for b in model.intercept)


def test_measured_points_are_exact(model, raw):
    for p in (1, 8, 12, 24):
        coef, intercept = _row(raw, p)
        t, b = model.cpu_time(token_num=1, threads=p)
        assert t == pytest.approx(coef)
        assert b == pytest.approx(intercept)


def test_interpolates_between_8_and_12(model, raw):
    (c8, b8), (c12, b12) = _row(raw, 8), _row(raw, 12)
    t, b = model.cpu_time(token_num=1, threads=10)
    assert t == pytest.approx((c8 + c12) / 2)
    assert b == pytest.approx((b8 + b12) / 2)
    t9, _ = model.cpu_time(token_num=1, threads=9)
    assert t9 == pytest.approx(c8 * 0.75 + c12 * 0.25)


def test_clamps_outside_the_table(model, raw):
    c24, b24 = _row(raw, 24)
    assert model.cpu_time(1, 48) == pytest.approx((c24, b24))
    assert model.cpu_time(1, 1000) == pytest.approx((c24, b24))
    c1, b1 = _row(raw, 1)
    assert model.cpu_time(1, 1) == pytest.approx((c1, b1))


def test_time_scales_with_tokens_and_intercept_does_not(model):
    t1, b1 = model.cpu_time(token_num=1, threads=12)
    t16, b16 = model.cpu_time(token_num=16, threads=12)
    assert t16 == pytest.approx(16 * t1)
    assert b16 == pytest.approx(b1)


def test_more_threads_never_slower_up_to_16(model):
    times = [model.cpu_time(1, p)[0] for p in (1, 2, 4, 8, 12, 16)]
    assert times == sorted(times, reverse=True)


def test_rejects_zero_threads(model):
    with pytest.raises(ValueError):
        model.cpu_time(1, 0)


def test_empty_table_rejected():
    with pytest.raises(ValueError):
        CpuCostModel({})
