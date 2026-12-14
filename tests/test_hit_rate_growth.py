"""The summary maths of src/gpu/hit_rate_growth.py (R2). No GPU needed."""
import math

from src.gpu.hit_rate_growth import phase_rates, phase_sizes, rate


def test_rate():
    assert rate(3, 6) == 0.5
    assert math.isnan(rate(0, 0))  # no decode step: not 0%


def test_phase_rates_pool_the_prompts_and_split_the_second_half():
    hits, lookups, all_rate, late = phase_rates([(1, 10), (2, 10), (9, 10), (8, 10)])
    assert (hits, lookups, all_rate) == (20, 40, 0.5)
    assert late == 17 / 20  # the last two prompts


def test_phase_rates_with_an_odd_count_and_with_nothing():
    assert phase_rates([(0, 10), (5, 10), (10, 10)])[3] == 15 / 20  # later prompts: the larger part
    one = phase_rates([(4, 8)])
    assert (one[2], one[3]) == (0.5, 0.5)
    hits, lookups, all_rate, late = phase_rates([])
    assert (hits, lookups) == (0, 0) and math.isnan(all_rate) and math.isnan(late)


def test_phase_sizes_repeat_everything_after_the_first():
    assert phase_sizes([16, 32, 16], 1) == [16, 32, 16]
    assert phase_sizes([16, 32, 16], 3) == [16, 32, 16, 32, 16, 32, 16]
    assert phase_sizes([8], 5) == [8]
