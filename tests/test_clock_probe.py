"""R1, #174 X0: parsing in bench/clock_probe.py (the probe itself only runs on R5's server)."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "clock_probe", os.path.join(os.path.dirname(__file__), "..", "bench", "clock_probe.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def test_parse_list():
    assert cp.parse_list("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]
    assert cp.parse_list("9,29") == [9, 29]


def test_rate_from_yaml(tmp_path):
    y = tmp_path / "v.yaml"
    y.write_text("metrics:\n    - stressor: cpu\n      bogo-ops: 12000\n"
                 "      bogo-ops-per-second-real-time: 800.500000\n")
    assert cp.parse_rate("", str(y)) == 800.5


def test_rate_from_metrics_brief():
    raw = ("stress-ng: info:  [123] stressor       bogo ops real time  usr time  sys time   bogo ops/s   bogo ops/s\n"
           "stress-ng: info:  [123] cpu               12345     15.00     14.99      0.00       823.00       823.55\n")
    assert cp.parse_rate(raw, "") == 823.0


def test_rate_from_python_fallback():
    assert cp.parse_rate("PYSPIN 1234.5\n", "") == 1234.5
    assert cp.parse_rate("nothing here", "") is None


def test_plan_starts_alone():
    plan = cp.build_plan(9)
    assert plan[0]["name"] == "alone" and plan[0]["kind"] is None
    assert all(9 not in p["cpus"] for p in plan)
