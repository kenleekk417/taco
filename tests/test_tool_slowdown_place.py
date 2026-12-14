"""bench/tool_slowdown.py --experts: every decode expert of a step on one side. No GPU."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "tool_slowdown", Path(__file__).resolve().parents[1] / "bench" / "tool_slowdown.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)


def test_place_all():
    order = [3, 1, 4]
    assert ts.place_all("gpu", [3, 1], [4], order) == ([], [3, 1, 4], order)
    assert ts.place_all("cpu", [3, 1], [4], order) == ([3, 1, 4], [], order)
    assert ts.place_all("cpu", [], [], order) == ([], [], order)


def test_columns_have_the_new_fields():
    assert ts.COLUMNS[-16:-9] == ["experts", "decode_cpu", "layer_graphs", "graph_replays", "graph_eager",
                               "graph_failures", "graph_capture_s"]


def test_phase_columns_follow_decode_phases():
    from src.gpu.decode_phases import ALL
    assert tuple(ts.PH_COLS) == ALL
    assert ts.COLUMNS[-9:] == [f"ph_{k}" for k in ALL] + ["ph_layer_p50", "ph_cw_p99"]
