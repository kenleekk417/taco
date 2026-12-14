"""bench/tool_under_decode.py (R3): the decode loop, the tool commands and the summary. No GPU."""
import csv
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
tud = pytest.importorskip("tool_under_decode")


class FakeEngine:
    name, model_file = "fake", "-"

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def generate(self, prompt):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise ValueError("boom")
        time.sleep(0.01)
        return [1] * 9, 0.001, 0.01          # 8 decoded tokens in 10 ms


def test_decoder_counts_tokens_until_stopped():
    d = tud.Decoder(FakeEngine(), "p").start()
    time.sleep(0.1)
    d.stop()
    assert d.tokens >= 8 and d.tokens % 8 == 0
    assert d.decode_s == pytest.approx(d.tokens / 8 * 0.01)


def test_decoder_reports_a_failure_of_the_loop():
    d = tud.Decoder(FakeEngine(fail_after=1), "p").start()
    time.sleep(0.05)
    with pytest.raises(RuntimeError, match="boom"):
        d.stop()


def test_tool_commands_fill_the_build_dir_and_the_vm_work():
    cfg = {"tools": {"b": "make -C {build_dir} -j 4", "v": "{python} x.py --tool-worker vm 4 {vm_work}"}}
    out = tud.tool_commands(cfg, "/tmp/c_build", work=123)
    assert out["b"] == "make -C /tmp/c_build -j 4" and out["v"].endswith(" x.py --tool-worker vm 4 123")


def test_vm_work_is_calibrated_once(monkeypatch):
    calls = []
    monkeypatch.setattr(tud, "vm_work", lambda s: calls.append(s) or 77)
    cfg = {"vm_seconds": 30, "tools": {"a": "w {vm_work}", "b": "w {vm_work}"}}
    assert tud.tool_commands(cfg, "") == {"a": "w 77", "b": "w 77"} and calls == [30.0]


def test_tokens_of_the_call_in_progress_count():
    """A tool shorter than one generate() call still gets the tokens of that call (R4 on #133)."""
    class Slow(FakeEngine):
        def generate(self, prompt):
            time.sleep(0.3)
            return [1] * 9, 0.001, 0.3
    d = tud.Decoder(Slow(), "p").start()
    tok0 = d.tokens
    time.sleep(0.05)                                   # the "tool" ends long before the call does
    d.stop()
    assert d.tokens - tok0 == 8


def test_summary_gives_the_median_slowdown(tmp_path):
    p = tmp_path / "x.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tud.COLUMNS)
        w.writeheader()
        for r, (a, d) in enumerate([(10, 12), (11, 13), (10, 14)]):
            w.writerow(dict(round=r, placement="same", tool="build_j4", condition="alone", tool_s=a))
            w.writerow(dict(round=r, placement="same", tool="build_j4", condition="decode", tool_s=d))
    s = tud.summary(p)
    assert "| same | build_j4 | 10.00 | 13.00 | +30.0% |" in s


def test_the_config_names_fixed_work_tools():
    import yaml
    cfg = yaml.safe_load(open(REPO / "configs" / "tool_under_decode.yaml", encoding="utf-8"))
    assert set(cfg["tools"]) == {"build_j4", "build_j10", "vm4"}
    assert "{vm_work}" in cfg["tools"]["vm4"]          # stops by itself: fixed, calibrated work
    assert cfg["vm_seconds"] >= 25                     # long enough to span a whole decode call
    assert all("clean" in cfg["tools"][t] for t in ("build_j4", "build_j10"))


# ---- bench/check_tool_under_decode.py -----------------------------------------------------

chk = pytest.importorskip("check_tool_under_decode")


def _rows(rounds=2, tools=("build_j4", "vm4")):
    rows = []
    for r in range(rounds):
        for t in tools:
            for c in ("alone", "decode"):
                rows.append(dict(round=str(r), tool=t, condition=c, tool_s="10.0", tool_exit="0",
                                 decode_tokens="40" if c == "decode" else "",
                                 decode_tok_s="4.5" if c == "decode" else "",
                                 placement="same", engine="hybrimoe"))
    return rows


def test_check_passes_a_complete_file():
    assert chk.check(_rows(), rounds=2, tools=["build_j4", "vm4"]) == []


@pytest.mark.parametrize("edit, msg", [
    (lambda rs: rs[0].update(tool_exit="2"), "tool exit 2"),
    (lambda rs: rs[1].update(tool_exit="124"), "tool exit 124"),
    (lambda rs: rs[1].update(decode_tokens="0"), "no token decoded"),
    (lambda rs: rs[1].update(decode_tok_s="0.1"), "tokens/s while the tool ran"),
    (lambda rs: rs[0].update(decode_tokens="12"), "tokens decoded in an alone row"),
    (lambda rs: rs[0].update(tool_s="0.2"), "under 1.0 s"),
    (lambda rs: rs.pop(), "missing"),
    (lambda rs: rs.append(dict(rs[0])), "2 rows"),
    (lambda rs: rs[0].update(placement="apart4"), "more than one placement"),
])
def test_check_catches(edit, msg):
    rows = _rows()
    edit(rows)
    bad = chk.check(rows, rounds=2, tools=["build_j4", "vm4"])
    assert any(msg in b for b in bad), bad


def test_check_wants_every_round_and_tool():
    assert any("rounds" in b for b in chk.check(_rows(rounds=1), rounds=2))
    assert any("tools" in b for b in chk.check(_rows(), tools=["build_j4", "build_j10", "vm4"]))
    assert chk.check([]) == ["no rows"]


def test_check_cli_exit_codes(tmp_path):
    p = tmp_path / "x.csv"
    rows = _rows()
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tud.COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    assert chk.main([str(p), "--rounds", "2", "--tools", "build_j4,vm4"]) == 0
    rows[0]["tool_exit"] = "1"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tud.COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    assert chk.main([str(p)]) == 1
