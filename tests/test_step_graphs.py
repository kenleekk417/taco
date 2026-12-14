"""src/gpu/step_graphs.py with stand-in graphs on the CPU: a fake graph records the captured call and
replays it into the captured output tensor, as a CUDA graph replay does."""
import contextlib
import types

import pytest

torch = pytest.importorskip("torch")
from src.gpu.step_graphs import StepGraphs


class Cache:
    def __init__(self):
        self.key_cache = [torch.zeros(8)]
        self.writes = []


def make(fail=False):
    calls = {"forward": 0}
    current = {"g": None}

    def forward(emb, pos, cpos, cache):
        calls["forward"] += 1
        out = emb * 2 + cpos.float()
        if current["g"] is not None:          # being captured: remember how to recompute into `out`
            if fail:
                raise RuntimeError("operation not permitted when stream is capturing")
            current["g"].fn = lambda: (out.copy_(emb * 2 + cpos.float()), cache.writes.append(int(cpos)))
        else:
            cache.writes.append(int(cpos))
        return out

    class G:
        fn = None

        def replay(self):
            self.fn()

    @contextlib.contextmanager
    def capture(g):
        current["g"] = g
        try:
            yield
        finally:
            current["g"] = None

    return StepGraphs(forward, G, capture, lambda: None, lambda: 0.0), calls


def test_first_step_eager_then_capture_then_replay_per_session():
    sg, calls = make()
    a, b = Cache(), Cache()
    e = torch.ones(1)
    assert float(sg.step(a, e, torch.tensor([5]))) == 7.0           # eager
    assert float(sg.step(a, e, torch.tensor([6]))) == 8.0           # capture + replay
    assert float(sg.step(a, e * 3, torch.tensor([7]))) == 13.0      # replay with new inputs
    assert a.writes == [5, 6, 7]                                    # each position written once
    assert float(sg.step(b, e, torch.tensor([1]))) == 3.0           # another session: eager first
    assert float(sg.step(b, e, torch.tensor([2]))) == 4.0           # its own graph
    assert float(sg.step(a, e, torch.tensor([8]))) == 10.0          # a's graph still there
    st = sg.stats.take()
    assert (st["graph_captures"], st["graph_eager"], st["graph_replays"]) == (2, 2, 4)


def test_replaced_kv_recaptures_and_failure_turns_graphs_off():
    sg, _ = make()
    a = Cache()
    e = torch.ones(1)
    sg.step(a, e, torch.tensor([1]))
    sg.step(a, e, torch.tensor([2]))
    a.key_cache = [torch.zeros(8)]                                  # the GPU side moved the KV
    assert float(sg.step(a, e, torch.tensor([3]))) == 5.0
    assert sg.stats.take()["graph_captures"] == 2

    bad, _ = make(fail=True)
    c = Cache()
    bad.step(c, e, torch.tensor([1]))
    assert float(bad.step(c, e, torch.tensor([2]))) == 4.0          # eager after the failed capture
    assert bad.off and bad.stats.take()["graph_failures"] == 1
    assert float(bad.step(c, e, torch.tensor([3]))) == 5.0
