"""src/gpu/full_graph.py with fake ktransformers classes (no GPU, no ktransformers needed)."""
import types

import pytest

torch = pytest.importorskip("torch")
from src.gpu import full_graph as fg


class FakeCpu:
    def __init__(self):
        self.calls = []

    def submit_for_one_decode(self, x, ids, w):
        self.calls.append(("submit", tuple(ids.tolist())))
        self.out = x * 2

    def sync_for_one_decode(self):
        self.calls.append(("sync",))
        return self.out


class FakeMarlin:                         # KExpertsMarlin: no submit_for_one_decode, a .cpu_experts
    def __init__(self):
        self.cpu_experts = FakeCpu()


class Score:
    def __init__(self):
        self.updates = 0

    def update_priority_scores(self, layer_idx, scores):
        self.updates += 1


class Moe:
    def __init__(self, score, gen):
        self.score, self.experts = score, types.SimpleNamespace(generate_experts=gen)
        self.config = types.SimpleNamespace(n_shared_experts=1)
        self.eager = 0

    def gate(self, h):
        self.score.update_priority_scores(1, h)
        return torch.tensor([[3, 5]]), torch.tensor([[0.5, 0.5]]), None

    def shared_experts(self, h):
        return h + 1

    def forward(self, h):
        self.gate(h)
        self.eager += 1
        return h


def test_capture_runs_every_expert_on_the_cpu_and_skips_the_scores():
    cap = {"on": False}
    fg.install(capturing=lambda: cap["on"], moe_cls=Moe, score_cls=Score)
    score, gen = Score(), FakeMarlin()
    m = Moe(score, gen)
    h = torch.ones(1, 1, 4)
    assert torch.equal(m.forward(h), h) and m.eager == 1 and score.updates == 1   # eager: unchanged
    cap["on"] = True
    y = m.forward(h)
    assert m.eager == 1 and score.updates == 1                                    # no update in a capture
    assert gen.cpu_experts.calls == [("submit", (3, 5)), ("sync",)]
    assert y.shape == h.shape and torch.equal(y, h * 2 + h + 1)                   # CPU experts + shared
    m.forward(torch.ones(1, 3, 4))                                                # prefill: eager
    assert m.eager == 2


def test_cpu_half():
    cpu = FakeCpu()
    assert fg.cpu_half(types.SimpleNamespace(generate_experts=cpu)) is cpu        # KExpertsCPU rules
    m = FakeMarlin()
    assert fg.cpu_half(types.SimpleNamespace(generate_experts=m)) is m.cpu_experts
    assert fg.cpu_half(types.SimpleNamespace(generate_experts=object())) is None
