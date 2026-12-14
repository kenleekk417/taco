"""src/gpu/layer_graphs.py on a toy DeepSeek-shaped model on the CPU: a stand-in graph reruns the
captured part into the captured output tensors, as a CUDA graph replay does. Checks that decoding
through the graphs gives the same outputs, KV cache and token counts as plain decoding, that the
MoE still runs eagerly every step, and that a new cache or a failed capture is handled."""
import contextlib
import copy

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from src.gpu.layer_graphs import LayerGraphs  # noqa: E402

D, T = 8, 16


class Cache:
    def __init__(self, n):
        self.key_cache = [torch.zeros(T, D) for _ in range(n)]
        self.past_tokens = [0] * n

    def update(self, k, idx, cpos):
        self.past_tokens[idx] += cpos.numel()
        self.key_cache[idx][cpos.long()] = k.reshape(-1, D)
        return self.key_cache[idx]


class Attn(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.idx, self.q, self.k = idx, nn.Linear(D, D), nn.Linear(D, D)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None):
        kv = past_key_value.update(self.k(hidden_states), self.idx, cache_position)
        seen = (torch.arange(T) <= position_ids.reshape(-1)[-1]).float().unsqueeze(1)
        scores = (kv * seen) @ self.q(hidden_states).reshape(-1, D).T            # T x q
        out = (scores.softmax(0).T @ (kv * seen)).reshape(hidden_states.shape)
        return out, None, past_key_value


class ToyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin, self.calls = nn.Linear(D, D), 0

    def forward(self, x):
        self.calls += 1
        return self.lin(x).tanh()


class ToyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D, D)

    def forward(self, x):
        return self.lin(x).relu()


class Layer(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = nn.LayerNorm(D), nn.LayerNorm(D)
        self.self_attn = Attn(idx)
        self.mlp = ToyMLP() if idx == 0 else ToyMoE()

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, **kwargs):
        residual = hidden_states
        h, _, pkv = self.self_attn(hidden_states=self.input_layernorm(hidden_states),
                                   attention_mask=attention_mask, position_ids=position_ids,
                                   past_key_value=past_key_value, output_attentions=output_attentions,
                                   use_cache=use_cache, cache_position=cache_position)
        h = residual + h
        h = h + self.mlp(self.post_attention_layernorm(h))
        return (h, pkv) if use_cache else (h,)


class Toy(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Layer(i) for i in range(n)])

    def forward(self, h, pos, cache, mask=None):
        for layer in self.model.layers:
            h = layer(h, attention_mask=mask, position_ids=pos.unsqueeze(0), past_key_value=cache,
                      use_cache=True, cache_position=pos)[0]
        return h


class FakeGraph:
    """Replay = rerun the captured part and copy into the captured outputs (what a CUDA graph does)."""
    def record(self, fn, out, cache):
        self.fn, self.out, self.cache = fn, out, cache

    def replay(self):
        saved = list(self.cache.past_tokens)      # a real replay runs no Python: update() counts nothing
        for buf, new in zip(self.out, self.fn()):
            buf.copy_(new)
        self.cache.past_tokens[:] = saved


def run(model, cache, steps, mask=False):
    torch.manual_seed(1)
    outs = []
    with torch.no_grad():
        outs.append(model(torch.randn(1, 4, D), torch.arange(4, dtype=torch.int32), cache))   # prefill
        for s in range(steps):
            pos = torch.tensor([4 + s], dtype=torch.int32)
            m = torch.full((1, 1, 1, T), float(s)) if mask else None
            outs.append(model(torch.randn(1, 1, D), pos, cache, m))
    return outs


def pair(n=3):
    torch.manual_seed(0)
    plain = Toy(n)
    graphed = copy.deepcopy(plain)
    lg = LayerGraphs(graphed, new_graph=FakeGraph, capture=lambda g: contextlib.nullcontext())
    return plain, graphed, lg


def test_same_outputs_cache_and_counts():
    plain, graphed, lg = pair()
    c1, c2 = Cache(3), Cache(3)
    a, b = run(plain, c1, 5, mask=True), run(graphed, c2, 5, mask=True)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6)
    for k1, k2 in zip(c1.key_cache, c2.key_cache):
        assert torch.allclose(k1, k2, atol=1e-6)
    assert c1.past_tokens == c2.past_tokens == [9, 9, 9]
    summ = lg.stats.summary()
    assert summ.pop("graph_capture_s") >= 0
    assert summ == dict(graph_replays=3 * 4, graph_eager=3, graph_captures=3, graph_failures=0)
    # the MoE layers ran eagerly at every step (prefill + 5 decode steps)
    assert [l.mlp.calls for l in graphed.model.layers[1:]] == [6, 6]


def test_new_cache_recaptures():
    plain, graphed, lg = pair()
    run(graphed, Cache(3), 3)
    lg.stats.reset()
    c1, c2 = Cache(3), Cache(3)
    a, b = run(plain, c1, 3), run(graphed, c2, 3)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
    assert lg.stats.captures == 3 and lg.stats.replays == 6 and c2.past_tokens == c1.past_tokens


def test_failed_capture_stays_eager():
    plain, graphed, lg = pair()

    def boom(g):
        raise RuntimeError("operation not permitted when stream is capturing")

    for layer in lg.layers:
        layer.capture = boom
    c1, c2 = Cache(3), Cache(3)
    a, b = run(plain, c1, 4), run(graphed, c2, 4)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
    assert c1.past_tokens == c2.past_tokens
    assert lg.stats.replays == 0 and lg.stats.eager == 12 and len(lg.stats.failures) == 3


def test_undo():
    _, graphed, lg = pair()
    lg.undo()
    assert all("forward" not in vars(l) for l in graphed.model.layers)
    run(graphed, Cache(3), 2)
    assert lg.stats.replays == 0
