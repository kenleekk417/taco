"""src/gpu/tf_logits.py with a fake backend (no model). Needs torch for the logit math."""
import io
import json

import pytest

torch = pytest.importorskip("torch")

from src.gpu import tf_logits  # noqa: E402

V = 8


def onehot(tok, scale=5.0, noise=0.0):
    x = torch.zeros(V)
    x[tok] = scale
    return x + noise


def test_compare_identical_and_flip():
    ref = [onehot(1), onehot(2), onehot(3)]
    same = tf_logits.compare(ref, [r.clone() for r in ref])
    assert same["bit_equal"] and same["top1_agree"] == 1.0 and same["first_flip"] is None
    near = [onehot(1), torch.tensor([0, 0, 1.0, 0.999, 0, 0, 0, 0]), onehot(3)]
    flipped = [onehot(1), torch.tensor([0, 0, 0.999, 1.0, 0, 0, 0, 0]), onehot(3)]
    r = tf_logits.compare(near, flipped)
    assert r["top1_agree"] == pytest.approx(2 / 3, abs=1e-6)
    assert r["first_flip"] == 1 and r["flip_margin_max"] == pytest.approx(0.001, abs=1e-4)
    assert r["kl_mean"] >= 0 and not r["bit_equal"]


class FakeBackend:
    """Tokens are ids; the 'model' predicts (last fed token + 1) % V, plus a perturbation per run."""
    end_of_turn_id = 7

    def __init__(self):
        self._graphs = FakeGraphs()
        self.logit_sink = None
        self.last_phases = None
        self.calls = []
        self.hss = False

    def chat_ids(self, messages, add_generation_prompt):
        ids = []
        for m in messages:
            ids += [len(m["content"]) % 5, 6]
        return ids + ([0] if add_generation_prompt else [])

    def decode(self, ids):
        return "x" * len(ids)

    def new_cache(self, max_len):
        return {"len": 0}

    def generate(self, cache, new_ids, start, max_new_tokens, history, forced=None):
        assert cache["len"] == start, (cache, start)
        self.calls.append((start, len(new_ids), forced is not None, self._graphs is not None, self.hss))
        bump = 0.01 if self._graphs is not None else (0.02 if self.hss else 0.0)
        out, last = [], new_ids[-1]
        steps = len(forced) if forced is not None else 4
        for i in range(steps):
            if i > 0:
                last = forced[i - 1] if forced is not None else out[-1]
            logits = onehot((last + 1) % V) + bump
            if self.logit_sink is not None:
                self.logit_sink.append(logits)
            out.append(int(logits.argmax()))
        cache["len"] = start + len(new_ids) + len(out) - 1
        self.last_phases = {"graph_replays": steps - 1, "graph_failures": 0} if self._graphs else {}
        return out


class FakeGraphs:
    def __init__(self):
        self.dropped = 0

    def drop(self, cache):
        self.dropped += 1


class FakeEngine:
    def __init__(self, be):
        self.backend = be
        self.config = type("C", (), {"max_seq_len": 256, "max_new_tokens": 4})()


def test_run_rows_positions_and_placement():
    be = FakeBackend()
    eng = FakeEngine(be)
    undone = []

    def undo():
        be.hss = True
        undone.append(1)

    def place():
        be.hss = False
        return undo

    buf = io.StringIO()
    prompts = [("p1", [{"role": "user", "content": "hi"}]), ("p2", [{"role": "user", "content": "hello"}])]
    rows = tf_logits.run(eng, prompts, "again", buf, undo, place, log=lambda m: None)
    assert len(rows) == 12                                  # 2 prompts x 2 turns x 3 runs
    assert [json.loads(l)["run"] for l in buf.getvalue().splitlines()][:3] == ["eager2", "graph", "hss"]
    assert all(r["top1_agree"] == 1.0 for r in rows)       # same argmax, offsets only
    assert all(r["bit_equal"] for r in rows if r["run"] == "eager2")
    assert not any(r["bit_equal"] for r in rows if r["run"] != "eager2")
    assert sum(r.get("graph_replays", 0) for r in rows if r["run"] == "graph") == 4 * 3
    assert len(undone) == 4 and be.hss is False           # HSS once per prompt and turn, then back to CPU
    assert be._graphs.dropped == 8                          # every cache of both prompts
    # turn 2 of every prompt runs after turn 1 of all of them
    turns = [c for c in be.calls if c[0] > 0]
    assert len(turns) == 8 and be.calls.index(turns[0]) == 8
