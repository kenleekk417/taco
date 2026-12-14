"""Driver + engine + the real HybrimoeGpuSide, ahead of the scheduler (R2; the GPU counterpart of
tests/test_integration_cpu.py). Needs a GPU and HybriMoE; no model is loaded.

What is real: R3's Driver and Engine (src/driver), HybrimoeGpuSide on a small real KExpertsCache
(tests/test_gpu_side.make_real), tools started with MockCpuSide.
What is scripted:
- the scheduler does the GPU half of `tool_aware`: at tool_start it offloads the session's KV and
  grows the expert cache, at tool_end it shrinks the cache and prefetches the KV;
- the model is R3's FakeBackend, but its KV is real GPU tensors in the layout of HybriMoE's
  StaticCache (position p of every layer holds the token id at p), so the GpuSide really moves it
  and the backend notices a KV that is missing or wrong when the next turn starts.

When the real scheduler lands, swap `GpuHalfOfToolAware` for it; the same checks should pass.
"""
import json
import sys

import pytest

pytest.importorskip("src.driver.engine")  # R3's driver and engine (PR #43)
from src.driver.driver import Driver, valid_order  # noqa: E402
from src.driver.engine import Engine, EngineConfig  # noqa: E402
from src.driver.trace import parse_trace  # noqa: E402
from src.interfaces import MockCpuSide, Scheduler  # noqa: E402
from tests.test_engine import FakeBackend  # noqa: E402
from tests.test_gpu_side import make_real  # noqa: E402

PY = f'"{sys.executable}"'
LAYERS, PAGE, WIDTH, EXTRA = 3, 64, 8, 2
KV_EVENTS = ["kv_offload_start", "kv_offload_done", "kv_prefetch_start", "kv_prefetch_done"]


class GpuKV:
    """The parts of HybriMoE's StaticCache that HybrimoeGpuSide uses, with real GPU tensors."""
    is_MLA = True

    def __init__(self, torch, max_len):
        self.torch, self.page_size = torch, PAGE
        self.max_pages = -(-max_len // PAGE)
        self.max_cache_len = self.max_pages * PAGE
        self.key_cache = [torch.zeros((self.max_pages, PAGE, 1, WIDTH), dtype=torch.bfloat16, device="cuda")
                          for _ in range(LAYERS)]
        self.value_cache = [None] * LAYERS
        self.past_tokens = [0] * LAYERS

    def write(self, start, ids):
        assert all(0 <= i < 250 for i in ids), "token ids must stay exact in bfloat16"
        for layer, k in enumerate(self.key_cache):  # fails here if the KV is not on the GPU
            k.view(-1, WIDTH)[start:start + len(ids)] = self.torch.tensor(ids, device="cuda")[:, None] + layer
        self.past_tokens = [start + len(ids)] * LAYERS  # the real engine sets the true length too

    def read(self, n):
        rows = [[int(v) - layer for v in k.view(-1, WIDTH)[:n, 0].tolist()] for layer, k in enumerate(self.key_cache)]
        assert all(r == rows[0] for r in rows), "the layers of the KV disagree"
        return rows[0]


class KvBackend(FakeBackend):
    """R3's fake model with a KV that lives on the GPU."""

    def __init__(self, torch, **kw):
        super().__init__(**kw)
        self.torch = torch

    def new_cache(self, max_len):
        return GpuKV(self.torch, max_len)

    def reset_cache(self, cache):
        for k in cache.key_cache:
            k.zero_()
        cache.past_tokens = [0] * LAYERS

    def generate(self, cache, new_ids, start, max_new_tokens, history):
        assert cache.read(start) == history[:start], "the KV on the GPU does not match the history"
        assert history[start:] == list(new_ids), "prefill is not the rest of the history"
        self.prefills.append(len(new_ids))
        words = [self._word(f"w{(sum(history) * 7 + i) % 97}") for i in range(min(self.reply_len, max_new_tokens))]
        gen = words + [self.end_of_turn_id]
        cache.write(start, (history + gen[:-1])[start:])  # the last token has no KV yet
        return gen


class GpuHalfOfToolAware(Scheduler):
    """While a session's tool runs: its KV off the GPU, EXTRA more slots in the expert cache."""

    def __init__(self, gpu, log):
        self.gpu, self.log = gpu, log
        self.base = gpu.get_gpu_status().cache_slots
        self.in_turn, self.handles = set(), []

    def on_turn_start(self, session_id):
        self.in_turn.add(session_id)

    def on_turn_end(self, session_id):
        self.in_turn.discard(session_id)

    def on_tool_start(self, session_id, tool_name, est_seconds):
        assert session_id not in self.in_turn  # never offload a session that is being decoded
        self.handles += [self.gpu.offload_kv(session_id), self.gpu.resize_expert_cache(self.base + EXTRA)]
        self.log.emit("sched", "decision", session=session_id, value=self.base + EXTRA, unit="slots")
        return None

    def on_tool_end(self, session_id, exit_code):
        self.handles += [self.gpu.resize_expert_cache(self.base), self.gpu.prefetch_kv(session_id)]


def make_trace():
    return parse_trace({"session": "unit", "turns": [
        {"user": "First question for the model.",
         "tool": {"cmd": f'{PY} -c "print(1)"', "cwd": ".", "est_seconds": 0.1}},
        {"user": None,
         "tool": {"cmd": f'{PY} -c "import sys; sys.exit(3)"', "cwd": ".", "est_seconds": 0.1}},
        {"user": "Last question, no tool after it.", "tool": None},
    ]})


def run(tmp_path, tool_aware, sessions=2):
    """Replay the trace as `sessions` sessions. Returns everything the checks look at."""
    torch, side, cache, out = make_real(tool_aware=tool_aware, overlap_copies=True)
    engine = Engine(KvBackend(torch), EngineConfig(max_seq_len=256, max_new_tokens=16))
    engine.gpu = side  # after the model exists, before the first session: the order that works
    sched = GpuHalfOfToolAware(side, side.log)
    driver = Driver(engine, sched, MockCpuSide(side.log), side.log, repo_root=tmp_path, tool_timeout_s=30)
    results = driver.run([make_trace()] * sessions)
    for h in sched.handles:
        h.wait(timeout=60)
    errors = ["not done after 60 s" if not h.done() else repr(h.error())
              for h in sched.handles if not h.done() or h.error() is not None]
    if side._worker is not None:
        # end_session queues one more job per session (it frees the pinned buffer) and nobody holds
        # its Handle. Wait for the worker to be idle before reading pending_copies: on R5's server
        # the last of these jobs was still queued here (run 2026-11-25_r1, 01_pytest).
        side._worker.submit(lambda: None).wait(timeout=60)
    status = side.get_gpu_status()
    problems = side._pool.problems() if side._pool is not None else []
    left = dict(side._sessions)
    side.close()
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    return dict(results=results, events=events, errors=errors, status=status, problems=problems,
                left=left, base=sched.base, stats=engine.stats)


def names(events, src=None, session=None, only=None):
    return [e["event"] for e in events if (src is None or e["src"] == src)
            and (session is None or e.get("session") == session) and (only is None or e["event"] in only)]


def test_tool_aware_gpu_through_driver_and_engine(tmp_path):
    r = run(tmp_path, tool_aware=True)
    ev, base = r["events"], r["base"]
    assert r["errors"] == []
    # every session ran to the end: the fake model checked its KV at the start of every turn, so
    # the KV was back, complete and unchanged, after each of the two tool windows
    assert [[t.exit_code for t in s.tools] for s in r["results"]] == [[0, 3], [0, 3]]
    assert all(len(s.messages) == 6 for s in r["results"])
    signature = [(e["src"], e["event"], e.get("session"), e.get("value")) for e in ev]
    for sid in (0, 1):
        assert valid_order(signature, sid)
        # one offload and one prefetch per tool, in this order, and data really moved
        assert names(ev, "gpu", sid, KV_EVENTS) == KV_EVENTS * 2
        moved = [e["value"] for e in ev if e.get("session") == sid and e["event"] in ("kv_offload_done", "kv_prefetch_done")]
        assert all(v > 0 for v in moved)
        # each offload starts after its tool_start, and each prefetch is done before the next
        # turn ends (the engine waits for it inside generate)
        pos = {name: [i for i, e in enumerate(ev) if e.get("session") == sid and e["event"] == name]
               for name in ("tool_start", "turn_end", "kv_offload_start", "kv_prefetch_done")}
        for k in range(2):
            assert pos["tool_start"][k] < pos["kv_offload_start"][k]
            assert pos["kv_prefetch_done"][k] < pos["turn_end"][k + 1]
    # the cache grew in every tool window and is back at its size, with every slot intact.
    # Strict alternation holds only because Driver.run runs the sessions one after another: with
    # parallel sessions (#57) two tool windows can overlap, and this line has to become "never
    # below base, back at base at the end" when the real scheduler replaces GpuHalfOfToolAware.
    assert [e["value"] for e in ev if e["event"] == "cache_resize_done"] == [base + EXTRA, base] * 4
    assert r["status"].cache_slots == base and r["status"].pending_copies == 0
    assert r["problems"] == []
    assert r["left"] == {}  # end_session released both sessions
    assert "gpu_error" not in names(ev)
    assert len(r["stats"]) == 6 and all(s.wait_kv_s >= 0 for s in r["stats"])


def test_flag_off_same_replies_and_nothing_moves(tmp_path):
    on, off = run(tmp_path, tool_aware=True), run(tmp_path, tool_aware=False)
    assert [s.messages for s in off["results"]] == [s.messages for s in on["results"]]
    ev = off["events"]
    assert off["errors"] == [] and names(ev, "gpu", 0, KV_EVENTS) == KV_EVENTS * 2  # still logged
    assert all(e["value"] == 0.0 for e in ev if e["event"] in ("kv_offload_done", "kv_prefetch_done"))
    assert all(e["value"] == off["base"] for e in ev if e["event"] == "cache_resize_done")
    assert off["status"].cache_slots == off["base"]


def test_same_trace_twice_same_events(tmp_path):
    a, b = run(tmp_path, tool_aware=True), run(tmp_path, tool_aware=True)
    # the GPU jobs run on their own thread, so compare each source's sequence, not the interleaving
    for src in ("driver", "gpu", "sched"):
        skip = ("gpu_status",)
        seq = [[(e["event"], e.get("session"), e.get("value")) for e in r["events"]
                if e["src"] == src and e["event"] not in skip] for r in (a, b)]
        assert seq[0] == seq[1], src
