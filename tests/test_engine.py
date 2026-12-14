"""Engine checks with a fake model (no GPU). The fake keeps its "KV" as the list of token ids it has
seen and fails if a prefill does not continue exactly where the cache ends, so these tests check the
token bookkeeping of KV reuse. That the real StaticCache predicts like a fresh prefill is checked on a GPU
with `python -m src.driver.engine check-reuse`."""
import io
import threading
import time

import pytest

from src.driver.driver import Driver
from src.driver.engine import (ContextFull, Engine, EngineConfig, FairLock, _match, check_reuse,
                               make_model_lock)
from src.interfaces import EventLog, MockCpuSide, MockGpuSide, MockScheduler

BOS, USER, ASSISTANT, EOS = 1, 2, 3, 4


class FakeCache:
    def __init__(self, max_len):
        self.max_len, self.ids = max_len, []


class FakeBackend:
    """Template: BOS, then USER words... per user message, ASSISTANT words... EOS per reply,
    ASSISTANT at the end for the generation prompt. Words are ids >= 10."""
    end_of_turn_id = EOS

    def __init__(self, reply_len=5, stop=True, delay=0.0):
        self.reply_len, self.stop, self.delay = reply_len, stop, delay
        self.vocab, self.prefills = {}, []
        self.running, self.max_running = 0, 0
        self._m = threading.Lock()

    def _word(self, w):
        return self.vocab.setdefault(w, 10 + len(self.vocab))

    def chat_ids(self, messages, add_generation_prompt):
        ids = [BOS]
        for m in messages:
            words = [self._word(w) for w in m["content"].split()]
            ids += [USER] + words if m["role"] == "user" else [ASSISTANT] + words + [EOS]
        return ids + ([ASSISTANT] if add_generation_prompt else [])

    def new_cache(self, max_len):
        return FakeCache(max_len)

    def reset_cache(self, cache):
        cache.ids = []

    def _next(self, seq, i):
        """Next token after `seq`, the i-th of the reply: depends on everything before, like a model."""
        if self.stop and i >= self.reply_len:
            return EOS
        return self._word(f"w{(sum(seq) * 7 + len(seq)) % 97}")

    def generate(self, cache, new_ids, start, max_new_tokens, history, forced=None):
        with self._m:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        try:
            time.sleep(self.delay)
            assert cache.ids[:start] == history[:start] and len(cache.ids) >= start, "KV does not match"
            assert history[start:] == list(new_ids), "prefill is not the rest of the history"
            self.prefills.append(len(new_ids))
            seen = list(cache.ids[:start]) + list(new_ids)    # what the "KV" holds after prefill
            if forced is not None:
                return [self._next(seen + list(forced[:i]), i) for i in range(len(forced))]
            gen = []
            while len(gen) < max_new_tokens:
                gen.append(self._next(seen + gen, len(gen)))
                if gen[-1] == EOS:
                    break
            cache.ids = history + gen[:-1]          # the last token has no KV yet
            assert len(cache.ids) <= cache.max_len
            return gen
        finally:
            with self._m:
                self.running -= 1

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids if i in inv)


def converse(engine, sid, users):
    msgs, replies = [], []
    for u in users:
        msgs.append({"role": "user", "content": u})
        text, ids = engine.generate(sid, msgs)
        msgs.append({"role": "assistant", "content": text})
        replies.append(ids)
    return replies


USERS = ["fix the failing test please", "tool output: 3 tests failed", "tool output: all passed"]


def test_later_turns_prefill_only_new_tokens():
    be = FakeBackend()
    eng = Engine(be, EngineConfig(max_seq_len=512, max_new_tokens=16))
    converse(eng, 0, USERS)
    first = len(be.chat_ids([{"role": "user", "content": USERS[0]}], True))
    # turn 2: last reply token (EOS) + USER + 5 words + ASSISTANT
    assert be.prefills == [first, 1 + 1 + 5 + 1, 1 + 1 + 4 + 1]
    # cached = all ids but the last reply token: prompt + 6 reply, then + 7 new + 6 reply
    assert [s.cached_before for s in eng.stats] == [0, first + 6 - 1, first + 6 + 7 + 6 - 1]


def test_reuse_gives_same_tokens_as_prefilling_everything():
    a = converse(Engine(FakeBackend(), EngineConfig(512, 16, kv_reuse=True)), 0, USERS)
    nb = FakeBackend()
    b = converse(Engine(nb, EngineConfig(512, 16, kv_reuse=False)), 0, USERS)
    assert a == b
    assert nb.prefills[1] > nb.prefills[0]          # no reuse: whole history every turn


def test_reply_cut_by_max_new_tokens_gets_end_of_turn():
    be = FakeBackend(reply_len=8)
    eng = Engine(be, EngineConfig(512, max_new_tokens=4))    # 4 words, no EOS
    converse(eng, 0, USERS[:2])
    assert be.prefills[1] == 1 + 1 + 1 + 5 + 1     # last word, added EOS, USER, 5 words, ASSISTANT


def test_context_full():
    eng = Engine(FakeBackend(), EngineConfig(max_seq_len=20, max_new_tokens=8))
    text, _ = eng.generate(0, [{"role": "user", "content": "short"}])
    with pytest.raises(ContextFull, match="max_seq_len is 20"):
        eng.generate(0, [{"role": "user", "content": "short"}, {"role": "assistant", "content": text},
                         {"role": "user", "content": "a b c d e f g h"}])


def test_history_must_only_grow():
    eng = Engine(FakeBackend(), EngineConfig(512, 16))
    eng.generate(0, [{"role": "user", "content": "hello there"}])
    with pytest.raises(ValueError, match="changed"):
        eng.generate(0, [{"role": "user", "content": "changed"}, {"role": "assistant", "content": "?"},
                         {"role": "user", "content": "next"}])


def test_must_end_with_user():
    with pytest.raises(ValueError, match="user"):
        Engine(FakeBackend()).generate(0, [{"role": "assistant", "content": "hi"}])


def test_gpu_side_calls():
    buf = io.StringIO()
    gpu = MockGpuSide(EventLog(buf))
    eng = Engine(FakeBackend(), EngineConfig(512, 16), gpu=gpu)
    eng.generate(0, [{"role": "user", "content": "hi"}])
    assert gpu.sessions == {0}
    gpu.offload_kv(0)                                 # a tool runs
    msgs = eng._sessions[0].messages + [{"role": "user", "content": "tool done"}]
    eng.generate(0, msgs)
    assert 0 not in gpu.offloaded                     # prefetched before the turn
    assert "kv_prefetch_done" in buf.getvalue()
    eng.end_session(0)
    assert gpu.sessions == set() and eng.sessions() == []


def test_prefetch_error_stops_the_turn():
    class Failed:
        def done(self): return True
        def wait(self, timeout=None): return None
        def error(self): return OSError("copy failed")

    gpu = MockGpuSide(EventLog(io.StringIO()))
    gpu.prefetch_kv = lambda sid: Failed()
    with pytest.raises(RuntimeError, match="prefetch_kv"):
        Engine(FakeBackend(), gpu=gpu).generate(0, [{"role": "user", "content": "hi"}])


def test_one_session_on_the_model_at_a_time():
    be = FakeBackend(delay=0.05)
    eng = Engine(be, EngineConfig(512, 16))
    threads = [threading.Thread(target=converse, args=(eng, sid, USERS[:2])) for sid in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert be.max_running == 1 and len(be.prefills) == 8


def test_driver_with_engine_frees_sessions(tmp_path):
    from tests.test_driver import make_trace
    buf = io.StringIO()
    log = EventLog(buf)
    eng = Engine(FakeBackend(), EngineConfig(4096, 16))
    res = Driver(eng, MockScheduler(log), MockCpuSide(log), log, repo_root=tmp_path).run([make_trace()])[0]
    assert [t.exit_code for t in res.tools] == [0, 3]
    assert eng.sessions() == [] and len(eng.stats) == 3


PROMPTS = [("p1", [{"role": "user", "content": "fix the failing test please"}]),
           ("p2", [{"role": "user", "content": "build the project and report warnings"}])]


class LossyBackend(FakeBackend):
    """A bookkeeping bug: the cache loses the reply's second-to-last token, so a reused KV no longer
    matches the history (the real StaticCache would not notice; here the asserts are skipped)."""

    def generate(self, cache, new_ids, start, max_new_tokens, history, forced=None):
        seen = list(cache.ids[:start]) + list(new_ids)
        if forced is not None:
            return [self._next(seen + list(forced[:i]), i) for i in range(len(forced))]
        gen = []
        while len(gen) < max_new_tokens:
            gen.append(self._next(seen + gen, len(gen)))
            if gen[-1] == EOS:
                break
        cache.ids = history + gen[:-2] + [0]           # wrong token where the KV should be
        return gen


def test_check_reuse_passes_with_correct_bookkeeping():
    rows = check_reuse(Engine(FakeBackend(reply_len=6), EngineConfig(512, 16)), PROMPTS)
    assert [r["teacher_forced_match"] for r in rows] == [1.0, 1.0]
    assert all(r["turn2_prefill_tokens"]["reuse"] < r["turn2_prefill_tokens"]["fresh"] for r in rows)
    assert all(r["turn2_tokens"] == 7 for r in rows)


def test_check_reuse_catches_a_lost_kv_token():
    rows = check_reuse(Engine(LossyBackend(reply_len=6), EngineConfig(512, 16)), PROMPTS)
    assert max(r["teacher_forced_match"] for r in rows) < 0.5


def test_match_counts_length_difference():
    assert _match([1, 2, 3, 4], [1, 2]) == 0.5
    assert _match([1, 2], [1, 2, 3, 4]) == 0.5
    assert _match([], []) == 0.0


# --- --lock_order fifo (#174 X5) ----------------------------------------------------------------

def _wait_until(cond, timeout=5.0):
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise AssertionError("timed out")
        time.sleep(0.002)


def test_fair_lock_hands_out_in_arrival_order():
    lock, order = FairLock(), []

    def worker(i):
        with lock:
            order.append(i)

    lock.acquire()                                   # the holder: everyone below has to wait
    threads = []
    for i in range(6):                               # each starts only once the previous one waits
        t = threading.Thread(target=worker, args=(i,))
        t.start()
        threads.append(t)
        _wait_until(lambda: lock.waiting() == i + 1)
    lock.release()
    for t in threads:
        t.join(timeout=5)
    assert order == list(range(6))
    assert lock.waiting() == 0


def test_fair_lock_rejects_release_when_unlocked():
    lock = FairLock()
    with pytest.raises(RuntimeError):
        lock.release()
    with lock:
        pass
    with pytest.raises(RuntimeError):
        lock.release()


def test_model_lock_choice():
    assert isinstance(make_model_lock("fifo"), FairLock)
    assert not isinstance(make_model_lock("os"), FairLock)       # threading.Lock, as before
    with pytest.raises(ValueError):
        make_model_lock("random")
    assert Engine(FakeBackend(), EngineConfig(512, 16))._lock.__class__ is not FairLock


def test_fifo_engine_one_session_at_a_time():
    be = FakeBackend(delay=0.05)
    eng = Engine(be, EngineConfig(512, 16, lock_order="fifo"))
    assert isinstance(eng._lock, FairLock)
    threads = [threading.Thread(target=converse, args=(eng, sid, USERS[:2])) for sid in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert be.max_running == 1 and len(be.prefills) == 8
    assert all(s.lock_wait_s >= 0 for s in eng.stats)
