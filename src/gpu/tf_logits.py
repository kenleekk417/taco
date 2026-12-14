"""Teacher-forced logit check for the whole-step CUDA graph (R3, after the token check of #187).

    python -m src.driver.engine tf-logits --experts cpu --full_graph --max_seq_len 2048 \
        < tests/golden/prompts.jsonl > $JOB_DIR/tf_logits.jsonl

Why logits and not tokens. The token check (results/2026-12-05_r9_r3_token_check) compared greedy
outputs: graph against eager all-CPU matched 11.7-100% per prompt, and turn 2 of the interleaved run
down to 1.0%. Greedy outputs cannot tell a bug from rounding: once one token differs, every later
token follows a different text, and a turn 2 starts from a different turn 1. The same check found
HSS against all-CPU at 4.7% and the golden file against HSS (same code, this server) at 3.1%, which
nobody calls a bug. Here every run is fed the same tokens (the eager run's own), so a difference
cannot grow, and each position's logits are compared directly.

Per prompt, all in one process with the same weights. Turn 1 (the prompt), then turn 2 (FOLLOW_UP)
of every prompt after all turn 1s, so each session's graph is replayed after the other sessions'
graphs ran, as in the driver:
- eager:  every routed expert on the CPU, no graph, greedy. Its tokens R and logits are the reference.
- eager2: the same, fed R on a fresh cache. Run-to-run noise of eager decoding (the floor).
- graph:  --full_graph, fed R. The check.
- hss:    HybriMoE's own CPU/GPU split, no graph, fed R. What changes when only the placement
          changes: the variation the paper's baseline already has (Marlin on the GPU vs Q4_K on the CPU).

One JSON line per (prompt, turn, run) on stdout; a table on stderr. A rounding difference gives a
top-1 agreement near 100%, a small KL divergence of the same order as `hss`, and disagreements
only where the reference's top two logits are nearly tied (small `flip_margin_max` against
`margin_median`). A real error (wrong KV address, a stale input buffer, another session's state)
gives low agreement and a large KL at many positions, typically from one position on.
"""
from __future__ import annotations

import json
import sys
from typing import Callable, Dict, List, Optional


def compare(ref: list, test: list) -> Dict[str, object]:
    """Compare two lists of 1-D logit tensors (one per position). Pure torch, CPU."""
    import torch
    n = min(len(ref), len(test))
    if n == 0:
        return {"positions": 0}
    R = torch.stack(ref[:n]).double()
    T = torch.stack(test[:n]).double()
    d = (T - R).abs()
    lr, lt = torch.log_softmax(R, -1), torch.log_softmax(T, -1)
    kl = (lr.exp() * (lr - lt)).sum(-1)                      # KL(ref || test) per position
    top2 = torch.topk(R, 2, dim=-1)
    margin = top2.values[:, 0] - top2.values[:, 1]           # how close the reference's top two are
    a_ref, a_test = R.argmax(-1), T.argmax(-1)
    flip = (a_ref != a_test).nonzero().flatten().tolist()
    rel = (T - R).norm(dim=-1) / R.norm(dim=-1).clamp_min(1e-12)
    return {
        "positions": n,
        "length_mismatch": len(ref) != len(test),
        "top1_agree": round(1.0 - len(flip) / n, 6),
        "first_flip": flip[0] if flip else None,
        "flips": [{"pos": p, "ref_margin": round(float(margin[p]), 5),
                   "max_abs_diff": round(float(d[p].max()), 5)} for p in flip[:20]],
        "flip_margin_max": round(max(float(margin[p]) for p in flip), 5) if flip else None,
        "margin_median": round(float(margin.median()), 5),
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
        "max_abs_diff": round(float(d.max()), 5),
        "rel_l2_mean": float(rel.mean()),
        "bit_equal": bool(torch.equal(R, T)),
    }


def follow_up_ids(be, messages: list, reply: List[int], follow_up: str) -> Optional[List[int]]:
    """Token ids that turn 2 appends after turn 1's reply, as Engine._tokens_to_add builds them.
    None if the chat template does not extend (the turn is skipped, with a note)."""
    text = be.decode(reply)
    m1 = list(messages) + [{"role": "assistant", "content": text}]
    before = be.chat_ids(m1, add_generation_prompt=False)
    after = be.chat_ids(m1 + [{"role": "user", "content": follow_up}], add_generation_prompt=True)
    if after[:len(before)] != before:
        return None
    closing = [] if reply and reply[-1] == be.end_of_turn_id else [be.end_of_turn_id]
    return closing + after[len(before):]


def run(engine, prompts, follow_up: str, out, undo_place: Callable[[], None],
        place: Callable[[], Callable[[], None]], log=lambda m: print(m, file=sys.stderr)) -> List[dict]:
    """The check (module docstring). `undo_place()` returns to HybriMoE's split, `place()` puts every
    routed expert on the CPU again and returns its own undo."""
    be = engine.backend
    graphs = be._graphs
    if graphs is None:
        raise SystemExit("tf-logits compares eager decoding with --full_graph: give --full_graph")
    max_len, max_new = engine.config.max_seq_len, engine.config.max_new_tokens
    state = {"undo": undo_place}

    def gen(cache, new_ids, start, history, forced, graph=False, hss=False):
        be._graphs = graphs if graph else None
        if hss:
            state["undo"]()
        be.logit_sink = sink = []
        try:
            toks = be.generate(cache, new_ids, start, max_new, history, forced=forced)
        finally:
            be.logit_sink = None
            be._graphs = graphs
            if hss:
                state["undo"] = place()
        stats = {k: v for k, v in (be.last_phases or {}).items() if k.startswith("graph_")}
        return toks, sink, stats

    rows: List[dict] = []

    def emit(pid, turn, run_name, ref, test, stats=None):
        row = {"id": pid, "turn": turn, "run": run_name, **compare(ref, test)}
        if stats:
            row.update(stats)
        rows.append(row)
        out.write(json.dumps(row) + "\n")
        out.flush()

    sess = []
    for pid, messages in prompts:                  # turn 1 of every prompt
        ids = be.chat_ids(messages, add_generation_prompt=True)
        caches = {k: be.new_cache(max_len) for k in ("eager", "eager2", "graph", "hss")}
        reply, L_ref, _ = gen(caches["eager"], ids, 0, ids, None)
        _, L_e2, _ = gen(caches["eager2"], ids, 0, ids, reply)
        _, L_g, gs = gen(caches["graph"], ids, 0, ids, reply, graph=True)
        _, L_h, _ = gen(caches["hss"], ids, 0, ids, reply, hss=True)
        emit(pid, 1, "eager2", L_ref, L_e2)
        emit(pid, 1, "graph", L_ref, L_g, gs)
        emit(pid, 1, "hss", L_ref, L_h)
        sess.append((pid, messages, ids, reply, caches))
    for pid, messages, ids, reply, caches in sess:  # turn 2: graphs replayed after the others ran
        new = follow_up_ids(be, messages, reply, follow_up)
        if new is None:
            log(f"[tf-logits] {pid}: chat template does not extend, turn 2 skipped")
            continue
        start = len(ids) + len(reply) - 1          # the reply's last token has no KV yet
        feed, history = [reply[-1]] + new, ids + reply + new
        reply2, L_ref, _ = gen(caches["eager"], feed, start, history, None)
        _, L_e2, _ = gen(caches["eager2"], feed, start, history, reply2)
        _, L_g, gs = gen(caches["graph"], feed, start, history, reply2, graph=True)
        _, L_h, _ = gen(caches["hss"], feed, start, history, reply2, hss=True)
        emit(pid, 2, "eager2", L_ref, L_e2)
        emit(pid, 2, "graph", L_ref, L_g, gs)
        emit(pid, 2, "hss", L_ref, L_h)
        for c in caches.values():
            graphs.drop(c)
        caches.clear()
    summarize(rows, log)
    return rows


def summarize(rows: List[dict], log=lambda m: print(m, file=sys.stderr)) -> Dict[str, dict]:
    """Worst case per run, printed as a table; returned for the exit code."""
    out: Dict[str, dict] = {}
    for name in ("eager2", "graph", "hss"):
        rs = [r for r in rows if r["run"] == name and r.get("positions")]
        if not rs:
            continue
        flips = [r["flip_margin_max"] for r in rs if r.get("flip_margin_max") is not None]
        out[name] = {
            "rows": len(rs),
            "top1_agree_min": min(r["top1_agree"] for r in rs),
            "top1_agree_mean": sum(r["top1_agree"] for r in rs) / len(rs),
            "kl_mean": sum(r["kl_mean"] for r in rs) / len(rs),
            "kl_max": max(r["kl_max"] for r in rs),
            "flip_margin_max": max(flips) if flips else None,
            "margin_median": sorted(r["margin_median"] for r in rs)[len(rs) // 2],
            "bit_equal_rows": sum(r["bit_equal"] for r in rs),
            "graph_replays": sum(r.get("graph_replays", 0) for r in rs),
            "graph_failures": sum(r.get("graph_failures", 0) for r in rs),
        }
    log("[tf-logits] against eager all-CPU (the reference), worst over prompts and turns:")
    log(f"{'run':<7} {'rows':>4} {'top1 min':>8} {'top1 mean':>9} {'KL mean':>9} {'KL max':>9} "
        f"{'flip margin max':>15} {'margin median':>13} {'bit-equal':>9}")
    for name, s in out.items():
        fm = "-" if s["flip_margin_max"] is None else f"{s['flip_margin_max']:.4f}"
        log(f"{name:<7} {s['rows']:>4} {s['top1_agree_min']:>8.1%} {s['top1_agree_mean']:>9.2%} "
            f"{s['kl_mean']:>9.2e} {s['kl_max']:>9.2e} {fm:>15} {s['margin_median']:>13.3f} "
            f"{s['bit_equal_rows']:>9}")
    if "graph" in out:
        g = out["graph"]
        log(f"[tf-logits] graph: {g['graph_replays']} replays, {g['graph_failures']} capture failures"
            + (" -- NO REPLAYS: the graph never ran, the check means nothing" if not g["graph_replays"] else ""))
    return out
