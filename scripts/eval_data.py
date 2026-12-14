#!/usr/bin/env python
"""Section 5's data (R4): the agent-trace cells and thread sweeps behind Fig. 4, 5a and 6.

Used by scripts/plot_eval.py (the figures) and by roles/R4-experiments/notes/check_eval_numbers.py
(every number in R4's part of paper/sections/evaluation.tex, checked against these files).

A cell is (night, policy, sessions, trace): one summary.csv row per repeat, three repeats on a night.
  first night (11/26):  results/2026-11-27_r2_main
  second night (11/27): results/2026-11-28_r1, and results/2026-11-28_r4_buildc for the build_c trace
  third night (11/28):  results/2026-11-29_r0_r1_cpu2 (TACO and its GPU side at cpu_infer 2), then
                        results/2026-11-29_r1 (run 4: static_cpu2 at 2 sessions; TACO with exact and
                        with no tool-time estimates; build_c with its tools replaced by sleep (wait) or
                        a memory-bandwidth stressor (mem), 2 repeats each)
  fourth night (11/29): results/2026-11-30_r0_r1_cpu2 (static_cpu2 and TACO at cpu_infer 2, 2 and 4 sessions), then
                        part D of results/2026-11-30_r1 (run 5: the same at 4 sessions with the sessions
                        arriving together (d0) or 120 s apart (d120) instead of 30 s, 2 repeats each)
  fifth night (11/30):  results/2026-11-30_r9_r3_sleep (static and TACO at 4 sessions, and static with every tool
                        replaced by a sleep of its own length (heavy_wait), at cpu_infer 8 and 2), then
                        results/2026-11-30_r9_r3x_overflow (TACO with overflow_tools=share_tools at 4 sessions,
                        cpu_infer 8 and 2), results/2026-12-01_r9_r1_est_hss (TACO at 4 sessions with exact and
                        with halved estimates, without the thread-aware split, with the server's cost table),
                        results/2026-12-01_r4_onesession and 2026-12-01_r4_ta1 (static, static_cpu2 and TACO with
                        the one-session rule at 1 session), then results/2026-12-01_r9_r4_share_cpu2 (static_cpu2,
                        TACO and TACO with share_tools at 4 sessions, all at cpu_infer 2)
A result folder that is not in the working tree yet (its results PR not merged) is read from its
results branch with git show (REFS); drop its entry once the folder is on main.
Thread sweeps, one session: results/2026-11-25_r1/14_sweep_static (first sweep, HybriMoE only) and
results/2026-11-28_r9_r1_sweep/01_sweep_both (second sweep, HybriMoE and TACO), and
results/2026-12-01_r4_sweep_cpu2/01_sweep_cpu2 (both at cpu_infer 2 only, which failed for TACO in the second
sweep). A point's runs share one process and one model load, so a night is the repeat and a point is the
median of its runs.

Statistics (5.1, #105): mean with a 95% t interval over the repeats; Welch's t-test
(scipy.stats.ttest_ind with equal_var=False); a difference is significant at p < 0.05. Needs scipy.
"""
from __future__ import annotations

import csv
import io
import math
import statistics as st
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# result folders whose results PR is not merged yet: {folder: the branch to read it from}
REFS: dict[str, str] = {}
METRICS = ["turn_s_mean", "turn_s_p50", "turn_s_p90", "session_s_mean", "wall_s", "tool_s_mean"]
# the driver's own timing (src/driver at 8fcacd7 and later, #108), where a summary.csv has it
TIMING = ["lock_wait_s_mean", "tpot_ms_mean"]
NAMES = {"turn_s_mean": "turn mean", "turn_s_p50": "turn p50", "turn_s_p90": "turn p90",
         "session_s_mean": "session", "wall_s": "wall", "tool_s_mean": "tool time"}

# queue -> (results folder, {job folder: (policy, sessions, trace[, repeats, default 3])}); "heavy" is
# build_c_heavy; "wait" and "mem" are build_c with its tools swapped (bench/make_traces.py swap-tools)
NIGHTS = {
    "run2": ("2026-11-27_r2_main", {
        "02_static_2": ("static", 2, "heavy"), "03_reactive_2": ("reactive", 2, "heavy"),
        "04_tool_aware_2": ("tool_aware", 2, "heavy"), "05_static_4": ("static", 4, "heavy"),
        "06_reactive_4": ("reactive", 4, "heavy"), "07_tool_aware_4": ("tool_aware", 4, "heavy"),
        "08_static_1": ("static", 1, "heavy"), "09_reactive_1": ("reactive", 1, "heavy"),
        "10_tool_aware_1": ("tool_aware", 1, "heavy")}),
    "run3": ("2026-11-28_r1", {
        "02_tool_aware_4": ("tool_aware", 4, "heavy"), "03_cpu_only_4": ("cpu_only", 4, "heavy"),
        "04_gpu_only_4": ("gpu_only", 4, "heavy"), "05_static_4": ("static", 4, "heavy"),
        "06_static_cpu2_4": ("static_cpu2", 4, "heavy")}),
    "buildc": ("2026-11-28_r4_buildc", {
        "01_buildc_static_2": ("static", 2, "build_c"), "02_buildc_reactive_2": ("reactive", 2, "build_c"),
        "03_buildc_tool_aware_2": ("tool_aware", 2, "build_c")}),
    "cpu2": ("2026-11-29_r0_r1_cpu2", {   # queue of R1 at 1e7dd10 (the fix in #113)
        "02_ta_cpu2_4": ("tool_aware_cpu2", 4, "heavy"), "03_static_cpu2_4": ("static_cpu2", 4, "heavy"),
        "04_gpu_only_cpu2_4": ("gpu_only_cpu2", 4, "heavy")}),
    "run4": ("2026-11-29_r1", {           # R1's run 4 at 78b3fec, same night after the cpu2 queue
        "02_static_cpu2_2": ("static_cpu2", 2, "heavy"),
        "03_est_oracle_4": ("tool_aware", 4, "heavy"),         # exact estimates: TACO as in runs 2 and 3
        "04_est_free_4": ("tool_aware_free", 4, "heavy"),      # use_estimates=false
        "05_class_wait_st": ("static", 2, "wait", 2), "06_class_wait_ta": ("tool_aware", 2, "wait", 2),
        "07_class_mem_st": ("static", 2, "mem", 2), "08_class_mem_ta": ("tool_aware", 2, "mem", 2)}),
    "cpu2b": ("2026-11-30_r0_r1_cpu2", {  # queue of R1 at 1e7dd10 (#128)
        "02_static_cpu2_4": ("static_cpu2", 4, "heavy"), "03_ta_cpu2_4": ("tool_aware_cpu2", 4, "heavy"),
        "04_static_cpu2_2": ("static_cpu2", 2, "heavy"), "05_ta_cpu2_2": ("tool_aware_cpu2", 2, "heavy")}),
    "run5d": ("2026-11-30_r1", {          # R1's run 5 (#118), part D: arrival gaps of 0 and 120 s
        "18_d0_cpu2_st": ("static_cpu2", 4, "heavy_d0", 2), "19_d0_cpu2_ta": ("tool_aware_cpu2", 4, "heavy_d0", 2),
        "20_d120_cpu2_st": ("static_cpu2", 4, "heavy_d120", 2),
        "21_d120_cpu2_ta": ("tool_aware_cpu2", 4, "heavy_d120", 2)}),
    "sleep": ("2026-11-30_r9_r3_sleep", {  # R3's queue at 8fcacd7 (#132)
        "01_sleep_4": ("static", 4, "heavy_wait"), "02_sleep_cpu2_4": ("static_cpu2", 4, "heavy_wait"),
        "03_static_4": ("static", 4, "heavy"), "04_tool_aware_4": ("tool_aware", 4, "heavy")}),
    "overflow": ("2026-11-30_r9_r3x_overflow", {   # R3's queue at bdeca78 (#134): overflow_tools=share_tools
        "01_share_4": ("share", 4, "heavy"), "02_share_cpu2_4": ("share_cpu2", 4, "heavy")}),
    "esthss": ("2026-12-01_r9_r1_est_hss", {       # R1's queue at 78b3fec (#129)
        "02_ta_ref_4": ("tool_aware", 4, "heavy"),
        "03_no_hss_4": ("tool_aware_nohss", 4, "heavy"),           # thread_aware_hss=false
        "04_est_half_4": ("tool_aware_half", 4, "heavy"),          # est_seconds times 0.5
        "05_ta_r5table_4": ("tool_aware_r5table", 4, "heavy")}),   # the server's own cost table
    "one": ("2026-12-01_r4_onesession", {          # R4's queues at 49f4c60 and, for TACO, 9480b9e (#112's rule)
        "01_static_cpu2_1": ("static_cpu2", 1, "heavy"), "02_static_1": ("static", 1, "heavy"),
        "2026-12-01_r4_ta1/01_tool_aware_1": ("tool_aware", 1, "heavy")}),
    "share": ("2026-12-01_r9_r4_share_cpu2", {     # R4's queue at bdeca78 (#141), the last of the night
        "01_static_cpu2_4": ("static_cpu2", 4, "heavy"), "02_share_cpu2_4": ("share_cpu2", 4, "heavy"),
        "03_ta_cpu2_4": ("tool_aware_cpu2", 4, "heavy")}),
}
SWEEPS = {"run1": "results/2026-11-25_r1/14_sweep_static/sweep_cores_static.csv",
          "run3": "results/2026-11-28_r9_r1_sweep/01_sweep_both/sweep_cores_both.csv",
          "cpu2": "results/2026-12-01_r4_sweep_cpu2/01_sweep_cpu2/sweep_cores_cpu2.csv"}


def job_dir(folder: str, job: str) -> str:
    """A job's folder; "folder/job" names a job of another folder of the same night."""
    return f"results/{job}" if "/" in job else f"results/{folder}/{job}"


def read(path: str) -> str:
    """A result file from the working tree, else from the results branch of its folder (REFS)."""
    p = REPO / path
    if p.exists():
        return p.read_text(encoding="utf-8")
    folder = path.split("/")[1]
    if folder not in REFS:
        raise FileNotFoundError(path)
    return subprocess.run(["git", "-C", str(REPO), "show", f"{REFS[folder]}:{path}"],
                          capture_output=True, text=True, check=True).stdout


def load_cells() -> dict:
    """(queue, policy, sessions, trace) -> {"path", "commit", "tags", "flags", "use_estimates", "stagger",
    metric: [one value per repeat]}"""
    cells = {}
    for night, (folder, jobs) in NIGHTS.items():
        for job, (policy, sessions, trace, *reps) in jobs.items():
            path = f"{job_dir(folder, job)}/summary.csv"
            rows = list(csv.DictReader(io.StringIO(read(path))))
            assert len(rows) == (reps[0] if reps else 3), (path, len(rows))
            assert {r["sessions"] for r in rows} == {str(sessions)}, path
            assert {r["policy"] for r in rows} <= {"static", "reactive", "tool_aware"}, path
            cells[(night, policy, sessions, trace)] = {
                "path": path, "commit": sorted({r["commit"] for r in rows}),
                "tags": [r["tag"] for r in rows],
                "flags": sorted({(r["tool_aware_cpu"], r["tool_aware_gpu"], r["thread_aware_hss"]) for r in rows}),
                "use_estimates": sorted({r.get("use_estimates", "-") for r in rows}),
                "stagger": sorted({float(r["stagger_s"]) for r in rows}),
                **{m: [float(r[m]) for r in rows] for m in METRICS + [t for t in TIMING if rows[0].get(t)]}}
    return cells


def load_sweeps() -> list:
    """One dict per sweep run: night, variant, tool, cpu_infer, threads (= cpu_infer - 1), tps, ms."""
    out = []
    for night, path in SWEEPS.items():
        for r in csv.DictReader(io.StringIO(read(path))):
            out.append({"night": night, "variant": r["variant"], "tool": r["tool"], "cpu_infer": r["value"],
                        "threads": int(r["compute_threads"]), "tps": float(r["decode_tok_s"]),
                        "ms": float(r["ms_per_token"]), "run": r["run"], "commit": r["commit"]})
    return out


def load_queue(night: str, policy: str, sessions: int, trace: str = "heavy") -> list:
    """The wait for the model, from a cell's event logs (one per repeat, next to its summary.csv).

    The engine holds its lock for a whole turn (src/driver/engine.py), so the model serves one turn at
    a time. In the order the turns end, a turn's service (prefill and decode) starts at
    max(its turn_start, the turn_end of the turn served before it); the time before that is its wait.
    -> one dict per repeat: "span" (first turn_start to the last driver event), "busy" (the sum of the
    services) and "turns" (session, lat, wait, svc for each turn)."""
    import json
    job = next(j for j, spec in NIGHTS[night][1].items() if spec[:3] == (policy, sessions, trace))
    folder = REPO / job_dir(NIGHTS[night][0], job)
    out = []
    for path in sorted(folder.glob("events_r*.jsonl")):
        ev = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        start, turns = {}, []
        for e in ev:
            if e["event"] == "turn_start":
                start[e["session"]] = e["t"]
            elif e["event"] == "turn_end":
                turns.append((e["session"], start.pop(e["session"]), e["t"]))
        turns.sort(key=lambda x: x[2])
        rows, prev = [], None
        for sess, a, b in turns:
            s0 = a if prev is None else max(a, prev)
            rows.append({"session": sess, "lat": b - a, "wait": s0 - a, "svc": b - s0})
            prev = b
        drv = [e["t"] for e in ev if e["src"] == "driver"]
        out.append({"span": max(drv) - min(drv), "busy": sum(r["svc"] for r in rows), "turns": rows})
    assert len(out) == len(load_cells_cache()[(night, policy, sessions, trace)]["wall_s"]), (night, policy)
    return out


_CELLS = None


def load_cells_cache() -> dict:
    global _CELLS
    if _CELLS is None:
        _CELLS = load_cells()
    return _CELLS


def ci95(v) -> tuple:
    """-> (mean, half width of the 95% t interval)"""
    from scipy import stats
    return st.mean(v), stats.t.ppf(0.975, len(v) - 1) * st.stdev(v) / math.sqrt(len(v))


def welch(a, b) -> float:
    from scipy import stats
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def comp(a, b) -> dict:
    """a against b: percent of b's mean, Welch p, and whether the two sets of repeats do not overlap."""
    return {"pct": (st.mean(a) / st.mean(b) - 1) * 100, "p": welch(a, b),
            "apart": max(a) < min(b) or min(a) > max(b)}
