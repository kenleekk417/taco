"""What a run on the measurement machine leaves behind, so it can be understood without asking
the person who started it (R1's suggestion 6 in #58; ideas from `src/scheduler/run.py` on R1's
`backup/r1-scheduler`).

- `Diagnosis`: a JSON file next to the event log: arguments, config, versions, CORES and
  CUDA_VISIBLE_DEVICES, the model file, CpuStatus and GpuStatus after setup, the last phase
  reached and, if the run failed, the traceback. Written after every phase, so a run that dies
  still says how far it got.
- `preflight()`: load once, then one thread change, one short turn, one KV offload and prefetch,
  one more turn on the moved KV; stop. Meant as the first job of a queue: a broken part shows in
  minutes instead of after the long runs.
- `append_summary()`: one CSV row per run, the config plus src/scheduler/summarize.py.
"""
from __future__ import annotations

import csv
import dataclasses
import datetime
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[2]
PREFLIGHT_SESSION = -100            # a session id the driver never uses
PREFLIGHT_PROMPT = ("This is a short check before the measurements start. Please answer in two "
                    "sentences: what does a compiler do, and why do builds use several jobs?")


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=10).stdout.strip() or "?"
    except Exception:
        return "?"


def _model_file() -> str:
    """Name and size of each .gguf in GGUF_PATH (the same value as bench's `model_file`, #48)."""
    p = os.environ.get("GGUF_PATH")
    if not p:
        return "-"
    p = Path(p)
    files = sorted(p.glob("*.gguf")) if p.is_dir() else [p]
    return ";".join(f"{f.name}:{f.stat().st_size}" for f in files if f.is_file()) or "-"


def _versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "flash_attn", "ktransformers"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = str(getattr(m, "__version__", "?"))
    return out


def _plain(x: Any) -> Any:
    if dataclasses.is_dataclass(x):
        return dataclasses.asdict(x)
    return x


class Diagnosis:
    def __init__(self, path: Optional[str], argv, cfg: dict):
        self.path = path
        self.data: Dict[str, Any] = {
            "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "commit": _commit(), "host": platform.node(), "argv": list(argv), "config": dict(cfg),
            "env": {k: os.environ.get(k) for k in ("CORES", "NUMA_NODE", "CUDA_VISIBLE_DEVICES",
                                                   "CUDA_DEVICE_ORDER", "MACHINE", "JOB_DIR")},
            "model_file": _model_file(), "phase": "start", "phases": [],
        }
        self._t0 = time.monotonic()
        self.write()

    def phase(self, name: str, **info) -> None:
        self.data["phase"] = name
        self.data["phases"].append({"phase": name, "t_s": round(time.monotonic() - self._t0, 2)})
        self.data.update({k: _plain(v) for k, v in info.items()})
        self.write()

    def failed(self, exc: BaseException) -> None:
        self.data["error"] = repr(exc)
        self.data["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.write()

    def write(self) -> None:
        self.data["versions"] = _versions()
        if not self.path:
            return
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, default=str)
        os.replace(tmp, self.path)


def preflight(engine, cpu, gpu) -> Dict[str, Any]:
    """One of each action on the real parts; returns {check: "ok" | error text}."""
    res: Dict[str, Any] = {}
    sid = PREFLIGHT_SESSION
    try:
        st = cpu.get_cpu_status()
        n = max(1, min(st.max_threads - 1, len(st.expert_cores) - 1))
        cpu.set_expert_threads(n, st.expert_cores)
        got = cpu.current_threads()
        cpu.set_expert_threads(st.max_threads, st.expert_cores)
        res["threads"] = "ok" if got in (n, st.max_threads) else f"set {n}, read {got}"
        res["threads_detail"] = {"set": n, "read": got, "restored": cpu.current_threads()}
    except Exception as e:
        res["threads"] = repr(e)
    msgs = [{"role": "user", "content": PREFLIGHT_PROMPT}]
    old = getattr(getattr(engine, "config", None), "max_new_tokens", None)
    try:
        if old is not None:
            engine.config.max_new_tokens = 16
        text, ids = engine.generate(sid, msgs)
        res["turn"] = "ok" if ids and any(ids) else f"bad tokens {ids[:8]}"
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": "Thanks. Now say the same in one sentence, please."}]
        if gpu is not None:
            if not hasattr(engine, "_sessions"):          # MockEngine registers nothing
                gpu.register_session(sid, None)
            for what in ("offload_kv", "prefetch_kv"):
                h = getattr(gpu, what)(sid)
                h.wait()
                res[what] = "ok" if h.error() is None else repr(h.error())
            _, ids = engine.generate(sid, msgs)
            res["turn_after_kv_move"] = "ok" if ids and any(ids) else f"bad tokens {ids[:8]}"
    except Exception as e:
        res["turn_error"] = repr(e)
    finally:
        if old is not None:
            engine.config.max_new_tokens = old
        try:
            engine.end_session(sid)
        except Exception:
            pass
    res["passed"] = all(v == "ok" for k, v in res.items() if not k.endswith("_detail")
                        and k not in ("passed",)) and "turn_error" not in res
    return res


def append_summary(path: str, row: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
