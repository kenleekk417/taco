"""bench/gpu_mem_probe.py: runs the driver as is and writes gpu_mem.json (memory null without a GPU)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gpu_mem_probe", REPO / "bench/gpu_mem_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_reads_slots_sessions_and_budget_from_driver_arguments():
    argv = ["t.json", "--copies", "4", "--cache_size", "16", "--set", "tool_aware_gpu=true",
            "--set", "gpu_mem_budget_mb=6300"]
    assert probe.arg(argv, "--cache_size") == "16" and probe.arg(argv, "--copies") == "4"
    assert probe.budget(argv) == 6300.0 and probe.budget(["t.json"]) is None


def test_probe_runs_the_driver_and_writes_json(tmp_path):
    trace = tmp_path / "t.json"
    trace.write_text(json.dumps({"session": "t", "turns": [{"user": "hi", "tool": None}]}))
    env = dict(os.environ, JOB_DIR=str(tmp_path))
    p = subprocess.run([sys.executable, str(REPO / "bench/gpu_mem_probe.py"), str(trace), "--engine", "mock",
                        "--log", str(tmp_path / "e.jsonl")], cwd=REPO, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    out = json.loads((tmp_path / "gpu_mem.json").read_text())
    assert out["rc"] == 0 and out["sessions"] == 1 and "[gpu_mem]" in p.stderr


def test_defaults_and_kv_follow_the_driver(tmp_path):
    """R2's #65 review: cache_size 16 and KV from --max_seq_len when not given; budget from --config."""
    assert round(probe.kv_mib(16384)) == 486 and round(probe.kv_mib(8192)) == 243
    assert probe.kv_mib(100) == probe.kv_mib(128)             # whole 64-token pages
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"gpu_mem_budget_mb": 7000}))
    assert probe.budget(["t.json", "--config", str(cfg)]) == 7000.0
    assert probe.budget(["t.json", "--config", str(cfg), "--set", "gpu_mem_budget_mb=6300"]) == 6300.0


def test_json_has_cache_default_and_kv(tmp_path):
    trace = tmp_path / "t.json"
    trace.write_text(json.dumps({"session": "t", "turns": [{"user": "hi", "tool": None}]}))
    env = dict(os.environ, JOB_DIR=str(tmp_path))
    p = subprocess.run([sys.executable, str(REPO / "bench/gpu_mem_probe.py"), str(trace), "--engine", "mock",
                        "--log", str(tmp_path / "e.jsonl")], cwd=REPO, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    out = json.loads((tmp_path / "gpu_mem.json").read_text())
    assert out["cache_size"] == 16 and out["kv_mib_per_session"] == 486
    assert "load_peak_allocated_mib" in out
