"""Golden test: our outputs must match unmodified HybriMoE (docs/workflow.md, section 3.1).

Set GENERATE_CMD to a command that reads prompts.jsonl on stdin and prints
outputs.jsonl (same format) on stdout, e.g. a wrapper around HybriMoE.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

GOLDEN = Path(__file__).parent / "golden"
MIN_MATCH = 0.99   # allowed only for float-order differences; see workflow 3.1
CHECK_TOKENS = 128


def _load(path: Path) -> dict:
    return {r["id"]: r["token_ids"] for r in map(json.loads, path.read_text().splitlines()) if r}


@pytest.mark.skipif(not (GOLDEN / "outputs.jsonl").exists(), reason="golden outputs not generated yet")
@pytest.mark.skipif("GENERATE_CMD" not in os.environ, reason="set GENERATE_CMD to run")
def test_outputs_match_golden():
    prompts = (GOLDEN / "prompts.jsonl").read_text()
    run = subprocess.run(os.environ["GENERATE_CMD"], shell=True, input=prompts,
                         capture_output=True, text=True, timeout=3600, check=True)
    ours = {r["id"]: r["token_ids"] for r in map(json.loads, run.stdout.splitlines()) if r}
    gold = _load(GOLDEN / "outputs.jsonl")
    assert ours.keys() == gold.keys()
    for pid, ref in gold.items():
        a, b = ours[pid][:CHECK_TOKENS], ref[:CHECK_TOKENS]
        match = sum(x == y for x, y in zip(a, b)) / max(len(b), 1)
        assert match >= MIN_MATCH, f"prompt {pid}: only {match:.1%} of tokens match"
