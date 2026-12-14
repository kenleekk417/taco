# Golden outputs

Reference outputs from the baseline HybriMoE (before any of our scheduling changes), used by
`tests/test_golden.py`. Our changes move work between CPU and GPU but must not change what the
model generates.

The baseline is HybriMoE plus our four expert-cache and decode-attention fixes (changes 3-6 in
`third_party/hybrimoe/README.md`, fixes 1-4 in `third_party/hybrimoe/hybrimoe-expert-fixes.patch`): without
them, HybriMoE's hybrid experts give wrong answers (`scripts/setup_hybrimoe.md` item 11), so they
cannot serve as a reference.

## How they were made
Fill this in when generating them (R4):

| Item | Value |
|---|---|
| HybriMoE commit | `508a85b` (`PKU-SEC-Lab/HybriMoE`), llama.cpp `a94e6ff8`, plus the four expert fixes only (`third_party/hybrimoe/hybrimoe-expert-fixes.patch`; the same fixes are in our HybriMoE fork since its PR #4) |
| Model + quantization file | `mradermacher/DeepSeek-V2-Lite-Chat-GGUF` (revision `9ee9f1f`) `DeepSeek-V2-Lite-Chat.Q4_K_M.gguf`, sha256 `5d33e5f0…b343a4` (the team's file, `roles/README.md`) |
| Rule file | `DeepSeek-V2-Chat-gpu.yaml`, `--cache_size 16 --prefetch_size 0` |
| Decoding | greedy (temperature 0), max 128 new tokens |
| Command | `python scripts/generate_tokens.py < tests/golden/prompts.jsonl > tests/golden/outputs.jsonl` (fresh process) |
| Prompts | `prompts.jsonl`: R5's 10 prompts (issue #21, commit `fde87ba`), 36-148 tokens each after the chat template. One prompt per line: `{"id", "prompt"}` or `{"id", "messages": [...]}` (issue #21); both give the same tokens for one user turn |
| Self-match (2 runs, `scripts/compare_tokens.py`) | 100% for all 10 prompts (2 fresh processes, same GPU) |
| Golden test | `GENERATE_CMD="cat <second run>.jsonl" pytest tests/test_golden.py`: 1 passed (pytest 9.2.0). The second run is the other fresh process above, so this checks the test itself; a new run on an RTX 3090 still has to pass it |
| Machine | devbox, **RTX 3090** (GPU 4), driver 580.95.05; process pinned to NUMA node 0 (`taskset -c 0-11,24-35`, `docs/decisions.md`), `cpu_infer=10`. Pinning does not change outputs |
| Software | torch 2.4.1+cu124, triton 3.0.0, flash-attn 2.6.3, transformers 4.43.2, CUDA 12.4 (conda) |
| Date | 2026-11-17 (load 347 s per process, decode about 3-4 tokens/s; devbox load average 16 and the GPU shared with another user, so not a benchmark) |

## History
- **2026-11-15:** first version, made with the `second-state` model file.
- **2026-11-16:** regenerated with the team's `mradermacher` file, because the model file changed.
  The two files have the same tensor layout but different values, and 6 of the 10 prompts changed
  (`compare_tokens.py` old vs new: 3.1% to 64.5% match; p04-p07 unchanged).
- **2026-11-17:** regenerated with R5's prompts (issue #21), with R5's OK in PR #29. Every answer
  is readable text and none contains token id 0 (p09 stops at 120 tokens, the others at 128).

## Earlier problem: prompts under 24 tokens gave NaN
In the 11/15 and 11/16 versions, the three placeholder prompts with fewer than 24 tokens after the
chat template (22-23 tokens) output token id 0 (`!`) 128 times from the first token on, most likely
NaN logits in prefill (argmax of NaN gives id 0). R5's prompts all have 36 tokens or more, and
none does this. The cause is still unknown, so a short prompt elsewhere (for example in a trace)
may still hit it: check any output from a prompt under 24 tokens for runs of token id 0.

## Same GPU model only
Outputs depend on the GPU model. On 11/15 a run on an RTX 4090 differed from the RTX 3090 run
from the first prompt (the GPU kernels round differently). Run `tests/test_golden.py` on an RTX
3090, or make a second reference for another GPU model and record it here.

## Files
- `prompts.jsonl`: fixed prompts.
- `outputs.jsonl`: one `{"id", "token_ids": [...]}` per line from the unmodified run.

## Rules
- Never regenerate these to make a failing test pass. Regenerate only when the model,
  quantization or prompt set changes, with R5's approval, and record why in `docs/decisions.md`.
