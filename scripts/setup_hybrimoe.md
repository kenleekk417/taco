# Setting up HybriMoE

Goal (issue #2): HybriMoE (`508a85b` plus the two patches in `third_party/hybrimoe/`) runs
DeepSeek-V2-Lite-Chat Q4_K_M, and anyone can repeat the setup. `scripts/setup_hybrimoe.sh` does every
step below. This file says what it does and why. "devbox" below is the team's development
workstation; the paper's numbers come from another machine (README.md, "Hardware").

## Quick start

```bash
# from the root of this repository; WORK defaults to $HOME/taco-work (30 GB or more)
bash scripts/setup_hybrimoe.sh check        # machine facts only; read them first
bash scripts/setup_hybrimoe.sh              # everything; rerunning skips finished steps
source $HOME/taco-work/hybrimoe_env.sh       # in every new shell afterwards
```

Steps, in order: `check conda env hybrimoe build model tools envfile smoke`. Any of them can be
run on its own (`bash scripts/setup_hybrimoe.sh build`). Logs go to `$HOME/taco-work/logs/`.
Only `smoke` uses a GPU, one RTX 3090 (`GPU_MODEL` changes the model; `bench/gpu.sh`): the one with
the most free memory (at least 8 GiB), unless `CUDA_VISIBLE_DEVICES` (an nvidia-smi index) is
already set. It stops if torch reports another model.

## What each step does

| Step | Does | Why |
|---|---|---|
| `check` | Saves CPU, cores, cgroup limits, memory, disk, gcc, CUDA and GPUs to `$HOME/taco-work/machine_facts.txt` | Facts for `docs/decisions.md` and the paper; shows how many cores we really get |
| `conda` | Miniforge in `$HOME/taco-work/miniforge3` | Everything stays under `$WORK` (devbox's home was about 2 GB) |
| `env` | Env `$HOME/taco-work/envs/hybrimoe`: Python 3.11, CUDA toolkit 12.4.1 (conda), torch 2.4.1+cu124, flash-attn 2.6.3 (prebuilt wheel), numpy 1.26.4. Also gcc 12 if the system gcc is newer than 13 | See "Problems found" 1, 4 and 5 |
| `hybrimoe` | Clones HybriMoE into `$HOME/taco-work/hybrimoe` at commit `508a85b`, with submodules; checks out llama.cpp `a94e6ff8`; applies the two patches in `third_party/hybrimoe/` (`HYBRIMOE_PATCHES=0` skips them) | Same code for everyone (item 9 for llama.cpp, `third_party/hybrimoe/README.md` for the patches) |
| `build` | `bash install.sh` with `TORCH_CUDA_ARCH_LIST="8.6;8.9"` (3090 + 4090) and up to 8 jobs (`NJOBS=...` to change) | Building does not need a GPU and does not query one |
| `model` | Downloads `DeepSeek-V2-Lite-Chat.Q4_K_M.gguf` (10.4 GB) from `mradermacher/DeepSeek-V2-Lite-Chat-GGUF` at a fixed revision into its own folder, checks size and sha256, caches config + tokenizer of `deepseek-ai/DeepSeek-V2-Lite-Chat` | See "Problems found" 2 |
| `tools` | Builds `stress-ng` from source if missing; configures a CPU-only llama.cpp build tree in `$HOME/taco-work/tool_build/` | Tool loads for `bench/tool_slowdown.sh` (issue #3, separate PR); not needed for the golden outputs |
| `envfile` | Writes `$HOME/taco-work/hybrimoe_env.sh` | One `source` line per shell |
| `smoke` | One prompt, 16 tokens through `scripts/generate_tokens.py` | Checks that the whole chain works |

## Running the model

```bash
source $HOME/taco-work/hybrimoe_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID      # CUDA numbers the GPUs as nvidia-smi does
export CUDA_VISIBLE_DEVICES=4            # a free RTX 3090 from nvidia-smi (devbox: 4 or 5), see 15 below
# golden outputs (issue #2): fresh process, fixed prompts, fixed order
python scripts/generate_tokens.py < tests/golden/prompts.jsonl > tests/golden/outputs.jsonl
# check that HybriMoE matches itself before trusting the golden test
python scripts/generate_tokens.py < tests/golden/prompts.jsonl > $HOME/taco-work/run2.jsonl
python scripts/compare_tokens.py tests/golden/outputs.jsonl $HOME/taco-work/run2.jsonl
GENERATE_CMD="python scripts/generate_tokens.py" pytest tests/test_golden.py
```

Interactive chat, like the HybriMoE README:
```bash
cd $HYBRIMOE_DIR
python ktransformers/local_chat.py --model_path deepseek-ai/DeepSeek-V2-Lite-Chat \
  --gguf_path $GGUF_PATH \
  --optimize_config_path ktransformers/optimize/optimize_rules/DeepSeek-V2-Chat-gpu.yaml \
  --cache_size 16 --prefetch_size 0
```
`local_chat.py` does not read input: it hard-codes the prompt `'hi'`, answers once with sampling
(`do_sample=True`) and exits. Use `scripts/generate_tokens.py` for anything reproducible.

## Problems found (11/14)

1. **CUDA 13.4 on devbox.** `/opt/cuda` is CUDA 13.4. PyTorch refuses to build an extension when
   nvcc's CUDA major version differs from its own. HybriMoE pins `transformers==4.43.2` (mid-2024),
   so we use torch 2.4.1 from the same period, which is a CUDA 12 build. So
   `export CUDA_HOME=/opt/cuda` from the old R4 guide fails. The script installs CUDA 12.4.1 into the conda env and checks that the two versions
   match.
2. **The model link is gone.** `mzwing/DeepSeek-V2-Lite-Chat-GGUF` answers HTTP 401 (deleted or
   private). The team uses `mradermacher/DeepSeek-V2-Lite-Chat-GGUF`, file
   `DeepSeek-V2-Lite-Chat.Q4_K_M.gguf` (10,364,416,768 bytes, sha256 in `roles/README.md`, revision
   `9ee9f1f`). Until 11/16 this setup used `second-state/DeepSeek-V2-Lite-Chat-GGUF` instead. That file
   has the same tensor table (names, shapes, types, offsets), but in 10 of 24 sampled 16 KB blocks
   the values differ, so it is a different quantization and gives different tokens. Golden outputs
   made before 11/16 are from that file and are replaced. Keep each model file in its own folder:
   the loader reads every `.gguf` file in `--gguf_path`.
3. **Wrong rule file in the old guide.** `DeepSeek-V2-Lite-Chat.yaml` runs every decode expert on
   the CPU (`KExpertsCPU`). It does not use HybriMoE's hybrid CPU/GPU experts, and `--cache_size`
   has no effect with it. HybriMoE's README uses `DeepSeek-V2-Chat-gpu.yaml` (`KExpertsMarlin` with
   the expert cache), which works for V2-Lite too. The README's flag is also misspelt: the real
   flag is `--optimize_config_path`, not `--optimize_rule_path`.
4. **flash-attn is required but not listed.** Without flashinfer, DeepSeek attention takes the
   Triton path, whose prefill calls `flash_attn_func` (`operators/attention.py:330`).
   `requirements-local_chat.txt` does not list flash-attn. The script installs the prebuilt 2.6.3
   wheel; building it from source on a few cores takes hours.
5. **Host compiler.** nvcc 12.4 accepts gcc up to 13. If the system gcc is newer, the script
   installs gcc 12 into the env and points CMake and nvcc at it.
6. **`nproc` says 2, but all 48 CPUs are usable.** devbox's `/etc/profile` sets
   `OMP_NUM_THREADS=2`, and `nproc` obeys it, so a login shell prints 2 (that was the 11/14 number).
   There is no cgroup or affinity limit (checked 11/15). The machine is shared, though: load about 20
   of 48, about 60 users, and every GPU was 87-100% busy. So the setup builds with at most 8 jobs,
   and the benchmarks run on NUMA node 0, where all six GPUs attach (`nvidia-smi topo -m`): its 12
   cores and their hyperthreads, as one set, `CORES=0-11,24-35 bash bench/tool_slowdown.sh` (issue
   #3, separate PR). Do not use `taskset -c 0-11` or one thread per core: other users' jobs keep
   some of those cores busy, and R1 measured one MoE layer at 7.1 ms with `taskset -c 0-11` but
   1.0 ms with `taskset -c 0-11,24-35` (PR #28, `roles/R1-cpu/notes/week1_results.md` section 5).
   "All cores" then means the 12 physical cores of node 0, not 48.
   Other users' processes still run on those cores, so expect noisy timings; run 5 rounds and
   report the spread.
7. **Greedy decoding has to be forced.** `prefill_and_generate` hard-codes `do_sample=True`
   (`util/utils.py:182-184`); `generate_tokens.py` switches it off.
8. **Golden outputs depend on order and cache size.** CPU and GPU experts compute slightly
   different numbers, and the expert cache carries over between prompts (details:
   `roles/R4-experiments/notes/golden.md`). Always run the full prompt file, in order, in a fresh
   process, with the same `--cache_size` and `--prefetch_size`.
9. **HybriMoE pins the wrong llama.cpp (found 11/15).** HybriMoE's code is KTransformers
   0.2.3post2, which builds against llama.cpp `a94e6ff8` (2024-06-17; every KTransformers tag from
   0.1.4 to 0.2.4 pins it). HybriMoE's commit `a9dc534` ("fix submoudle bug", 2025-05-09) moved the
   pin to `2189fd3b`, a 2025 llama.cpp whose headers are in different folders. With that pin the
   build fails: first on `-ffast-math` (`ggml-cpu/vec.h:510`), then on missing
   `llama.cpp/ggml-impl.h`. The `hybrimoe` step checks out `a94e6ff8` (`LLAMA_CPP_COMMIT`), so
   `git -C $HOME/taco-work/hybrimoe status` shows `third_party/llama.cpp` as modified. HybriMoE's own
   files stay unmodified.
10. **`libcudart.so` path is hard-coded.** `ktransformers_ext/CMakeLists.txt:293` links
    `$CUDA_HOME/lib64/libcudart.so`, but the conda CUDA toolkit puts it in `lib/`. The `build`
    step adds a `lib64 -> lib` link inside the env.

11. **HybriMoE's hybrid experts give wrong answers (found 11/15; we patch it).** With the
    default `--cache_size 16` the model answered unrelated text (asked for a Python parser, it
    wrote about a search bar). The same file with plain llama.cpp on the CPU, and HybriMoE with
    `--cache_size 64` (every expert on the GPU, so no CPU experts and no loading), both answered
    correctly. Three bugs in `ktransformers/operators/experts.py`, fixed by
    `third_party/hybrimoe/hybrimoe-expert-fixes.patch` (the `hybrimoe` step applies it):
    - `HSS` (decode) returns each CPU expert's position in the cached or uncached list, but the
      caller uses it to pick the routing weight from the top-k list, so CPU experts get other
      experts' weights whenever the top-k mixes cached and uncached experts.
    - `reset_buffer` (prefill) refills the shared prefill buffer with layer L+2 instead of L+1, so
      layer L+1 finds no free slot and evicts cached experts it is still using.
    - `load_expert_weights` (decode) may evict a cached expert that the same step is using; the
      new weights overwrite its slot on the copy stream while the compute stream may still read
      it.
    After the patch, `--cache_size 16` answers the three test prompts correctly. `--cache_size 0`
    crashes (empty cache), so the cache must hold at least one expert per layer.
12. **No CUDA graph for HybriMoE.** `--use_cuda_graph` is ktransformers' path: one captured graph
    per decode step, every routed expert on the CPU, HybriMoE's scheduling skipped. Under the -gpu
    rule file the capture failed (queue 2026-12-03_r9_r3_fixes, 10_graph_on): the gate's score
    update syncs, and the MoE's capture branch looks for `submit_for_one_decode` on KExpertsMarlin,
    which has it only on `.cpu_experts`. `src/gpu/full_graph.py` patches both at run time when
    `--use_cuda_graph` is given. `generate_tokens.py` leaves CUDA graphs off by default.
13. **Slow on devbox right now.** Loading takes 7 min (`--cache_size 16`) to 20 min (64); most of
    it is converting experts for the GPU, not reading the file. Decode was 2-4 tokens/s
    because every GPU was 87-100% busy with other users' jobs. For comparison, plain llama.cpp
    on 12 CPU cores (no GPU) ran the same file at 14 tokens/s. Timings from devbox mostly show the
    other users' load; see `docs/decisions.md` before using them in the paper.

14. **Triton 3.0 decode attention gave different results run to run.** Compiling the decode
    attention kernel prints `error: operation scheduled before its operands`
    (`triton_attention.py:95`). With that kernel, two runs of the golden prompts on the same GPU
    differed for the three longest prompts from token 2 on. With `num_stages=1` (line 251, no
    software pipelining) the message is gone and 2 runs x 10 prompts matched exactly. This is
    fix 4 in `third_party/hybrimoe/hybrimoe-expert-fixes.patch`.
15. **Golden outputs depend on the GPU model.** The same prompts on an RTX 4090 and an RTX 3090
    differed from the first prompt. `tests/golden/outputs.jsonl` was made on an RTX 3090; pass
    the GPU explicitly (`CUDA_VISIBLE_DEVICES=5` on devbox) when testing against it.

## Record when done

- `tests/golden/README.md`: fill in the table (commit, file, machine, date).
- `docs/decisions.md`: the `check` output (CPU model, cores we get, NUMA nodes, AVX-512/AMX).
