# TACO: tool-aware scheduling for hybrid CPU-GPU MoE inference

Hybrid inference engines such as HybriMoE run a Mixture-of-Experts model on one GPU: the most used
experts stay on the GPU and the CPU computes the rest. They assume that the CPU serves only inference.
LLM agents break that assumption, because between model turns they run tools, such as builds and
test suites, on the same CPU, and the engine cannot see them.

TACO is a scheduler that uses tool-call events to manage CPU cores and GPU memory. When a tool
starts, TACO gives it whole cores, packs further tools onto the cores that tools already hold,
shrinks the expert thread pool, and lends the waiting session's KV-cache memory to the expert cache.
TACO is implemented on HybriMoE. This repository holds the code, the experiment harness, and the
result files behind the paper's data figures. See the paper for the design and the results.

## Layout

| Path | Contents |
|---|---|
| `src/driver/` | Replays agent traces: sessions, real tool commands, the HybriMoE engine wrapper (`engine.py`), event logs |
| `src/scheduler/` | Policies `static` (HybriMoE as is), `reactive` and `tool_aware` (TACO), and the thread-aware expert split (`hss_cost.py`, `hss_switch.py`) |
| `src/cpu/` | CPU side: cores for tools, the expert thread cap, the CPU cost model (`cost_table.json`) |
| `src/gpu/` | GPU side: KV-cache offload and prefetch, expert-cache resizing, decode-phase timing, CUDA-graph support |
| `bench/` | Experiment harness. `run_queue.sh` runs a queue file of jobs; `traces/` holds the agent traces and `toy_repos/` the C projects their tools build and test; `queue/done/` holds the queue files that ran on the evaluation server |
| `configs/` | Experiment configs; `configs/machines/` describes each machine (`r5.yaml`: the evaluation server) |
| `scripts/` | Setup (`setup_hybrimoe.sh`, explained in `setup_hybrimoe.md`), figure scripts (`plot_*.py`, `eval_data.py`), golden-output tools |
| `tests/` | pytest suite; `tests/golden/` holds reference outputs of the model |
| `results/` | Only the result files that the figure scripts read (see "Figures") |
| `third_party/hybrimoe/` | Our two patches to HybriMoE, what they change, and HybriMoE's licence |

Comments in the code mention issue numbers (`#NN`) and team roles (R1-R5) of the team's
development repository; they record where a choice came from. `bench/r5_run.sh` is the team's
nightly runner, which pushed each night's results to that repository; it is not needed to reproduce
anything.

## Hardware

Every number in the paper's evaluation comes from one server:

| Part | Value |
|---|---|
| CPU | 2x Intel Xeon Silver 4210 (Cascade Lake, AVX-512), 10 cores / 20 threads each, 2 NUMA nodes |
| Memory | 96 GB: node 0 (CPUs 0-9,20-29) 64 GB, node 1 (CPUs 10-19,30-39) 32 GB |
| GPUs | 2x NVIDIA RTX 3090 (24 GB) and 2x NVIDIA A30 (24 GB), all attached to node 0. Every run uses one RTX 3090 on a PCIe 3.0 x16 link |
| Placement | The engine, the tools and their memory all run on node 0 (10 physical cores, 20 hardware threads, 64 GB; `bench/pin.sh`). No CPU quota |
| OS and driver | Ubuntu 20.04.6 LTS (Linux 5.15), NVIDIA driver 580.95.05 |
| Machine config | `configs/machines/r5.yaml` |

As the paper says, the expert-cache hit rates (`results/2026-11-22_r2_hit_rate.csv`, made by
`bench/hit_rate.py`) and the default CPU cost table (`src/cpu/cost_table.json`) were measured on a
development workstation, `devbox` (`configs/machines/devbox.yaml`). The hit rate does not depend on
the machine.

## Software

`scripts/setup_hybrimoe.sh` installs everything except the system packages, under `$WORK`
(default `$HOME/taco-work`, 30 GB or more). It installs:

- Miniforge with a Python 3.11 env, the CUDA 12.4.1 toolkit (conda), PyTorch 2.4.1+cu124, flash-attn
  2.6.3 (prebuilt wheel) and numpy 1.26.4;
- HybriMoE `508a85b` with llama.cpp `a94e6ff8` and the two patches in `third_party/hybrimoe/`, built
  by HybriMoE's `install.sh`. The golden outputs were made with triton 3.0.0 and transformers 4.43.2;
- `stress-ng` (built from source if missing) and a CPU-only llama.cpp build tree for the build-tool
  load.

Also needed: Linux on x86-64, an NVIDIA GPU with driver for CUDA 12, git, make and a C compiler (the
traces' tools build C projects), and `numactl` for the memory binding (`bench/pin.sh` binds only the
CPUs without it). The figure scripts need matplotlib and scipy; the tests need pytest
(`requirements.txt`), numpy and PyYAML.

## Build

```bash
bash scripts/setup_hybrimoe.sh check   # machine facts only (CPUs, NUMA nodes, memory, GPUs); read them first
bash scripts/setup_hybrimoe.sh         # all steps; a rerun skips the steps that are done
source "${WORK:-$HOME/taco-work}/hybrimoe_env.sh"   # in every new shell
```

The steps, in order, are `check conda env hybrimoe build model tools envfile smoke`. Each can run on
its own (`bash scripts/setup_hybrimoe.sh build`). `scripts/setup_hybrimoe.md` says what each step does
and lists the problems we hit. The build targets compute capabilities 8.6 and 8.9 (RTX 3090 and
4090: `TORCH_CUDA_ARCH_LIST` and `CMAKE_CUDA_ARCHITECTURES` in `scripts/setup_hybrimoe.sh`); change
both for other GPUs. To apply the HybriMoE patches by hand, see `third_party/hybrimoe/README.md`.

## Model

DeepSeek-V2-Lite-Chat. Experts run in GGUF Q4_K_M on the CPU and in Marlin format on the GPU. The
`model` step downloads the weights and checks them:

| Item | Value |
|---|---|
| Weights | `DeepSeek-V2-Lite-Chat.Q4_K_M.gguf` from Hugging Face `mradermacher/DeepSeek-V2-Lite-Chat-GGUF`, revision `9ee9f1f8f39f673e1022e176d586aef4228f630d` |
| Size | 10364416768 bytes |
| sha256 | `5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4` |
| Config and tokenizer | `deepseek-ai/DeepSeek-V2-Lite-Chat` (Hugging Face) |
| Rule file | HybriMoE's `DeepSeek-V2-Chat-gpu.yaml` |

The weights go into a folder of their own (`$WORK/models/mradermacher-DeepSeek-V2-Lite-Chat-GGUF`),
because the loader reads every `.gguf` file in the folder it is given.

## Running an experiment

**A queue (how the evaluation server's results were made).** A queue file lists jobs, one command each.
`bench/run_queue.sh` checks the given commit out into a worktree under `$WORK/queue_src/`, runs each
job pinned to one NUMA node, and writes `results/<queue name>/`. The format and the output are
described in `bench/queue/README.md`. The files in `bench/queue/done/` name commits of the team's
development repository, so point a copy at this checkout first:

```bash
source "${WORK:-$HOME/taco-work}/hybrimoe_env.sh"
cp bench/queue/done/2026-12-02_r9_r3_phases.txt my_queue.txt   # the queue of the main result
sed -i 's/^commit .*/commit HEAD/' my_queue.txt                 # run this checkout's committed code
bash bench/run_queue.sh --dry-run my_queue.txt                  # checks the file, runs nothing
bash bench/run_queue.sh my_queue.txt                            # about 9 hours; output in results/my_queue/
```

The line `env MACHINE_CONFIG=r5` takes the NUMA node, the cores and the GPU from
`configs/machines/r5.yaml`. On another machine, add a machine config (`configs/machines/README.md`),
commit it (jobs run the committed code), and name it in that line.

**One run.** Four sessions of the main trace, 30 s apart. The first command runs HybriMoE (`static`)
and the second runs TACO as in the main result (`cpu_infer` 2, `share_tools`):

```bash
source "${WORK:-$HOME/taco-work}/hybrimoe_env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0        # one RTX 3090, as numbered by nvidia-smi
COMMON="bench/traces/build_c_heavy.json --engine hybrimoe --set gpu_mem_budget_mb=6300 --copies 4 --parallel --stagger 30 --cache_size 16"
python -m src.driver.driver $COMMON --cpu_infer 8 --policy static --log runs/static.jsonl --csv runs/summary.csv
python -m src.driver.driver $COMMON --cpu_infer 2 --policy tool_aware --set tool_aware_cpu=true \
    --set tool_aware_gpu=true --set overlap_copies=true --set overflow_tools=share_tools \
    --log runs/taco.jsonl --csv runs/summary.csv
```

`runs/summary.csv` gets one row per run (wall time, turn latencies, tool time, scheduler decisions),
and the `.jsonl` files hold the event logs. In the queue the same commands run under `bench/pin.sh`
(one NUMA node). Without a GPU, the mock engine replays a small trace with its real tools; this needs
Linux, make and a C compiler:

```bash
python -m src.driver.driver bench/traces/toy_c.json --engine mock --log runs/toy.jsonl
```

## Figures

The data figures of the paper come from the files in `results/`. Run from the repository root; each
script also prints the numbers behind its figure. Figure numbers are those of the submitted paper.

```bash
mkdir -p figures
# Fig. 1: decoding throughput lost to a CPU-bound, a memory-bound and a build tool
python scripts/plot_tool_slowdown.py results/2026-11-25_r1/12_tool_slowdown/files/2026-11-25_tool_slowdown.csv \
    --panel lost --tools cpu,vm --also results/2026-12-01_r4_build/02_build_slowdown/files/2026-12-01_tool_slowdown.csv:build \
    --out figures/tool_slowdown.pdf
# Fig. 2: HybriMoE and TACO on one timeline (a schematic)
python scripts/plot_ideal.py --out figures/fig_ideal.pdf
# Fig. 3: the tool calls of the build_c trace
python scripts/plot_tool_profile.py results/2026-11-25_r1/08_measure_tools/tool_times.csv --width column --out figures/tool_profile.pdf
# Fig. 4: where a decoded token's time goes
python scripts/plot_phases.py --out figures/fig_phases.pdf
# Fig. 5: expert-cache hit rate, and the share of time during which KV caches sit idle
python scripts/plot_hit_rate_kv_idle.py --hit-rate results/2026-11-22_r2_hit_rate.csv \
    results/2026-11-27_r2_main/08_static_1 results/2026-11-27_r2_main/02_static_2 \
    results/2026-11-27_r2_main/05_static_4 results/2026-11-28_r1/05_static_4 --out figures/fig2b_hit_rate_kv_idle.pdf
# Fig. 7 (main result, fig_agent) and Fig. 9 (ablation, fig6_ablation)
python scripts/plot_eval.py --fig agent 6 --out-dir figures
# Fig. 8: sessions, expert threads and expert-cache size
python scripts/plot_scaling.py --out figures/fig_scaling.pdf
```

Fig. 6 is the architecture drawing and has no script. Figs. 2, 4 and 7 have their numbers written
into the scripts. `plot_phases.py` and `plot_eval.py` (`AGENT`) name the run they come from:
queue `2026-12-02_r9_r3_phases` in `bench/queue/done/`. `scripts/eval_data.py` lists which result
folder holds each cell of Figs. 8 and 9. In the included result files, absolute paths were cut back
to repository-relative ones, and host names were replaced by the machine-config names (`r5`, `devbox`).

## Tests

```bash
python -m pip install -r requirements.txt numpy pyyaml
python -m pytest -q tests
```

Run the tests on Linux: many of them run the bash scripts and use `/proc`, `taskset`, `make` and
`flock`. Without PyTorch and the HybriMoE build, the GPU-side tests and the golden test are skipped.
The golden test compares the model's greedy output on ten prompts with `tests/golden/outputs.jsonl`.
It needs the full setup and an RTX 3090, because outputs differ between GPU models:

```bash
GENERATE_CMD="python scripts/generate_tokens.py" python -m pytest tests/test_golden.py
```

## Licence

Apache License 2.0 (`LICENSE`). The patches in `third_party/hybrimoe/` modify HybriMoE, which is
also under the Apache License 2.0 (`third_party/hybrimoe/LICENSE`).
