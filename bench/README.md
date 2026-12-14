# Benchmarks

One script per experiment. Each script reads a config from `../configs/`, runs 5 times, and writes
one CSV to `../results/` with the columns in `results/README.md`
(protocol: [`docs/workflow.md` section 4](../docs/workflow.md#4-benchmark-protocol)).

| Script | Measures | Owner | Week | Figure |
|---|---|---|---|---|
| `tool_slowdown.sh` (runs `tool_slowdown.py`, config `configs/tool_slowdown.yaml`, plot `scripts/plot_tool_slowdown.py`) | HybriMoE decode tokens/s while `stress-ng --cpu`, `stress-ng --vm` or `make -j` runs, tool threads 0...all; the tool shares HybriMoE's CPUs, or runs on `TOOL_CORES` (issue #3, decision gate) | R4 | 1 | Fig. 1 |
| `sweep_cores.sh` (runs `sweep.py` through `run_sweep.sh`, config `configs/sweep_cores.yaml`) | Decode tokens/s against compute threads (`cpu_infer` 2...all, i.e. 1...all-1 threads computing experts), no tool vs `stress-ng --vm 4` and `make -j 4` on the same CPUs, `static` vs `tool_aware` (`tool_aware` from #62, the CPU side of R3's scheduler for one session) | R4 writes, R1 runs | 2-3 | Fig. 5a |
| `sweep_gpu_mem.sh` (same, config `configs/sweep_gpu_mem.yaml`) | Decode tokens/s against `--cache_size` 8...64, same tool loads, `static` / `reactive` / `tool_aware` (the last two wait for R3's driver) | R4 writes, R2 runs | 2-3 | Fig. 5b |
| `sweep_all_gpu.sh` (same, config `configs/sweep_all_gpu.yaml`) | Issue #85: decode tokens/s against `--cache_size` 8...64 with HybriMoE's split as it is (`static`) and with every decode expert on the GPU (`all_gpu`, `src/gpu/fixed_order.py`), no tool vs `stress-ng --vm 4`. No GPU memory budget, so not a run-2 setting. `--quick --values 16`: about 5 min. Plot and table: `scripts/plot_cache_size.py`, with `sweep_gpu_mem.sh`'s CSV of another night as `--check` | R2 | 2-3 | Fig. 5b, Observation O2 (#85) |
| `sweep_decode_phases.sh` (same, config `configs/sweep_decode_phases.yaml`) | Issue #105: where a memory-bound tool's slowdown goes. `static` and `all_gpu` at `--cache_size` 16 and 64, no tool vs `stress-ng --vm 4`, each also with the tool on 4 physical cores of its own and the decode process on the others (`tool_cores_apart`), and the main decode thread's time per phase in the column `phase_ms` (`phase_times`, `src/gpu/decode_phases.py`). No GPU memory budget. `--quick --values 16`: about 15 min | R2 | 3 | Observation O2 (2.4), #105 |
| `tool_under_decode.sh` (runs `tool_under_decode.py`, config `configs/tool_under_decode.yaml`; check `check_tool_under_decode.py`) | How much decoding slows a tool: build_c's clean build at -j 4 and -j 10 and a calibrated memory-bound worker (svp's vm), alone and while one session decodes without a pause, the tool on the decode process's CPUs or on `--apart N` cores of its own. The check fails the job on a tool exit other than 0, a decode row without tokens or a missing row | R3 | 3 | 2.3/2.4, #133 |
| `cost_model.sh` (runs `src/cpu/bench_cpu_moe.py`, fit `src/cpu/fit_cost_model.py`) | Time of one MoE layer of HybriMoE's CPU kernel against compute threads (1, 2, 4, 6, 8, the node's physical cores, all its CPUs minus one), experts and tokens; fit per thread count for `src/cpu/cost_table.json`. `--smoke`: 1 round, 2 thread counts, about 1 min | R1 | 4 | Cost model (#50 section 5) |
| ~~`sweep_sessions.sh`~~ | Dropped (#58): sessions 1, 2, 4, the three policies, run as queue lines on the driver CLI (`bench/queue/`, run 2) | - | - | Fig. 4 |
| ~~`ablation.sh`~~ | Dropped (#58): one part of `tool_aware` off at a time, queue lines on the driver CLI (run 3) | - | - | Fig. 6 |
| `sensitivity.sh` | Tool-time estimate error, prefetch lead | R4 writes, R3 runs | 3 | Table |
| `smoke_test.sh` (runs `smoke_test.py`, config `configs/smoke_test.yaml`) | One trace, 2 sessions at once, all flags on, then checks on the event log: format, event order per session, tool exit codes, scheduler decisions, sessions overlapping, flag events (before every Saturday meeting) | R4 | 2 | - |
| `r2_gpu_machine.sh` (config `configs/r2_gpu_machine.yaml`) | What one machine's GPU side can do: PCIe copy speed (`bench/pcie_bandwidth.py`), KV offload/prefetch speed and copy chunk size through the real `GpuSide` (`src/gpu/bench_kv_move.py`), and the GPU-side correctness check on the real model (`src/gpu/check_gpu_side.py`). One idle GPU, about 20 minutes; `--smoke` runs every step once in a few minutes | R2 | 2-3 | Fig. 7 (copy numbers) |
| `shared_vs_partitioned.sh` (runs `src/cpu/shared_vs_partitioned.py`) | CPU MoE layer time and tool time on one NUMA node: experts and tool on all its CPUs (shared, HybriMoE today) vs experts on half of the physical cores and the tool on the other half (partitioned, `tool_aware_cpu`), same expert threads; tools `cpu` and `vm` with fixed work. Stops if threads exceed the CPU set or the cgroup quota; records throttling and `mem_nodes`. `--smoke` about 1 min, `--plan` prints the placements | R1 | 4 | CPU section (issue #8 step 6) |

`stressors.py` is a Python stand-in for `stress-ng`, used only when `stress-ng` is not installed.
`bash bench/tool_slowdown.sh --engine mock` checks the harness without a GPU or a model; so does
`bash bench/sweep_cores.sh --engine mock --quick`. The sweeps load the model once per point (the swept
setting is fixed at load), so a full sweep takes about 4 x (model load + 6 rounds x 3 conditions x ~40 s)
on devbox; `--values` reruns single points, `python bench/sweep.py --summary <csv>` prints the table again.
The harness needs Linux (devbox or WSL); on Windows it stops with that message.
`tool_slowdown.sh`, the sweeps and `smoke_test.sh` run on one NUMA node, CPUs and memory (`pin.sh`;
team decision 2026-11-21: the model and the tools use one CPU socket): `NUMA_NODE` (default 0) and
`CORES` (default: the CPUs of that node that the shell may use, so a Slurm job's share; devbox node 0
is `0-11,24-35`). CPUs outside the node are refused. The CSVs record `cores` and `mem_nodes`, the
nodes that hold over 1% of the process memory after loading. The memory binding is strict (no
fallback to another node), so the run log gets the node's free memory before loading, with a
warning when it is under `MODEL_MEM_MIB` (default 24000).
Runs that load the model use one GPU of model `GPU_MODEL` (`gpu.sh`; default `RTX 3090`, the model
the golden outputs were made on): `CUDA_VISIBLE_DEVICES` is an nvidia-smi index
(`CUDA_DEVICE_ORDER=PCI_BUS_ID`), by default the one with the most free memory, and the run stops if
torch reports another model. Under `run_queue.sh` the run logs (and the smoke test's event log and
report) go to the job's `JOB_DIR`, so they come back with its results.
On a shared GPU, each point first waits (up to `--gpu-wait 30` minutes) for `MIN_FREE_MIB` free GPU
memory, only finished points go into the CSV, and failed points run once more at the end (`--retries 1`).
Every row also records `model_file`, the name and size of each .gguf file loaded from `GGUF_PATH`:
two different Q4_K_M files of the model, with almost the same name, have been on devbox, and their
tokens differ.

Agent tool workloads (toy repo, trace format, ManyBugs scenarios): see [`WORKLOADS.md`](WORKLOADS.md).

`smoke_test.py` replays the sessions with R3's driver (`src/driver/driver.py`) in a child process and
checks its event log. A check whose events the trace cannot produce says SKIP with the reason: the
scheduler leaves a tool shorter than `min_tool_s` (0.5 s) alone and moves a KV only for a tool of at
least `min_offload_s` (1 s) while another session is active, and the mock engine has no GPU side.
`python bench/smoke_test.py --check <log.jsonl>` runs the same checks on the log of any driver run,
e.g. one from a run queue; the trace, sessions and flags come from the `.diag.json` next to the log
(this also works on Windows). `bash bench/smoke_test.sh --engine mock` needs no GPU.

## Running on the measurement machine

Only R5 can log in to the measurement machine (issue #50). Experiments run there from a queue file,
started with one command: `bash bench/run_queue.sh bench/queue/<date>.txt`. It runs every job at the
commit the file names, from a clean worktree, under `pin.sh`, with a timeout per job, and writes the
outputs and a summary to `results/<date>/`. Format, workflow and output: [`queue/README.md`](queue/README.md).
Tests: `pytest tests/test_run_queue.py` (Linux; skipped on macOS, which has no `timeout`).
