# Machine settings

One file per machine. The experiment configs in `configs/` stay the same everywhere; what differs
between machines lives here (issue #50).

| File | Machine | Role |
|---|---|---|
| `r5.yaml` | R5's lab server, 2x Xeon Silver 4210, node 0 = `0-9,20-29` (10 cores), no CPU quota | Measurement machine: every number in the paper |
| `devbox.yaml` | CSIE devbox, 2x Xeon Gold 5118, node 0 = `0-11,24-35` (12 cores), 16-CPU quota per user | Offline since 11/23; if it returns, debugging and fallback only (#70) |

Fields: `machine` (written into the results), `numa_node`, `cores`, `physical_cores` (of that CPU
list), `cpu_quota` (null = none), `cuda_visible_devices` (nvidia-smi's index), `cuda_device_order`
(`PCI_BUS_ID`, so CUDA numbers the GPUs like nvidia-smi; by default it puts the fastest first, which
picks another card on a machine with mixed GPUs), `torch_cuda_arch_list`, `work`,
`all_experiments` (set in every experiment config that has the key, e.g. `cpu_infer`) and
`experiments.<config name>` (merged on top of `configs/<config name>.yaml`; dicts are merged, lists replaced).

```bash
python scripts/machine_config.py check r5      # every configs/*.yaml on r5: thread counts fit the node and the quota
python scripts/machine_config.py env r5        # export lines: MACHINE, NUMA_NODE, CORES, CUDA_VISIBLE_DEVICES, ...
python scripts/machine_config.py config r5 configs/sweep_cores.yaml -o $JOB_DIR/cfg.yaml
```

In a queue file (`bench/queue/README.md`), `env MACHINE_CONFIG=r5` applies the node, CPUs and GPU of
`r5.yaml` to every job below it, and a job uses the merged experiment config like this:

```
env MACHINE_CONFIG=r5
sweep_cores | 6h | python scripts/machine_config.py config r5 configs/sweep_cores.yaml -o $JOB_DIR/cfg.yaml && bash bench/sweep_cores.sh --config $JOB_DIR/cfg.yaml --machine r5
```

`r5.yaml` uses GPU 3, the RTX 3090 on the x16 link (GPU 1 is the other RTX 3090, x8). `work` stays
unset: R5 exports `WORK` in the shell. `cpu_infer: 8` keeps 2 of the 10 physical cores free for the tools, as
HybriMoE's default of 10 did on devbox's 12; to be confirmed at the 11/28 meeting.
`check` refuses settings that go over devbox's quota (expert threads + tool threads above 16), which
the plain configs do there (10 expert threads + 8 or 12 tool threads).
