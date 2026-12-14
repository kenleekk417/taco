#!/usr/bin/env python
"""Time HybriMoE's CPU MoE kernel with DeepSeek-V2-Lite shapes (R1, issue #7).

Runs in a fresh process per thread count, because the C++ pool size is fixed when
CPUInfer is created. Weights are random bytes in Q4_K/Q6_K layout: values are
meaningless, timing and memory traffic are real.

Modes
  layer : time per MoE layer for every (experts, tokens) pair  -> thread scaling, cost model
  idle  : one decode layer, then sleep (like waiting for the GPU); report CPU use of the
          process during the sleep -> checks whether idle pool threads keep spinning
  check : write the output of a fixed input to --out (to compare pinned vs unpinned runs)
  switch: week 2 runtime thread cap. Decode layers back to back; every --switch-every layers the
          cap alternates between --cpu-infer - 1 and --active-threads. Reports per-layer time of the
          first layer after each switch and the steady state, plus the cores each thread may use
          after --cores is applied (needs cpuinfer_ext from our HybriMoE fork feat/thread-cap)

--active-threads N and --cores LIST call CPUInfer.set_active_threads / set_cores right after the pool
is built, so one process with a big pool can be compared with a fresh process of size N + 1.

Example (on devbox, inside the HybriMoE venv):
  python src/cpu/bench_cpu_moe.py --ext $HOME/taco-work/taco/hybrimoe/ktransformers/ktransformers_ext/build \
      --cpu-infer 13 --mode layer --experts 1,2,4,6 --tokens 1,4,16 --run 0
"""
import argparse
import csv
import os
import resource
import sys
import time

# DeepSeek-V2-Lite-Chat (config.json) and HybriMoE's KExpertsCPU settings (experts.py line 169)
EXPERT_NUM = 64
HIDDEN = 2048
INTER = 1408
STRIDE = 64
GROUP_MIN_LEN = 10
GROUP_MAX_LEN = 1024
TOP_K = 6
# ggml types: Q4_K_M uses Q4_K for gate/up and Q6_K for down; hidden states are BF16
Q4_K, Q6_K, BF16 = 12, 14, 30
BYTES_PER_ELEM = {Q4_K: 144 / 256, Q6_K: 210 / 256}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ext", default="", help="directory with cpuinfer_ext*.so if it is not installed in the venv")
    p.add_argument("--cpu-infer", type=int, required=True, help="value passed to CPUInfer (compute threads = value - 1)")
    p.add_argument("--mode", choices=["layer", "idle", "check", "switch"], default="layer")
    p.add_argument("--active-threads", type=int, default=0, help="runtime cap on compute threads (0 = whole pool)")
    p.add_argument("--cores", default=None, help="runtime CPU set for the pool, e.g. 12-23,36-47")
    p.add_argument("--switch-every", type=int, default=50)
    p.add_argument("--experts", default="1,2,4,6", help="CPU experts per token (k)")
    p.add_argument("--tokens", default="1", help="tokens per call (qlen)")
    p.add_argument("--layers", type=int, default=8, help="distinct layers, cycled to defeat the cache")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--sleep-ms", type=float, default=5.0, help="idle mode: GPU wait per layer")
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--tag", default="", help="free text stored in the CSV, e.g. the tool load")
    p.add_argument("--csv", default="-", help="output CSV path or - for stdout")
    p.add_argument("--out", default=None, help="check mode: file for the output tensor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sane-scales", action="store_true",
                   help="overwrite the fp16 block scales with small valid values so outputs are finite (for check mode)")
    return p.parse_args()


def main():
    a = parse_args()
    if a.ext:
        sys.path.insert(0, a.ext)
    import torch
    import cpuinfer_ext

    torch.manual_seed(a.seed)
    cpu = cpuinfer_ext.CPUInfer(a.cpu_infer)
    if a.active_threads:
        cpu.set_active_threads(a.active_threads)
    if a.cores is not None and not cpu.set_cores(a.cores):
        sys.exit(f"set_cores rejected {a.cores!r}")
    active = a.active_threads or a.cpu_infer - 1

    # fp16 scale fields per 256-value block: Q4_K = d at bytes 0-1, dmin at 2-3 (144-byte block);
    # Q6_K = d at bytes 208-209 (210-byte block). Random bytes there give inf/NaN outputs.
    SCALE_FIELDS = {Q4_K: (144, (0, 2)), Q6_K: (210, (208,))}

    def rand_bytes(n_elem, typ):
        b = torch.randint(0, 256, (int(n_elem * BYTES_PER_ELEM[typ]),), dtype=torch.uint8)
        if a.sane_scales:
            size, offs = SCALE_FIELDS[typ]
            blocks = b.view(-1, size)
            for off in offs:
                vals = (torch.rand(blocks.shape[0]) * 9e-3 + 1e-3).to(torch.float16)
                blocks[:, off:off + 2] = vals.view(torch.uint8).view(-1, 2)
        return b

    layers = []
    for _ in range(a.layers):
        gate = rand_bytes(EXPERT_NUM * INTER * HIDDEN, Q4_K)
        up = rand_bytes(EXPERT_NUM * INTER * HIDDEN, Q4_K)
        down = rand_bytes(EXPERT_NUM * HIDDEN * INTER, Q6_K)
        cfg = cpuinfer_ext.moe.MOEConfig(EXPERT_NUM, TOP_K, HIDDEN, INTER, STRIDE, GROUP_MIN_LEN, GROUP_MAX_LEN,
                                         gate.data_ptr(), up.data_ptr(), down.data_ptr(), Q4_K, Q4_K, Q6_K, BF16)
        layers.append((cpuinfer_ext.moe.MOE(cfg), gate, up, down))

    max_tokens = max(int(t) for t in a.tokens.split(","))
    inp = torch.randn((max_tokens, HIDDEN), dtype=torch.bfloat16).contiguous()
    out = torch.zeros((max_tokens, HIDDEN), dtype=torch.bfloat16).contiguous()

    def call(layer, k, tokens, ids, weights, sizes):
        cpu.submit(layer[0].forward(tokens, k, sizes.data_ptr(), ids.data_ptr(), weights.data_ptr(),
                                    inp.data_ptr(), out.data_ptr()))
        cpu.sync()

    def inputs(k, tokens, fixed=False):
        g = torch.Generator().manual_seed(a.seed if fixed else int(time.time_ns() % 2**31))
        ids = torch.stack([torch.randperm(EXPERT_NUM, generator=g)[:k] for _ in range(tokens)]).to(torch.int64).contiguous()
        weights = torch.rand((tokens, k), generator=g, dtype=torch.float32).contiguous()
        sizes = torch.full((tokens,), k, dtype=torch.int64).contiguous()
        return ids, weights, sizes

    rows = []
    base = dict(cpu_infer=a.cpu_infer, compute_threads=active, run=a.run, tag=a.tag,
                host=os.uname().nodename, load1=round(os.getloadavg()[0], 1))

    if a.mode == "check":
        ids, weights, sizes = inputs(TOP_K, max_tokens, fixed=True)
        call(layers[0], TOP_K, max_tokens, ids, weights, sizes)
        torch.save(out.clone(), a.out)
        print(f"saved output of shape {tuple(out.shape)} to {a.out}")
        return

    if a.mode == "switch":
        k = TOP_K
        ids, weights, sizes = inputs(k, 1)
        full, low = a.cpu_infer - 1, a.active_threads or 4
        for i in range(a.warmup):
            call(layers[i % a.layers], k, 1, ids, weights, sizes)
        times = {full: [], low: []}
        first = {full: [], low: []}
        for i in range(a.iters):
            if i % a.switch_every == 0:
                cap = low if (i // a.switch_every) % 2 == 0 else full
                t = time.perf_counter()
                cpu.set_active_threads(cap)
                set_us = (time.perf_counter() - t) * 1e6
            s = time.perf_counter()
            call(layers[i % a.layers], k, 1, ids, weights, sizes)
            us = (time.perf_counter() - s) * 1e6
            (first if i % a.switch_every == 0 else times)[cap].append(us)
        allowed = set()
        time.sleep(0.2)  # idle workers re-pin after their 50 ms spin
        for tid in os.listdir("/proc/self/task"):
            with open(f"/proc/self/task/{tid}/status") as fh:
                for line in fh:
                    if line.startswith("Cpus_allowed_list"):
                        allowed.add(line.split()[1])
        med = lambda v: round(sorted(v)[len(v) // 2], 1)
        for cap in (full, low):
            rows.append(dict(base, mode="switch", compute_threads=cap, experts=k, tokens=1,
                             us_first_after_switch=med(first[cap]), us_steady=med(times[cap]),
                             set_call_us=round(set_us, 2), active_after=cpu.active_threads(),
                             allowed_cpus="|".join(sorted(allowed))))
    elif a.mode == "idle":
        k = int(a.experts.split(",")[-1])
        ids, weights, sizes = inputs(k, 1)
        for i in range(a.warmup):
            call(layers[i % a.layers], k, 1, ids, weights, sizes)
        r0, t0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
        busy = 0.0
        for i in range(a.iters):
            s = time.perf_counter()
            call(layers[i % a.layers], k, 1, ids, weights, sizes)
            busy += time.perf_counter() - s
            time.sleep(a.sleep_ms / 1000)
        r1, t1 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
        cpu_s = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        wall = t1 - t0
        rows.append(dict(base, mode="idle", experts=k, tokens=1, sleep_ms=a.sleep_ms,
                         busy_frac=round(busy / wall, 3), cores_used=round(cpu_s / wall, 2)))
    else:
        for k in [int(x) for x in a.experts.split(",")]:
            for tokens in [int(x) for x in a.tokens.split(",")]:
                ids, weights, sizes = inputs(k, tokens)
                for i in range(a.warmup):
                    call(layers[i % a.layers], k, tokens, ids, weights, sizes)
                t0 = time.perf_counter()
                for i in range(a.iters):
                    call(layers[i % a.layers], k, tokens, ids, weights, sizes)
                us = (time.perf_counter() - t0) / a.iters * 1e6
                rows.append(dict(base, mode="layer", experts=k, tokens=tokens, us_per_layer=round(us, 1)))

    fields = list(rows[0].keys())
    f = sys.stdout if a.csv == "-" else open(a.csv, "a", newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    if f is sys.stdout or f.tell() == 0:
        w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
