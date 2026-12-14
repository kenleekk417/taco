#!/bin/bash
# R1 week 2 (issue #8): verify the runtime thread cap from our HybriMoE fork feat/thread-cap.
# Needs cpuinfer_ext built from that branch (EXT) and, for the correctness check, one built from
# main before the change (OLD_EXT). Run from the repo root inside the HybriMoE venv:
#   EXT=$HOME/taco-work/taco/caplib OLD_EXT=$HOME/taco-work/taco/pinlib bash src/cpu/run_r1_thread_cap.sh
# Results of 2026-11-19 on devbox: results/2026-11-19_r1_thread_cap_*, notes in
# roles/R1-cpu/notes/week2_thread_cap.md.
set -u
EXT=${EXT:?set EXT to the dir with the feat/thread-cap cpuinfer_ext}
OLD_EXT=${OLD_EXT:?set OLD_EXT to a cpuinfer_ext built before the change}
D=$(date +%F)
OUT=results/${D}_r1_thread_cap
TMP=$(mktemp -d)
B="python src/cpu/bench_cpu_moe.py --ext $EXT"

echo "== 1. correctness: capped pool, fresh pool and old library must give bit-identical output"
# --sane-scales keeps the random weights' fp16 block scales finite; random bytes there give mostly NaN,
# and NaN != NaN, so the outputs are compared as raw 16-bit patterns.
for tok in 1 16; do
  for n in 1 4 12 24; do
    $B --cpu-infer 25 --active-threads $n --mode check --sane-scales --tokens $tok --out $TMP/cap_${n}_t$tok.pt
    $B --cpu-infer $((n + 1)) --mode check --sane-scales --tokens $tok --out $TMP/fresh_${n}_t$tok.pt
  done
  python src/cpu/bench_cpu_moe.py --ext $OLD_EXT --cpu-infer 13 --mode check --sane-scales --tokens $tok --out $TMP/old_t$tok.pt
done > /dev/null 2>&1
python - "$TMP" > ${OUT}_correctness.txt <<'PY'
import sys, torch
D = sys.argv[1]
for tok in (1, 16):
    ref = torch.load(f"{D}/old_t{tok}.pt")
    print(f"tokens={tok}: nan_frac={ref.float().isnan().float().mean():.3f}")
    for n in (1, 4, 12, 24):
        for kind in ("cap", "fresh"):
            x = torch.load(f"{D}/{kind}_{n}_t{tok}.pt")
            print(f"  {kind:5s} n={n:2d} vs old library: bit_identical={torch.equal(x.view(torch.int16), ref.view(torch.int16))}")
PY
cat ${OUT}_correctness.txt

echo "== 2. speed: capped 24-thread pool vs fresh pool of the same size, 3 interleaved rounds"
for r in 0 1 2; do for n in 1 4 8 12 16 24; do
  $B --cpu-infer 25 --active-threads $n --mode layer --experts 6 --tokens 1,16 --iters 300 --run $r --tag cap --csv ${OUT}_speed.csv
  $B --cpu-infer $((n + 1)) --mode layer --experts 6 --tokens 1,16 --iters 300 --run $r --tag fresh --csv ${OUT}_speed.csv
done; done

echo "== 3. idle cores with a 5 ms GPU wait per layer"
for n in 4 24; do
  $B --cpu-infer 25 --active-threads $n --mode idle --experts 6 --iters 300 --tag cap --csv ${OUT}_idle.csv
done
$B --cpu-infer 5 --mode idle --experts 6 --iters 300 --tag fresh --csv ${OUT}_idle.csv

echo "== 4. switching the cap every 50 decode layers"
for r in 0 1 2; do
  $B --cpu-infer 25 --active-threads 4 --mode switch --iters 1000 --run $r --tag switch_nocores --csv ${OUT}_switch.csv
  $B --cpu-infer 13 --active-threads 4 --cores 12-23,36-47 --mode switch --iters 1000 --run $r --tag switch12_node1 --csv ${OUT}_switch.csv
done
# Counter-example kept in the 2026-11-19 data: 24 threads on node1's 24 logical CPUs (tag "switch").
rm -rf "$TMP"
echo "== done"; uptime
