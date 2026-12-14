#!/bin/bash
# R1 week-1 measurements on devbox (issue #7). Run from the repo root, inside the HybriMoE venv:
#   EXT=$HOME/taco-work/taco/hybrimoe/ktransformers/ktransformers_ext/build bash src/cpu/run_r1_week1.sh
# Writes results/<date>_r1_*.csv. Takes about 20-30 minutes.
set -euo pipefail
EXT=${EXT:-}   # empty: use the cpuinfer_ext installed in the venv
RUNS=${RUNS:-3}
D=$(date +%F)
B="python src/cpu/bench_cpu_moe.py ${EXT:+--ext $EXT}"
mkdir -p results
gcc -O2 -pthread -o $HOME/taco-work/stress src/cpu/stress.c
STRESS=$HOME/taco-work/stress
log() { echo "[$(date +%T)] $*" >&2; }

# 1. Thread scaling: compute threads 1..24 (cpu_infer = threads + 1)
OUT=results/${D}_r1_thread_scaling.csv
for run in $(seq 0 $((RUNS - 1))); do
  for t in 1 2 4 8 12 16 20 24; do
    log "scaling run=$run threads=$t"
    $B --cpu-infer $((t + 1)) --mode layer --experts 1,2,4,6 --tokens 1,4,16 --run $run --csv $OUT
  done
done

# 2. Idle spinning: CPU cores used while the pool waits (5 ms sleep per layer, like a GPU wait)
OUT=results/${D}_r1_idle_spin.csv
for run in $(seq 0 $((RUNS - 1))); do
  for t in 4 8 12 16 24; do
    log "idle run=$run threads=$t"
    $B --cpu-infer $((t + 1)) --mode idle --experts 6 --iters 400 --sleep-ms 5 --run $run --csv $OUT
  done
done

# 3. Tool interference: 12 expert threads, synthetic tool on N threads (unpinned, as in HybriMoE today)
OUT=results/${D}_r1_tool_interference.csv
for run in $(seq 0 $((RUNS - 1))); do
  for kind in none cpu mem; do
    for n in 0 4 8 12 24; do
      [ "$kind" = none ] && [ "$n" != 0 ] && continue
      [ "$kind" != none ] && [ "$n" = 0 ] && continue
      log "interference run=$run tool=$kind threads=$n"
      pid=""
      if [ "$kind" != none ]; then $STRESS $kind $n 120 & pid=$!; sleep 2; fi
      $B --cpu-infer 13 --mode layer --experts 2,6 --tokens 1 --iters 400 --run $run --tag "$kind:$n" --csv $OUT
      [ -n "$pid" ] && kill $pid 2>/dev/null && wait $pid 2>/dev/null || true
    done
  done
done
log "done"
