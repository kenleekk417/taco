#!/bin/bash
# R1 week 1, step 6: does NUMA-aware pinning remove tool interference? (issue #7)
# Needs cpuinfer_ext built from our HybriMoE fork feat/cpu-pinning (reads EXPERT_CORES).
#   EXT=$HOME/taco-work/taco/pinlib RUNS=3 bash src/cpu/run_r1_pinning.sh
# devbox layout: node0 = cores 0-11 + hyperthreads 24-35, node1 = 12-23 + 36-47.
# Pinning is per NUMA node (EXPERT_PIN_MODE=set): every expert thread may use any node0 core, so the OS
# can still move it off a core another user is busy on. Hard one-core-per-thread pinning was 10-20x slower
# on shared devbox (see roles/R1-cpu/notes/week1_results.md).
# Three placements, interleaved inside each run so slow drift in machine load hits all of them:
#   free  : no pinning (HybriMoE today)
#   split : experts and their weights on node0, tool on node1
#   same  : experts on node0, tool also on node0 (worst case)
set -u
EXT=${EXT:?set EXT to the dir with the pinning cpuinfer_ext}
RUNS=${RUNS:-3}
D=$(date +%F)
OUT=results/${D}_r1_pinning.csv
STRESS=$HOME/taco-work/stress
B="python src/cpu/bench_cpu_moe.py --ext $EXT --cpu-infer 13 --mode layer --experts 6 --tokens 1,16 --iters 400"
log() { echo "[$(date +%T)] $*" >&2; }

for run in $(seq 0 $((RUNS - 1))); do
  for tool in none mem:4 mem:12 cpu:12; do
    for place in free split same; do
      kind=${tool%%:*}; n=${tool##*:}
      log "pinning run=$run tool=$tool place=$place"
      case $place in
        free)  tset="";                 eset="";                     env_cores="" ;;
        split) tset="taskset -c 12-23,36-47"; eset="taskset -c 0-11,24-35"; env_cores="0-11,24-35" ;;
        same)  tset="taskset -c 0-11,24-35";  eset="taskset -c 0-11,24-35"; env_cores="0-11,24-35" ;;
      esac
      pid=""
      if [ "$kind" != none ]; then $tset $STRESS $kind $n 120 & pid=$!; sleep 2; fi
      EXPERT_PIN_MODE=set EXPERT_CORES=$env_cores $eset $B --run $run --tag "$tool|$place" --csv $OUT
      [ -n "$pid" ] && kill $pid 2>/dev/null && wait $pid 2>/dev/null || true
    done
  done
done
log "done"
