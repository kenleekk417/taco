#!/usr/bin/env bash
# Shared runner for the scaling sweeps (issue #11); start it through bench/sweep_cores.sh or
# bench/sweep_gpu_mem.sh. Settings: configs/sweep_<name>.yaml. Output: results/<date>_sweep_<name>.csv
# (never overwritten), log in $JOB_DIR when it is set (bench/run_queue.sh), else in $WORK/logs/.
# Same environment handling as bench/tool_slowdown.sh.
#
#   bash bench/run_sweep.sh <name> [bench/sweep.py arguments]
#   NUMA_NODE=0 ...           HybriMoE and the tools use this NUMA node only, CPUs and memory (bench/pin.sh)
#   CORES=0-11,24-35 ...      CPUs inside that node; default: all of them (devbox node 0: 0-11,24-35)
#   CUDA_VISIBLE_DEVICES=4 ... GPU to use, an nvidia-smi index; default: the GPU_MODEL card (default
#                             RTX 3090) with the most free memory, if it has MIN_FREE_MIB (bench/gpu.sh)
#   MIN_FREE_MIB=8192 ...     sweep.py also waits for this much free GPU memory before each point
set -euo pipefail
name="${1:?usage: run_sweep.sh <cores|gpu_mem> [args]}"; shift
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$HOME/taco-work}"
cfg="$REPO_DIR/configs/sweep_${name}.yaml"
[ -f "$cfg" ] || { echo "no config $cfg" >&2; exit 1; }
if [ -z "${CONDA_PREFIX:-}" ] && [ -f "$WORK/hybrimoe_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$WORK/hybrimoe_env.sh"
    set -u
fi
PY="${PYTHON:-$(command -v python || command -v python3)}"

mock=0
for a in "$@"; do [ "$a" = mock ] && mock=1; done

# shellcheck disable=SC1091
[ "$mock" = 1 ] || source "$REPO_DIR/bench/gpu.sh"   # one GPU of GPU_MODEL: sets gpu_note
# shellcheck disable=SC1091
source "$REPO_DIR/bench/pin.sh"     # one NUMA node: sets pin, pin_note, pin_mem_note, CORES

base="$REPO_DIR/results/$(date +%F)_sweep_${name}"
[ "$mock" = 1 ] && base="${base}_mock"
for a in "$@"; do [ "$a" = --quick ] && base="${base}_quick"; done
out="$base.csv"; k=2
while [ -e "$out" ]; do out="${base}_$k.csv"; k=$((k + 1)); done
logdir="${JOB_DIR:-$WORK/logs}"     # in a queue the log stays with the job's results
mkdir -p "$logdir"
logf="$logdir/$(basename "${out%.csv}").log"

{
    echo "# $(date -Iseconds) on $(hostname)"
    echo "# repo $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')  args: $*"
    echo "# nproc $(nproc) / $(nproc --all), affinity $(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
    echo "# GPU: ${gpu_note:-none (mock engine)}"
    echo "# $pin_note"
    [ -z "$pin_mem_note" ] || echo "# $pin_mem_note"
    [ -z "$pin_mem_warning" ] || echo "# $pin_mem_warning"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null || true
    lscpu | head -20
    uptime
} >"$logf"

echo "writing $out (log: $logf)"
${pin[@]+"${pin[@]}"} "$PY" "$REPO_DIR/bench/sweep.py" --config "$cfg" --out "$out" "$@" 2>&1 | tee -a "$logf"
exit "${PIPESTATUS[0]}"
