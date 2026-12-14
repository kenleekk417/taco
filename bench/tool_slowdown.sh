#!/usr/bin/env bash
# Decision-gate measurement (issue #3): HybriMoE decode speed with a tool running at the same time.
# Settings: configs/tool_slowdown.yaml. Output: results/<date>_tool_slowdown[_k].csv (never
# overwritten), log in $JOB_DIR when it is set (bench/run_queue.sh), else in $WORK/logs/, plot in
# paper/figures/ via scripts/plot_tool_slowdown.py.
#
#   bash bench/tool_slowdown.sh                  # full sweep (plus model loading)
#   bash bench/tool_slowdown.sh --quick          # 1 round, 16 tokens: check that everything runs
#   bash bench/tool_slowdown.sh --engine mock    # no GPU, no model: check the harness only
# HybriMoE and the tool use one NUMA node, CPUs and memory (bench/pin.sh): NUMA_NODE, default 0, and
# CORES, default all CPUs of that node (devbox node 0, where the GPUs attach: 0-11,24-35; "all" = 12).
#   NUMA_NODE=none CORES=0-11,24-35 TOOL_CORES="same 12-23,36-47" bash bench/tool_slowdown.sh
#                                                # reference only (issue #3): the tool on the other node
# The GPU (bench/gpu.sh): one of model GPU_MODEL (default RTX 3090); without CUDA_VISIBLE_DEVICES (an
# nvidia-smi index) the one with the most free memory, at least MIN_FREE_MIB (default 8192).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$HOME/taco-work}"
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
for placement in ${TOOL_CORES:-same}; do
    case "$placement" in
        same) ;;
        node*) ;;   # the other socket on purpose (bench/tool_slowdown.py tool_argv)
        *) pin_require_on_node TOOL_CORES "$placement" ;;
    esac
done

base="$REPO_DIR/results/$(date +%F)_tool_slowdown"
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
    echo "# $pin_note  TOOL_CORES=${TOOL_CORES:-same as CORES}"
    [ -z "$pin_mem_note" ] || echo "# $pin_mem_note"
    [ -z "$pin_mem_warning" ] || echo "# $pin_mem_warning"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null || true
    lscpu | head -20
    uptime
} >"$logf"

echo "writing $out (log: $logf)"
${pin[@]+"${pin[@]}"} "$PY" "$REPO_DIR/bench/tool_slowdown.py" --out "$out" "$@" 2>&1 | tee -a "$logf"
"$PY" "$REPO_DIR/scripts/plot_tool_slowdown.py" "$out" 2>&1 | tee -a "$logf" \
    || echo "plot failed (the CSV is fine)" >&2
