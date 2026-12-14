#!/usr/bin/env bash
# Weekly smoke test (issue #11): one trace, 2 sessions, all flags on; see bench/smoke_test.py.
# Settings: configs/smoke_test.yaml. Output in $JOB_DIR when it is set (bench/run_queue.sh sets it, so
# the files come back with the job's results), else in $WORK/logs/: the event log
# <date>_smoke[_k].jsonl with the driver's .diag.json next to it, the report .md (bring it to the
# Saturday meeting) and the run log .log. Each session's copy of the toy repo is a temporary folder
# of the driver (under $TMPDIR), new for every run.
#
#   bash bench/smoke_test.sh                  # real model; about one model load + a few minutes
#   bash bench/smoke_test.sh --engine mock    # no GPU, no model: checks the harness only
#   CORES=0-11,24-35 CUDA_VISIBLE_DEVICES=4 bash bench/smoke_test.sh
# The model and the tools run on one NUMA node, CPUs and memory (bench/pin.sh): NUMA_NODE, default 0.
# The GPU (bench/gpu.sh): one of model GPU_MODEL (default RTX 3090, as for golden); without
# CUDA_VISIBLE_DEVICES (an nvidia-smi index) the one with the most free memory, at least MIN_FREE_MIB.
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

logdir="${JOB_DIR:-$WORK/logs}"     # in a queue the files stay with the job's results
mkdir -p "$logdir"
base="$logdir/$(date +%F)_smoke"
[ "$mock" = 1 ] && base="${base}_mock"
out="$base"; k=2
while [ -e "$out.jsonl" ] || [ -e "$out.md" ]; do out="${base}_$k"; k=$((k + 1)); done

{
    echo "# $(date -Iseconds) on $(hostname)"
    echo "# repo $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')  args: $*"
    echo "# GPU: ${gpu_note:-none (mock engine)}"
    echo "# $pin_note"
    [ -z "$pin_mem_note" ] || echo "# $pin_mem_note"
    [ -z "$pin_mem_warning" ] || echo "# $pin_mem_warning"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null || true
    uptime
} >"$out.log"

echo "event log $out.jsonl, report $out.md"
${pin[@]+"${pin[@]}"} "$PY" "$REPO_DIR/bench/smoke_test.py" --log "$out.jsonl" --report "$out.md" \
    "$@" 2>&1 | tee -a "$out.log"
exit "${PIPESTATUS[0]}"
