#!/usr/bin/env bash
# How much decoding slows a tool (R3): bench/tool_under_decode.py on one GPU and one NUMA node, as
# bench/tool_slowdown.sh runs its reverse. Arguments go to the .py (--apart N, --quick, --engine mock).
#   cp -r bench/toy_repos/c_build $JOB_DIR/c_build
#   TOOL_BUILD_DIR=$JOB_DIR/c_build bash bench/tool_under_decode.sh --out $JOB_DIR/x.csv [--apart 4]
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
[ "$mock" = 1 ] || source "$REPO_DIR/bench/gpu.sh"   # one GPU of GPU_MODEL: sets gpu_note
source "$REPO_DIR/bench/pin.sh"     # one NUMA node: sets pin, pin_note, CORES
echo "# $(date -Iseconds) on $(hostname), repo $(git -C "$REPO_DIR" rev-parse --short HEAD), $pin_note, GPU ${gpu_note:-none}"
${pin[@]+"${pin[@]}"} "$PY" "$REPO_DIR/bench/tool_under_decode.py" "$@"
