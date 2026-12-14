#!/usr/bin/env bash
# One CPU MoE layer timed call by call next to the agent trace's real tools (bench/expert_under_tools.py),
# under bench/pin.sh (one NUMA node), as bench/shared_vs_partitioned.sh. Arguments go to the .py.
#   T=$(mktemp -d) && cp -r bench/toy_repos/c_build $T/c_build
#   bash bench/expert_under_tools.sh --repo $T/c_build --csv $JOB_DIR/x.csv [--placement apart]; rm -rf $T
# Keep the copies out of $JOB_DIR: everything there is committed with the results.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
USER="${USER:-$(id -un)}"
WORK="${WORK:-$HOME/taco-work}"
if [ -z "${CONDA_PREFIX:-}" ] && [ -f "$WORK/hybrimoe_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$WORK/hybrimoe_env.sh"
    set -u
fi
PY="${PYTHON:-$(command -v python || command -v python3)}"
# shellcheck disable=SC1091
source bench/pin.sh
MACHINE="${MACHINE:-$(hostname -s 2>/dev/null || hostname)}"
export MACHINE
echo "pin: $pin_note"
${pin[@]+"${pin[@]}"} "$PY" bench/expert_under_tools.py ${EXT:+--ext "$EXT"} "$@"
