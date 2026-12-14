#!/usr/bin/env bash
# Shared vs partitioned CPU cores while a tool runs (R1, issue #8 step 6), one NUMA node. One
# command, for the run queue (bench/run_queue.sh):
#
#   bash bench/shared_vs_partitioned.sh            # full: 5 rounds, tools cpu and vm, about 25 min
#   bash bench/shared_vs_partitioned.sh --smoke    # 1 round, cpu tool, short conditions: about 1 min
#   bash bench/shared_vs_partitioned.sh --plan     # placements and checks only, nothing runs
#
# Runs src/cpu/shared_vs_partitioned.py under bench/pin.sh (NUMA_NODE, CORES; with
# `env MACHINE_CONFIG=r5` in the queue they come from configs/machines/r5.yaml). All placements
# use the CPUs of that one node: shared = experts and tool on all of them, partitioned = experts on
# the first half of the physical cores, tool on the other half, siblings (if the CPUs have SMT) =
# experts on one CPU of each first-half core, tool on the hyperthread siblings of those cores.
# Same expert threads and tool workers in all.
#
# Output (in $JOB_DIR under bench/run_queue.sh, else results/), never overwritten:
#   <date>_r1_shared_vs_partitioned_<machine>[_smoke].csv   one row per round, tool, placement, condition
#   <date>_r1_shared_vs_partitioned_<machine>[_smoke].md    the summary table (medians over rounds)
#
# Settings: EXPERT_THREADS, TOOL_WORKERS (defaults: see the .py docstring), ROUNDS, TOOLS ("cpu,vm"),
# EXPERTS (CPU experts per layer, default 2; HSS gives decode 1, or 2 when nothing is cached),
# EXT (folder with cpuinfer_ext*.so if it is not installed in the env), PYTHON.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
USER="${USER:-$(id -un)}"
WORK="${WORK:-$HOME/taco-work}"

mode=full
for a in "$@"; do
    case "$a" in
        --smoke) mode=smoke ;;
        --plan) mode=plan ;;
        *) echo "usage: bash bench/shared_vs_partitioned.sh [--smoke | --plan]" >&2; exit 2 ;;
    esac
done

if [ -z "${CONDA_PREFIX:-}" ] && [ -f "$WORK/hybrimoe_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$WORK/hybrimoe_env.sh"
    set -u
fi
PY="${PYTHON:-$(command -v python || command -v python3)}"

# shellcheck disable=SC1091
source bench/pin.sh                         # sets pin, pin_note and CORES (all CPUs of the node if unset)
MACHINE="${MACHINE:-$(hostname -s 2>/dev/null || hostname)}"
export MACHINE
echo "pin: $pin_note"

args=(${EXT:+--ext "$EXT"} ${EXPERTS:+--experts "$EXPERTS"} ${EXPERT_THREADS:+--expert-threads "$EXPERT_THREADS"}
      ${TOOL_WORKERS:+--tool-workers "$TOOL_WORKERS"})
case "$mode" in
    plan)  exec ${pin[@]+"${pin[@]}"} "$PY" src/cpu/shared_vs_partitioned.py --plan "${args[@]}" ;;
    smoke) args+=(--rounds "${ROUNDS:-1}" --tools "${TOOLS:-cpu}" --tool-seconds 3 --alone-s 2 --layers 2) ;;
    full)  args+=(--rounds "${ROUNDS:-5}" --tools "${TOOLS:-cpu,vm}") ;;
esac

out_dir="${JOB_DIR:-results}"
mkdir -p "$out_dir"
suffix="$MACHINE"; [ "$mode" = smoke ] && suffix="${suffix}_smoke"
base="$out_dir/$(date +%F)_r1_shared_vs_partitioned_${suffix}"
csv="$base.csv"; k=2
while [ -e "$csv" ]; do csv="${base}_$k.csv"; k=$((k + 1)); done

echo "shared vs partitioned on $MACHINE ($mode), commit $(git rev-parse --short HEAD 2>/dev/null || echo '?') -> $csv"
${pin[@]+"${pin[@]}"} "$PY" src/cpu/shared_vs_partitioned.py "${args[@]}" --machine "$MACHINE" --csv "$csv"
"$PY" src/cpu/shared_vs_partitioned.py --summary "$csv" | tee "${csv%.csv}.md"
echo "wrote $csv, ${csv%.csv}.md"
