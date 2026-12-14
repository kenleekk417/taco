#!/usr/bin/env bash
# CPU cost model on this machine (R1, issue #50 section 5): time one MoE layer of HybriMoE's CPU
# kernel against compute threads, experts and tokens, then fit cost = coef * experts * tokens +
# intercept per thread count (src/cpu/fit_cost_model.py). One command, for the run queue:
#
#   bash bench/cost_model.sh            # full: 3 rounds, about 30 min on a 10-core node
#   bash bench/cost_model.sh --smoke    # 1 round, 2 thread counts, few iterations: about 1 min
#
# Runs on one NUMA node through bench/pin.sh (NUMA_NODE, CORES; with `env MACHINE_CONFIG=r5` in the
# queue they come from configs/machines/r5.yaml). Every thread count is a fresh process, because the
# pool size is fixed when CPUInfer is created.
#
# Output (in $JOB_DIR under bench/run_queue.sh, else results/):
#   <date>_r1_thread_scaling_<machine>[_smoke].csv   one row per (threads, experts, tokens, round)
#   <date>_r1_cost_table_<machine>[_smoke].json      the fit; copy it to src/cpu/cost_table.json in a PR
#   <date>_r1_cost_model_<machine>[_smoke].txt       machine facts, CPU throttling before and after
#
# Settings: THREADS="1 2 4 ..." (compute threads; default 1 2 4 6 8, the physical cores of the CPU
# set, and all its CPUs minus one), RUNS (default 3), EXT (folder with cpuinfer_ext*.so if it is
# not installed in the env), PYTHON. COST_BENCH replaces src/cpu/bench_cpu_moe.py (tests only).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
USER="${USER:-$(id -un)}"
WORK="${WORK:-$HOME/taco-work}"

smoke=0
for a in "$@"; do
    case "$a" in
        --smoke) smoke=1 ;;
        *) echo "usage: bash bench/cost_model.sh [--smoke]" >&2; exit 2 ;;
    esac
done

if [ -z "${CONDA_PREFIX:-}" ] && [ -f "$WORK/hybrimoe_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$WORK/hybrimoe_env.sh"
    set -u
fi
PY="${PYTHON:-$(command -v python || command -v python3)}"
BENCH="${COST_BENCH:-src/cpu/bench_cpu_moe.py}"

# shellcheck disable=SC1091
source bench/pin.sh                         # sets pin, pin_note and CORES (all CPUs of the node if unset)
MACHINE="${MACHINE:-$(hostname -s 2>/dev/null || hostname)}"

cpus_of() {                                 # CPU list -> one number per line (this shell's CPUs if empty)
    if [ -n "${1:-}" ]; then pin_expand "$1"
    else "$PY" -c 'import os; print("\n".join(map(str, sorted(os.sched_getaffinity(0)))))' 2>/dev/null \
        || seq 0 $(($(getconf _NPROCESSORS_ONLN) - 1)); fi
}
cpu_list="$(cpus_of "${CORES:-}")"
ncpu="$(printf '%s\n' "$cpu_list" | wc -l | tr -d ' ')"
phys="$(for c in $cpu_list; do
    t=/sys/devices/system/cpu/cpu$c/topology
    if [ -r "$t/core_id" ]; then echo "$(cat "$t/physical_package_id"):$(cat "$t/core_id")"; else echo "$c"; fi
done | sort -u | wc -l | tr -d ' ')"
cores_note="${CORES:-$(printf '%s\n' "$cpu_list" | paste -sd, -)}"   # CORES is unset on a one-node machine

if [ "$smoke" = 1 ]; then
    threads="${THREADS:-1 4}"; runs=1
    shape=(--experts 1,6 --tokens 1,4 --iters 40 --warmup 10)
else
    threads="${THREADS:-$(printf '%s\n' 1 2 4 6 8 "$phys" $((ncpu - 1)) | awk '$1 >= 1' | sort -n -u | tr '\n' ' ')}"
    runs="${RUNS:-3}"
    shape=(--experts 1,2,4,6 --tokens 1,4,16)
fi
for t in $threads; do
    [ "$t" -lt "$ncpu" ] || { echo "THREADS: $t compute threads + 1 main thread do not fit $ncpu CPUs ($cores_note)" >&2; exit 2; }
done

out_dir="${JOB_DIR:-results}"
mkdir -p "$out_dir"
suffix="$MACHINE"; [ "$smoke" = 1 ] && suffix="${suffix}_smoke"
base="$out_dir/$(date +%F)_r1"
csv="${base}_thread_scaling_${suffix}.csv"; k=2
while [ -e "$csv" ]; do csv="${base}_thread_scaling_${suffix}_$k.csv"; k=$((k + 1)); done
stem="${csv%.csv}"; stem="${stem/_thread_scaling_/_X_}"
table="${stem/_X_/_cost_table_}.json"
facts="${stem/_X_/_cost_model_}.txt"

throttled() {                               # cgroup v2 cpu.stat of this process: nr_throttled throttled_usec
    local cg; cg="$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null || true)"
    awk '/^nr_throttled|^throttled_usec/ {printf "%s=%s ", $1, $2}' "/sys/fs/cgroup$cg/cpu.stat" 2>/dev/null || echo "n/a"
}
{
    echo "machine   : $MACHINE ($(hostname))"
    echo "commit    : $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
    echo "started   : $(date -Iseconds)"
    echo "cpus      : $cores_note ($ncpu CPUs, $phys physical cores); $pin_note"
    echo "threads   : $threads, rounds $runs, ${shape[*]}"
    echo "load      : $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)"
    echo "cpu.max   : $(cat "/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)/cpu.max" 2>/dev/null || echo n/a)"
    echo "throttled : $(throttled)(before)"
    echo "cpu       : $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)"
    echo "vnni      : $(grep -q avx512_vnni /proc/cpuinfo 2>/dev/null && echo yes || echo no)"
} >"$facts"

echo "cost model on $MACHINE: compute threads $threads, $runs round(s), CPUs $cores_note -> $csv"
for run in $(seq 0 $((runs - 1))); do
    for t in $threads; do
        echo "[$(date +%T)] round $run, $t compute threads"
        ${pin[@]+"${pin[@]}"} "$PY" "$BENCH" ${EXT:+--ext "$EXT"} --cpu-infer $((t + 1)) --mode layer \
            "${shape[@]}" --run "$run" --tag "machine=$MACHINE cores=$cores_note" --csv "$csv"
    done
done
echo "throttled : $(throttled)(after)" >>"$facts"
echo "finished  : $(date -Iseconds)" >>"$facts"

"$PY" src/cpu/fit_cost_model.py "$csv" >"$table"
"$PY" - "$table" <<'EOF'
import json, sys
t = json.load(open(sys.argv[1]))["by_compute_threads"]
print("compute threads | coef ms per expert-token | intercept ms | r2")
for p, r in sorted(t.items(), key=lambda x: int(x[0])):
    print(f"{p:>15} | {r['coef_ms_per_expert_token']:>24} | {r['intercept_ms']:>12} | {r['r2']}")
EOF
echo "wrote $csv, $table, $facts"
