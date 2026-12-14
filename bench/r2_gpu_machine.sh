#!/usr/bin/env bash
# What this machine's GPU side can do (R2, issue #50 section 5). Settings: configs/r2_gpu_machine.yaml.
#   1. pcie   copy speed between pinned host memory and the GPU, each direction and both at once
#   2. kv     offload_kv / prefetch_kv of 8k- and 32k-token sessions through the real GpuSide,
#             for several copy chunk sizes, with the GPU idle and busy (no model needed)
#   3. check  a reference with scripts/generate_tokens.py, then src/gpu/check_gpu_side.py on the
#             real model: KV round trips, resize during decode, 1,000-cycle leak check
#
#   bash bench/r2_gpu_machine.sh            # about 20 minutes; CSVs in results/
#   bash bench/r2_gpu_machine.sh --smoke    # a few minutes, to see that every step runs; its
#                                           # CSVs go next to the log and are not measurements
#   STEPS="pcie kv" bash bench/r2_gpu_machine.sh       # only some steps (no model for these two)
#   GPU_MODEL="RTX 5070" bash bench/r2_gpu_machine.sh --smoke    # dry run on another GPU model
#   CHECK_ARGS=--free_weights bash bench/r2_gpu_machine.sh   # a 12 GB GPU with a HybriMoE that
#                                           # still keeps the expert weights on the GPU after loading
#
# The GPU. One GPU with nothing else on it: another job on the GPU changes the copy speeds.
# - GPU_MODEL (default "RTX 3090", the model the golden outputs were made on): the GPU's name must
#   contain it, or the script stops before it measures anything. GPU_MODEL= accepts any GPU.
# - CUDA_VISIBLE_DEVICES picks the GPU, as an nvidia-smi index. Default: the GPU_MODEL card with
#   the most free memory.
# - CUDA_DEVICE_ORDER is set to PCI_BUS_ID unless it is set already. CUDA numbers GPUs fastest
#   first by default and nvidia-smi by PCI bus, so on a machine with two GPU models an nvidia-smi
#   index could otherwise be another card in CUDA.
# CPUs and memory are one NUMA node (bench/pin.sh: NUMA_NODE, CORES), which should be the node the
# GPU is attached to. Step 3 needs GGUF_PATH and HYBRIMOE_DIR, as scripts/generate_tokens.py does.
#
# Output. The log goes to $JOB_DIR when it is set (bench/run_queue.sh sets it, so the log stays with
# the job's results), else to $WORK/logs. The script ends with one line per step (PASS/FAIL) and
# exits 1 if a step failed; the steps after a failed one still run.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$HOME/taco-work}"
if [ -z "${CONDA_PREFIX:-}" ] && [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$WORK/hybrimoe_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$WORK/hybrimoe_env.sh"
    set -u
fi

smoke=0
for a in "$@"; do
    case "$a" in
        --smoke|--quick) smoke=1 ;;
        *) echo "unknown argument: $a (only --smoke)" >&2; exit 2 ;;
    esac
done
STEPS="${STEPS:-pcie kv check}"
for s in $STEPS; do
    case "$s" in pcie|kv|check) ;; *) echo "STEPS: unknown step '$s' (pcie, kv, check)" >&2; exit 2 ;; esac
done

PY="${PYTHON:-$(command -v python || command -v python3)}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"   # an nvidia-smi index is then the same GPU in CUDA
GPU_MODEL="${GPU_MODEL-RTX 3090}"                             # GPU_MODEL= (empty) accepts any GPU
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits \
        | awk -F', ' -v model="$GPU_MODEL" '(model == "" || index($2, model)) {
              free=$4-$3; if (free>best) {best=free; idx=$1}} END {if (best>=8192) print idx}')"
    if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
        echo "no ${GPU_MODEL:-GPU} with 8 GiB free right now: try later, set CUDA_VISIBLE_DEVICES," \
             "or GPU_MODEL for another model (GPU_MODEL= accepts any)" >&2
        exit 1
    fi
fi
export CUDA_VISIBLE_DEVICES
# The GPU that torch really uses. Stop here rather than measure another card than the one meant.
gpu_name="$("$PY" -c 'import torch; print(torch.cuda.get_device_name(0))' 2>/dev/null || true)"
if [ -z "$gpu_name" ]; then
    echo "torch sees no GPU with CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi
if [ -n "$GPU_MODEL" ] && [[ "$gpu_name" != *"$GPU_MODEL"* ]]; then
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES is a '$gpu_name', not a '$GPU_MODEL'." \
         "Pick another GPU, or set GPU_MODEL (GPU_MODEL= accepts any)." >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$REPO_DIR/bench/pin.sh"     # one NUMA node: sets pin, pin_note, CORES

# Settings: the YAML, with the `smoke` part laid over it for --smoke. One shell variable per value.
eval "$("$PY" - "$REPO_DIR/configs/r2_gpu_machine.yaml" "$smoke" <<'EOF'
import sys
import yaml

cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
if sys.argv[2] == "1":
    for part, values in cfg["smoke"].items():
        cfg[part].update(values)


def words(v):
    return " ".join(str(x) for x in v) if isinstance(v, list) else str(v)


print(f"CACHE_SIZE={cfg['cache_size']} PREFETCH_SIZE={cfg['prefetch_size']}")
for part in ("pcie", "kv_move", "check"):
    for key, value in cfg[part].items():
        print(f"{part.upper()}_{key.upper()}='{words(value)}'")
EOF
)"

logdir="${JOB_DIR:-$WORK/logs}"     # in a queue the log stays with the job's results
mkdir -p "$logdir"
if [ "$smoke" = 1 ]; then
    base="$logdir/$(date +%F)_r2_smoke"; note=" (SMOKE: not measurements)"
else
    base="$REPO_DIR/results/$(date +%F)_r2"; note=""
fi
tag=""; k=2
while [ -e "${base}_pcie$tag.csv" ] || [ -e "${base}_kv_move$tag.csv" ]; do tag="_$k"; k=$((k + 1)); done
pcie_csv="${base}_pcie$tag.csv"
kv_csv="${base}_kv_move$tag.csv"
logf="$logdir/$(basename "$base")_gpu_machine$tag.log"
ref="$(mktemp "${TMPDIR:-/tmp}/r2_ref_XXXXXX.jsonl")"
trap 'rm -f "$ref" "$ref.err"' EXIT

{
    echo "# $(date -Iseconds) on ${MACHINE:-$(hostname)}  smoke=$smoke  steps: $STEPS"
    echo "# repo $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')" \
         " hybrimoe $(git -C "${HYBRIMOE_DIR:-/nonexistent}" rev-parse --short HEAD 2>/dev/null || echo '?')"
    echo "# CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER): torch uses '$gpu_name'"
    echo "# $pin_note"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,pcie.link.gen.current,pcie.link.width.current \
        --format=csv 2>/dev/null || true
    uptime
} | tee "$logf"

declare -A status
run() {  # run <step> <command...>: output to the log and the terminal, remember PASS or FAIL
    local step="$1"; shift
    echo "== $step: $*" | tee -a "$logf"
    if "$@" 2>&1 | tee -a "$logf"; then status[$step]=PASS; else status[$step]=FAIL; fi
}
pinned() { ${pin[@]+"${pin[@]}"} "$@"; }

for step in $STEPS; do
    case "$step" in
    pcie)
        run pcie pinned "$PY" "$REPO_DIR/bench/pcie_bandwidth.py" --out "$pcie_csv" \
            --total_mib "$PCIE_TOTAL_MIB" --chunks_mib "$PCIE_CHUNKS_MIB" --runs "$PCIE_RUNS"
        ;;
    kv)
        # shellcheck disable=SC2086  (the lists are meant to split into words)
        run kv pinned "$PY" "$REPO_DIR/src/gpu/bench_kv_move.py" --out "$kv_csv" \
            --tokens $KV_MOVE_TOKENS --chunk_mb $KV_MOVE_CHUNK_MB --reps "$KV_MOVE_REPS"
        ;;
    check)
        model=(--cache_size "$CACHE_SIZE" --prefetch_size "$PREFETCH_SIZE" --max_new_tokens "$CHECK_MAX_NEW_TOKENS")
        echo "== check: reference tokens with scripts/generate_tokens.py" | tee -a "$logf"
        if head -n "$CHECK_PROMPTS" "$REPO_DIR/tests/golden/prompts.jsonl" \
                | pinned "$PY" "$REPO_DIR/scripts/generate_tokens.py" "${model[@]}" >"$ref" 2>"$ref.err"; then
            cat "$ref.err" >>"$logf"
            check_gpu_side() {  # its report is on stderr; stdout is only the text HybriMoE prints
                # shellcheck disable=SC2086
                pinned "$PY" "$REPO_DIR/src/gpu/check_gpu_side.py" --ref "$ref" "${model[@]}" \
                    --cycles "$CHECK_CYCLES" --resize_runs "$CHECK_RESIZE_RUNS" ${CHECK_ARGS:-} 2>&1 >/dev/null
            }
            run check check_gpu_side
        else
            status[check]=FAIL
            cat "$ref.err" >>"$logf"
            echo "generate_tokens.py failed; the end of its output (all of it is in $logf):"
            tail -n 15 "$ref.err"
        fi
        ;;
    esac
done

failed=0
{
    echo "== r2_gpu_machine on ${MACHINE:-$(hostname)}, GPU $CUDA_VISIBLE_DEVICES ($gpu_name), $pin_note$note"
    for step in $STEPS; do
        case "$step" in pcie) what="$pcie_csv" ;; kv) what="$kv_csv" ;; *) what="src/gpu/check_gpu_side.py" ;; esac
        echo "${status[$step]:-FAIL}  $step  $what"
    done
    echo "log: $logf"
} | tee -a "$logf"
for step in $STEPS; do [ "${status[$step]:-FAIL}" = PASS ] || failed=1; done
exit "$failed"
