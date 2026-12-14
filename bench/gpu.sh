# One GPU for every run that loads the model. Source this file from a bench/*.sh script (not for
# --engine mock) once PY is set. It sets and exports
#   CUDA_VISIBLE_DEVICES  the GPU, as an nvidia-smi index
#   CUDA_DEVICE_ORDER     PCI_BUS_ID, unless it is set already
# and sets gpu_note, one line for the run log with the name torch reports for that GPU.
#
#   GPU_MODEL="RTX 3090"    the GPU's name must contain this. Default: the model the golden outputs
#                           were made on (tests/golden/README.md); token outputs differ between GPU
#                           models. GPU_MODEL= accepts any GPU.
#   CUDA_VISIBLE_DEVICES=4  the GPU, as an nvidia-smi index. Default: the GPU_MODEL card with the most
#                           free memory, if it has MIN_FREE_MIB
#   MIN_FREE_MIB=8192       free GPU memory needed to pick a GPU (bench/sweep.py also waits for it)
#
# CUDA numbers GPUs fastest first by default, nvidia-smi by PCI bus. On a machine with two GPU models
# (devbox: RTX 4090 and RTX 3090; R5's server: RTX 3090 and A30, issue #50) an nvidia-smi index can
# then be another card in CUDA. PCI_BUS_ID makes them the same, also for bench/sweep.py, which reads
# the free memory with nvidia-smi -i. If no such GPU has room, or torch reports another model, this
# prints why and exits 1 before anything is measured.

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
GPU_MODEL="${GPU_MODEL-RTX 3090}"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    gpu_list="$(nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)" \
        || gpu_list=""
    CUDA_VISIBLE_DEVICES="$(printf '%s\n' "$gpu_list" \
        | awk -F', ' -v model="$GPU_MODEL" -v need="${MIN_FREE_MIB:-8192}" '
            NF >= 4 && (model == "" || index($2, model)) {
                free = $4 - $3; if (idx == "" || free > best) {best = free; idx = $1} }
            END {if (idx != "" && best >= need) print idx}')"
    if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
        echo "no ${GPU_MODEL:-GPU} with ${MIN_FREE_MIB:-8192} MiB free right now: try later, set" \
             "CUDA_VISIBLE_DEVICES, or set GPU_MODEL for another model (GPU_MODEL= accepts any)" >&2
        exit 1
    fi
fi
export CUDA_VISIBLE_DEVICES
gpu_name="$("$PY" -c 'import torch; print(torch.cuda.get_device_name(0))' 2>/dev/null)" || gpu_name=""
if [ -z "$gpu_name" ]; then
    echo "torch ($PY) sees no GPU with CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi
if [ -n "$GPU_MODEL" ] && [[ "$gpu_name" != *"$GPU_MODEL"* ]]; then
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES is a '$gpu_name', not a '$GPU_MODEL': pick another" \
         "GPU, or set GPU_MODEL (GPU_MODEL= accepts any)" >&2
    exit 1
fi
gpu_note="CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER), torch: $gpu_name"
