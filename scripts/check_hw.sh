#!/usr/bin/env bash
# Hardware check for the TACO project.
# Usage:  bash scripts/check_hw.sh            (checks free disk in $HOME)
#         bash scripts/check_hw.sh $HOME/taco-work (checks free disk there)
# Prints a summary block and a tier (A/B/C). Paste the block into the hardware survey issue.
# Standard: docs/hardware.md

DISK_DIR="${1:-$HOME}"
OS="$(uname -s)"; ARCH="$(uname -m)"
WSL="no"; CPU="?"; PHYS=0; LOGICAL=0; RAM_GB=0; AVX2="no"; AVX512="no"; AMX="no"; NUMA=1
GPU="none"; VRAM_GB=0; DRIVER="-"

if [ "$OS" = "Linux" ]; then
  grep -qi microsoft /proc/version 2>/dev/null && WSL="yes"
  CPU="$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')"
  LOGICAL="$(grep -c ^processor /proc/cpuinfo)"
  if command -v lscpu >/dev/null; then
    PHYS="$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' ')"
    NUMA="$(lscpu | awk -F: '/^NUMA node\(s\)/{gsub(/ /,"",$2); print $2}')"; NUMA="${NUMA:-1}"
  fi
  [ "${PHYS:-0}" -gt 0 ] || PHYS="$LOGICAL"
  RAM_GB="$(awk '/MemTotal/{printf "%d", $2/1048576+0.5}' /proc/meminfo)"
  FLAGS="$(grep -m1 '^flags' /proc/cpuinfo)"
  echo "$FLAGS" | grep -qw avx2 && AVX2="yes"
  echo "$FLAGS" | grep -qw avx512f && AVX512="yes"
  echo "$FLAGS" | grep -qw amx_tile && AMX="yes"
elif [ "$OS" = "Darwin" ]; then
  CPU="$(sysctl -n machdep.cpu.brand_string)"
  PHYS="$(sysctl -n hw.physicalcpu)"; LOGICAL="$(sysctl -n hw.logicalcpu)"
  RAM_GB="$(( $(sysctl -n hw.memsize) / 1073741824 ))"
fi

if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  LINE="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)"
  GPU="$(echo "$LINE" | cut -d, -f1 | sed 's/^ *//')"
  VRAM_GB="$(echo "$LINE" | cut -d, -f2 | awk '{printf "%d", $1/1024+0.5}')"
  DRIVER="$(echo "$LINE" | cut -d, -f3 | sed 's/^ *//')"
  GPU_COUNT="$(nvidia-smi -L | wc -l | tr -d ' ')"
  if [ "$GPU_COUNT" -gt 1 ]; then
    GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | sed 's/NVIDIA GeForce //;s/NVIDIA //' | sort | uniq -c | sort -nr | awk '{n=$1; $1=""; sub(/^ /,""); printf "%s%dx %s", (NR>1?" + ":""), n, $0}')"
  fi
fi
DRIVER_MAJOR="${DRIVER%%.*}"; case "$DRIVER_MAJOR" in ''|*[!0-9]*) DRIVER_MAJOR=0;; esac

ALLOC="whole machine"
if [ -n "$SLURM_JOB_ID" ]; then
  ALLOC="Slurm job $SLURM_JOB_ID: $(nproc 2>/dev/null) CPUs usable, GPUs ${CUDA_VISIBLE_DEVICES:-none}"
elif [ "$OS" = "Linux" ] && [ "$(nproc 2>/dev/null)" != "$LOGICAL" ]; then
  ALLOC="$(nproc) of $LOGICAL CPUs usable (cgroup/affinity limit)"
fi
LOAD="$(uptime | sed 's/.*load average[s]*: //')"
USERS="$(who 2>/dev/null | awk '{print $1}' | sort -u | wc -l | tr -d ' ')"

DISK_GB="$(df -Pk "$DISK_DIR" 2>/dev/null | awk 'NR==2{printf "%d", $4/1048576}')"; DISK_GB="${DISK_GB:-0}"

PY="none"; TORCH="-"
if command -v python3 >/dev/null; then
  PY="$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')"
  TORCH="$(python3 - <<'EOF' 2>/dev/null
try:
    import torch
    cuda = torch.cuda.is_available()
    msg = f"{torch.__version__}, cuda={'yes' if cuda else 'no'}"
    if cuda:
        import time
        n = 256 << 20
        h = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        d = torch.empty(n, dtype=torch.uint8, device="cuda")
        d.copy_(h); torch.cuda.synchronize()
        t = time.time()
        for _ in range(10): d.copy_(h, non_blocking=True)
        torch.cuda.synchronize()
        msg += f", pinned H2D {10*n/(time.time()-t)/1e9:.1f} GB/s"
    print(msg)
except ImportError:
    print("not installed")
EOF
)"
fi

# ---- tier ----
REASONS=""
x86=no; [ "$ARCH" = "x86_64" ] && x86=yes
cpu_ok=no
[ "$OS" = "Linux" ] && [ "$x86" = yes ] && [ "$AVX2" = yes ] && [ "$PHYS" -ge 8 ] && [ "$RAM_GB" -ge 16 ] && [ "$DISK_GB" -ge 30 ] && cpu_ok=yes
gpu_ok=no
[ "$VRAM_GB" -ge 6 ] && [ "$DRIVER_MAJOR" -ge 525 ] && gpu_ok=yes

if [ "$cpu_ok" = yes ] && [ "$gpu_ok" = yes ]; then
  TIER="A"; FIT="runs the full model: R1, R2 development (and R3, R4, R5)"
elif [ "$cpu_ok" = yes ]; then
  TIER="B"; FIT="CPU-side development without GPU: R1 unit tests, R3, R4 scripts, R5"
else
  TIER="C"; FIT="light work: R3 (mocks), R4 scripts/plots, R5; real runs on devbox"
fi
[ "$OS" != "Linux" ] && REASONS="$REASONS not-Linux"
[ "$x86" != yes ] && REASONS="$REASONS not-x86"
[ "$OS" = "Linux" ] && [ "$AVX2" != yes ] && REASONS="$REASONS no-AVX2"
[ "$PHYS" -lt 8 ] && REASONS="$REASONS cores<8"
[ "$RAM_GB" -lt 16 ] && REASONS="$REASONS RAM<16GB"
[ "$DISK_GB" -lt 30 ] && REASONS="$REASONS disk<30GB"
[ "$GPU" = none ] && REASONS="$REASONS no-NVIDIA-GPU"
[ "$GPU" != none ] && [ "$VRAM_GB" -lt 6 ] && REASONS="$REASONS VRAM<6GB"
[ "$GPU" != none ] && [ "$DRIVER_MAJOR" -lt 525 ] && REASONS="$REASONS driver<525"
[ "$WSL" = yes ] && REASONS="$REASONS WSL(pinned-memory-limits)"

cat <<EOF
===== TACO hardware check =====
host       : $(hostname -s) ($OS $ARCH, WSL: $WSL)
cpu        : $CPU
cores      : $PHYS physical / $LOGICAL logical, NUMA nodes: $NUMA
allocation : $ALLOC
load       : $LOAD (users logged in: $USERS)
isa        : AVX2 $AVX2, AVX-512 $AVX512, AMX $AMX
ram        : ${RAM_GB} GB
gpu        : $GPU, ${VRAM_GB} GB, driver $DRIVER
disk free  : ${DISK_GB} GB in $DISK_DIR
python     : $PY, torch: $TORCH
TIER       : $TIER  -> $FIT
missing    :${REASONS:- nothing}
===============================
EOF
