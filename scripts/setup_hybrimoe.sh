#!/usr/bin/env bash
# Set up HybriMoE 508a85b + the two patches in third_party/hybrimoe/ and DeepSeek-V2-Lite-Chat Q4_K_M
# on a Linux box with an NVIDIA GPU. Everything goes under $WORK (default $HOME/taco-work; it needs
# 30 GB or more, so point WORK at a local disk if home is small).
#
#   bash scripts/setup_hybrimoe.sh            # all steps; finished steps are skipped on rerun
#   bash scripts/setup_hybrimoe.sh check      # one step: check conda env hybrimoe build model tools envfile smoke
#
# Why each choice is made: scripts/setup_hybrimoe.md.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$HOME/taco-work}"
CONDA_DIR="${CONDA_DIR:-$WORK/miniforge3}"
ENV_DIR="${ENV_DIR:-$WORK/envs/hybrimoe}"
HYBRIMOE_DIR="${HYBRIMOE_DIR:-$WORK/hybrimoe}"
HYBRIMOE_URL="${HYBRIMOE_URL:-https://github.com/PKU-SEC-Lab/HybriMoE.git}"
HYBRIMOE_COMMIT="${HYBRIMOE_COMMIT:-508a85b9a43dff37124370d8816e411e74827803}"
# HybriMoE's code is KTransformers 0.2.3post2, which builds against llama.cpp a94e6ff8 (2024-06-17;
# every KTransformers 0.1.4-0.2.4 tag pins it). HybriMoE's commit a9dc534 "fix submoudle bug" moved
# the pin to 2189fd3b (2025-05-09), whose headers live elsewhere, so the build cannot find
# llama.cpp/ggml-impl.h. We check out the KTransformers pin instead.
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-a94e6ff8774b7c9f950d9545baf0ce35e8d1ed2f}"
# Its own folder: the GGUF loader reads every .gguf file in the folder it is given.
MODEL_DIR="${MODEL_DIR:-$WORK/models/mradermacher-DeepSeek-V2-Lite-Chat-GGUF}"
HF_MODEL_ID="deepseek-ai/DeepSeek-V2-Lite-Chat"          # config + tokenizer only
# The team's file (roles/README.md, 2026-11-16); the README's mzwing repo is gone. The second-state
# file used before 11/16 has the same tensor layout but different values, so it gives other outputs.
GGUF_REPO="mradermacher/DeepSeek-V2-Lite-Chat-GGUF"
GGUF_REV="9ee9f1f8f39f673e1022e176d586aef4228f630d"
GGUF_FILE="DeepSeek-V2-Lite-Chat.Q4_K_M.gguf"
GGUF_SIZE=10364416768
GGUF_SHA256="5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4"
CUDA_VER="${CUDA_VER:-12.4.1}"     # devbox's /opt/cuda is 13.4; torch extensions need the same major as torch
TORCH_VER="${TORCH_VER:-2.4.1}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
FLASH_ATTN_WHL="${FLASH_ATTN_WHL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl}"
AFFINITY_CORES="$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))' 2>/dev/null || nproc --all)"
# devbox's /etc/profile sets OMP_NUM_THREADS=2, so `nproc` says 2 in a login shell although all 48 CPUs
# are usable (no cgroup limit, 11/15). The machine is shared, so builds use at most 8 jobs.
NJOBS="${NJOBS:-$(( AFFINITY_CORES < 8 ? AFFINITY_CORES : 8 ))}"

export CONDA_PKGS_DIRS="$WORK/conda-pkgs" PIP_CACHE_DIR="$WORK/pip-cache" HF_HOME="$WORK/hf"
export TMPDIR="$WORK/tmp"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9}"   # 3090 = 8.6, 4090 = 8.9; no GPU query at build time
mkdir -p "$WORK/logs" "$WORK/tmp" "$WORK/tools/bin"
chmod 700 "$WORK"

log() { printf '\n==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

activate() {
    [ -f "$CONDA_DIR/etc/profile.d/conda.sh" ] || die "conda not installed yet: run the 'conda' step"
    set +u
    # shellcheck disable=SC1091
    source "$CONDA_DIR/etc/profile.d/conda.sh"
    conda activate "$ENV_DIR"
    set -u
    export CUDA_HOME="$ENV_DIR" CUDA_PATH="$ENV_DIR" CUDAToolkit_ROOT="$ENV_DIR"
    export CUDACXX="$ENV_DIR/bin/nvcc" PATH="$ENV_DIR/bin:$WORK/tools/bin:$PATH"
}

step_check() {
    log "machine facts (also saved to $WORK/machine_facts.txt)"
    {
        set +e   # a missing tool should not stop the report
        echo "date: $(date -Iseconds)"; echo "host: $(hostname)"
        echo "usable CPUs (affinity): $AFFINITY_CORES   nproc --all: $(nproc --all)   nproc: $(nproc) (OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset})"
        echo "load: $(cut -d' ' -f1-3 /proc/loadavg)   users: $(who | cut -d' ' -f1 | sort -u | wc -l)"
        echo "affinity: $(taskset -cp $$ 2>/dev/null | sed 's/.*: //')"
        cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup | head -1)"
        for f in cpu.max cpuset.cpus.effective memory.max; do
            [ -r "$cg/$f" ] && echo "cgroup $f: $(cat "$cg/$f")"
        done
        systemctl show "user-$(id -u).slice" -p AllowedCPUs -p CPUQuotaPerSecUSec -p MemoryMax 2>/dev/null | sed 's/^/slice /'
        lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|NUMA node"
        echo "cpu flags: $(grep -o -w 'avx2\|avx512[a-z_0-9]*\|amx[a-z_0-9]*' /proc/cpuinfo | sort -u | tr '\n' ' ')"
        free -g | head -2
        df -h "$WORK" | tail -1
        echo "gcc: $(gcc --version 2>/dev/null | head -1 || echo none)"
        echo "system CUDA: $(ls -d /usr/local/cuda* /opt/cuda* 2>/dev/null | tr '\n' ' ')"
        echo "/opt/cuda nvcc: $(/opt/cuda/bin/nvcc --version 2>/dev/null | tail -1 || echo none)"
        echo "stress-ng: $(command -v stress-ng || echo none)"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null || true
    } | tee "$WORK/machine_facts.txt"
    if [ "$AFFINITY_CORES" -lt 4 ]; then
        warn "only $AFFINITY_CORES usable cores: CPU experts and the tool-slowdown sweep need more (see setup_hybrimoe.md)"
    fi
}

step_conda() {
    if [ -x "$CONDA_DIR/bin/conda" ]; then log "conda: already in $CONDA_DIR"; return; fi
    log "installing Miniforge into $CONDA_DIR"
    curl -fsSL -o "$WORK/tmp/miniforge.sh" \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$WORK/tmp/miniforge.sh" -b -p "$CONDA_DIR"
    rm -f "$WORK/tmp/miniforge.sh"
}

step_env() {
    [ -x "$CONDA_DIR/bin/conda" ] || die "run the 'conda' step first"
    local conda="$CONDA_DIR/bin/conda"
    if [ ! -x "$ENV_DIR/bin/python" ]; then
        log "creating env $ENV_DIR (python 3.11)"
        "$conda" create -y -p "$ENV_DIR" -c conda-forge python=3.11 cmake ninja
    fi
    if [ ! -x "$ENV_DIR/bin/nvcc" ]; then
        log "installing CUDA toolkit $CUDA_VER into the env"
        "$conda" install -y -p "$ENV_DIR" -c "nvidia/label/cuda-$CUDA_VER" cuda-toolkit
    fi
    # nvcc 12.4 accepts host gcc up to 13
    local gmaj
    gmaj="$(gcc -dumpversion 2>/dev/null | cut -d. -f1 || echo 0)"
    if [ "${gmaj:-0}" -lt 9 ] || [ "${gmaj:-0}" -gt 13 ]; then
        if [ ! -x "$ENV_DIR/bin/x86_64-conda-linux-gnu-g++" ]; then
            log "system gcc is ${gmaj:-missing}: installing gcc 12 into the env"
            "$conda" install -y -p "$ENV_DIR" -c conda-forge "gcc_linux-64=12" "gxx_linux-64=12"
        fi
    fi
    activate
    log "installing torch $TORCH_VER (CUDA 12.4 build) and helpers"
    # HybriMoE's setup.py imports wheel.bdist_wheel; keep 2024-era build tools that still have it
    python -m pip install -q "setuptools==75.1.0" "wheel==0.44.0"
    python -m pip install -q "torch==$TORCH_VER" --index-url "$TORCH_INDEX"
    python -m pip install -q packaging -r "$REPO_DIR/requirements.txt"
    # DeepSeek prefill without flashinfer calls flash_attn_func (operators/attention.py:330).
    # Prebuilt wheel: building flash-attn from source on a few cores takes hours.
    python -m pip install -q "$FLASH_ATTN_WHL"
    local tmaj nmaj
    tmaj="$(python -c 'import torch; print(torch.version.cuda.split(".")[0])')"
    nmaj="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')"
    [ "$tmaj" = "$nmaj" ] || die "torch is CUDA $tmaj but nvcc is CUDA $nmaj: extensions will not build"
    log "env ok: torch $(python -c 'import torch; print(torch.__version__)'), nvcc CUDA $nmaj, gcc $(${CXX:-g++} -dumpversion)"
}

step_hybrimoe() {
    if [ ! -d "$HYBRIMOE_DIR/.git" ]; then
        log "cloning $HYBRIMOE_URL"
        git clone "$HYBRIMOE_URL" "$HYBRIMOE_DIR"
    fi
    git -C "$HYBRIMOE_DIR" checkout -q "$HYBRIMOE_COMMIT" || warn "commit $HYBRIMOE_COMMIT not found; staying on $(git -C "$HYBRIMOE_DIR" rev-parse --short HEAD)"
    git -C "$HYBRIMOE_DIR" submodule update --init third_party/pybind11 third_party/llama.cpp
    local lc="$HYBRIMOE_DIR/third_party/llama.cpp"
    if [ "$(git -C "$lc" rev-parse HEAD)" != "$LLAMA_CPP_COMMIT" ]; then
        git -C "$lc" fetch -q origin "$LLAMA_CPP_COMMIT"
        git -C "$lc" checkout -q "$LLAMA_CPP_COMMIT"
        git -C "$lc" clean -ffdxq
    fi
    # Our changes to HybriMoE (third_party/hybrimoe/README.md), in two patches applied in this order:
    # the expert-cache and Triton fixes, then the --cpu_infer flag, core pinning, the runtime thread
    # cap that TACO's CPU side uses and two KLinearMarlin fixes. The patches keep CRLF lines
    # (triton_attention.py uses CRLF; .gitattributes marks *.patch -text).
    if [ "${HYBRIMOE_PATCHES:-1}" = 1 ]; then
        local patch
        for patch in "$REPO_DIR/third_party/hybrimoe/hybrimoe-expert-fixes.patch" \
                     "$REPO_DIR/third_party/hybrimoe/hybrimoe-taco-changes.patch"; do
            if git -C "$HYBRIMOE_DIR" apply --check --reverse "$patch" 2>/dev/null; then
                log "$(basename "$patch") already applied"
            else
                git -C "$HYBRIMOE_DIR" apply "$patch" || die "could not apply $patch"
                log "applied $(basename "$patch") (rebuild with FORCE=1 if HybriMoE was already installed)"
            fi
        done
    fi
    log "HybriMoE at $(git -C "$HYBRIMOE_DIR" rev-parse HEAD), llama.cpp at $(git -C "$lc" rev-parse --short HEAD)"
}

step_build() {
    activate
    [ -d "$HYBRIMOE_DIR" ] || die "run the 'hybrimoe' step first"
    if python -c "import torch, cpuinfer_ext, KTransformersOps" 2>/dev/null; then
        log "build: cpuinfer_ext and KTransformersOps already import; skipping (FORCE=1 to rebuild)"
        [ "${FORCE:-0}" = 1 ] || return 0
    fi
    # ktransformers_ext/CMakeLists.txt:293 links "$CUDA_HOME/lib64/libcudart.so"; conda puts it in lib/.
    [ -e "$ENV_DIR/lib64" ] || ln -s lib "$ENV_DIR/lib64"
    export MAX_JOBS="$NJOBS" CMAKE_BUILD_PARALLEL_LEVEL="$NJOBS"
    export CMAKE_ARGS="${CMAKE_ARGS:-} -DCMAKE_CUDA_ARCHITECTURES=86;89"
    if [ -x "$ENV_DIR/bin/x86_64-conda-linux-gnu-g++" ]; then
        export CC="$ENV_DIR/bin/x86_64-conda-linux-gnu-gcc" CXX="$ENV_DIR/bin/x86_64-conda-linux-gnu-g++"
        export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
    fi
    local logf
    logf="$WORK/logs/build_$(date +%Y%m%d_%H%M%S).log"
    log "building HybriMoE with $NJOBS jobs (log: $logf); this takes a while"
    (cd "$HYBRIMOE_DIR" && bash install.sh) 2>&1 | tee "$logf"
    python -c "import torch, cpuinfer_ext, KTransformersOps; print('import ok')" || die "build finished but the extensions do not import; see $logf"
}

step_model() {
    activate
    mkdir -p "$MODEL_DIR"
    local f="$MODEL_DIR/$GGUF_FILE" g
    for g in "$MODEL_DIR"/*.gguf; do
        [ -e "$g" ] && [ "$g" != "$f" ] && die "$MODEL_DIR also holds $(basename "$g"); the loader would read both files"
    done
    if [ -f "$f.sha256-ok" ]; then
        log "model: $f already verified"
    else
        log "downloading $GGUF_FILE (10.4 GB) from $GGUF_REPO"
        curl -fL -C - --retry 5 -o "$f" "https://huggingface.co/$GGUF_REPO/resolve/$GGUF_REV/$GGUF_FILE"
        [ "$(stat -c %s "$f")" = "$GGUF_SIZE" ] || die "size mismatch for $f"
        log "checking sha256"
        echo "$GGUF_SHA256  $f" | sha256sum -c - && touch "$f.sha256-ok"
    fi
    log "caching config + tokenizer of $HF_MODEL_ID"
    python - "$HF_MODEL_ID" <<'EOF'
import sys
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
mid = sys.argv[1]
AutoConfig.from_pretrained(mid, trust_remote_code=True)
AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
GenerationConfig.from_pretrained(mid)
print("config + tokenizer cached")
EOF
}

step_tools() {
    if command -v stress-ng >/dev/null 2>&1 || [ -x "$WORK/tools/bin/stress-ng" ]; then
        log "stress-ng: $(command -v stress-ng || echo "$WORK/tools/bin/stress-ng")"
    else
        log "building stress-ng from source (no root needed)"
        if { [ -d "$WORK/tools/stress-ng" ] || git clone -q --depth 1 https://github.com/ColinIanKing/stress-ng.git "$WORK/tools/stress-ng"; } \
            && make -C "$WORK/tools/stress-ng" -j "$NJOBS" >"$WORK/logs/stress-ng_build.log" 2>&1; then
            ln -sf "$WORK/tools/stress-ng/stress-ng" "$WORK/tools/bin/stress-ng"
            log "stress-ng built"
        else
            warn "stress-ng did not build (log: $WORK/logs/stress-ng_build.log); bench/tool_slowdown.py falls back to its own Python stressors"
        fi
    fi
    local src="$HYBRIMOE_DIR/third_party/llama.cpp" build="$WORK/tool_build/llama.cpp"
    if [ -f "$build/Makefile" ]; then
        log "build tool load: $build already configured"
    elif [ -d "$src" ] && [ -x "$ENV_DIR/bin/cmake" ]; then
        log "configuring a CPU-only llama.cpp build tree for the 'make -j N' tool load"
        "${ENV_DIR}/bin/cmake" -S "$src" -B "$build" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
            -DLLAMA_CUDA=OFF -DGGML_CUDA=OFF >"$WORK/logs/llama_cmake.log" 2>&1 \
            || warn "cmake for the build tool load failed (log: $WORK/logs/llama_cmake.log)"
    else
        warn "no llama.cpp source yet; run the 'hybrimoe' step first"
    fi
}

step_envfile() {
    local f="$WORK/hybrimoe_env.sh"
    cat >"$f" <<EOF
# source $f   (made by scripts/setup_hybrimoe.sh)
set +u
export WORK="$WORK"     # run_queue.sh reads it; without it, it falls back to \$HOME/taco-work (R5, #69)
source "$CONDA_DIR/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"
export CUDA_HOME="$ENV_DIR" CUDA_PATH="$ENV_DIR"
export PATH="$ENV_DIR/bin:$WORK/tools/bin:\$PATH"
export HF_HOME="$WORK/hf" PIP_CACHE_DIR="$WORK/pip-cache" TMPDIR="$WORK/tmp"
export HYBRIMOE_DIR="$HYBRIMOE_DIR" GGUF_PATH="$MODEL_DIR" HF_MODEL_ID="$HF_MODEL_ID"
export TOOL_BUILD_DIR="$WORK/tool_build/llama.cpp"
EOF
    log "wrote $f; run 'source $f' in every new shell"
}

step_smoke() {
    activate
    PY="$(command -v python)" || die "no python in $ENV_DIR: run the 'env' step"
    # shellcheck disable=SC1091
    source "$REPO_DIR/bench/gpu.sh"    # an RTX 3090 unless GPU_MODEL says otherwise: sets gpu_note
    log "smoke test, 1 prompt, 16 tokens: $gpu_note"
    echo "# $gpu_note" >"$WORK/logs/smoke.log"
    printf '{"id": "smoke", "prompt": "Say hello in five words."}\n' \
        | HYBRIMOE_DIR="$HYBRIMOE_DIR" GGUF_PATH="$MODEL_DIR" \
          "$PY" "$REPO_DIR/scripts/generate_tokens.py" --max_new_tokens 16 \
          2>>"$WORK/logs/smoke.log" | tee "$WORK/logs/smoke.jsonl"
    grep -q '"token_ids"' "$WORK/logs/smoke.jsonl" || die "smoke test failed; see $WORK/logs/smoke.log"
    log "smoke test passed"
}

ALL=(check conda env hybrimoe build model tools envfile smoke)
steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=("${ALL[@]}")
for s in "${steps[@]}"; do
    case "$s" in
        all) for t in "${ALL[@]}"; do "step_$t"; done ;;
        check|conda|env|hybrimoe|build|model|tools|envfile|smoke) "step_$s" ;;
        *) die "unknown step '$s' (steps: ${ALL[*]})" ;;
    esac
done
