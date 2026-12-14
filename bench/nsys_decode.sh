#!/usr/bin/env bash
# Nsight Systems captures for the paper (R3), under bench/pin.sh and bench/gpu.sh like the other jobs.
#   bash bench/nsys_decode.sh decode   <out_dir> [nsys_decode.py args]   # none / vm4 / build_j10, NVTX ranges
#   bash bench/nsys_decode.sh timeline <out_dir> <driver args...>        # one tool's span of a driver run
# timeline: the driver opens and closes the capture itself (--cuda_profile_window first_tool, see
# src/driver/profile_window.py): from the first tool_start to that session's next turn_end, with an NVTX
# range per turn and tool. A fixed --delay missed the decode in #155 (job 10).
# Writes into <out_dir> (committed with the results): the `nsys stats` sums (<name>_<report>.csv), the
# NVTX range trace, bench/nsys_summary.py's <name>_ranges.csv and <name>_top_kernels.csv, and
# <name>_raw.txt. The large files stay on the server in RAW_DIR (default
# $WORK/nsys_raw/<results dir>_<job>, outside the repo; #155's results branch was 128 MB): <name>.nsys-rep
# and the full traces gzipped (<name>_cuda_gpu_trace.csv.gz: every kernel and copy; _cuda_api_trace: every
# CUDA call). A gpu trace under 20 MB is also copied into <out_dir>. <name>_raw.txt lists the large files
# with their sizes. NSYS can point at the binary. NSYS_EXTRA adds options to `nsys profile`, e.g.
# "--sample=process-tree --cpuctxsw=process-tree" for CPU samples and context switches of every thread.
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
NSYS="${NSYS:-$(command -v nsys || ls -d /opt/nvidia/nsight-systems/*/bin/nsys /usr/local/cuda*/bin/nsys 2>/dev/null | head -1 || true)}"
if [ -z "$NSYS" ] || [ ! -x "$NSYS" ]; then
    echo "nsys not found (set NSYS=/path/to/nsys)" >&2
    exit 2
fi
mode="$1"; out="$2"; shift 2
mkdir -p "$out"
out="$(cd "$out" && pwd)"
raw="${RAW_DIR:-$WORK/nsys_raw/$(basename "$(dirname "$out")")_$(basename "$out")}"
mkdir -p "$raw"
source bench/gpu.sh
# shellcheck disable=SC1091
source bench/pin.sh
echo "nsys: $("$NSYS" --version 2>&1 | head -1); pin: $pin_note; GPU: ${gpu_note:-?}; large files: $raw"
case "$mode" in
    decode)
        name=decode
        ${pin[@]+"${pin[@]}"} "$NSYS" profile -t cuda,nvtx,osrt ${NSYS_EXTRA:-} --capture-range=cudaProfilerApi \
            --capture-range-end=stop --force-overwrite=true -o "$raw/$name" "$PY" bench/nsys_decode.py "$@" ;;
    timeline)
        name=timeline
        # the driver starts the capture at the first tool_start and stops it at that session's next
        # turn_end; stop-shutdown then ends the run (the rest is not recorded and not needed)
        ${pin[@]+"${pin[@]}"} "$NSYS" profile -t cuda,nvtx,osrt ${NSYS_EXTRA:-} --capture-range=cudaProfilerApi \
            --capture-range-end=stop-shutdown --force-overwrite=true -o "$raw/$name" \
            "$PY" -m src.driver.driver "$@" --cuda_profile_window first_tool || true ;;
    *) echo "usage: nsys_decode.sh decode|timeline <out_dir> ..." >&2; exit 2 ;;
esac
[ -s "$raw/$name.nsys-rep" ] || { echo "no report written in $raw" >&2; exit 1; }
# text summaries; report names changed in nsys 2023.x, so try the new then the old ones. The sums, and the
# full traces (every kernel, copy, CUDA call and NVTX range with its start and duration): the traces hold
# what the GUI shows, as text, so overlaps and gaps can be computed later
for r in cuda_gpu_kern_sum:gpukernsum cuda_gpu_mem_time_sum:gpumemtimesum cuda_gpu_mem_size_sum:gpumemsizesum \
         cuda_api_sum:cudaapisum nvtx_sum:nvtxsum nvtx_gpu_proj_sum:- osrt_sum:osrtsum \
         cuda_gpu_trace:gputrace cuda_api_trace:cudaapitrace nvtx_pushpop_trace:nvtxpptrace; do
    new="${r%%:*}"; old="${r##*:}"
    "$NSYS" stats --report "$new" --format csv --force-export=true --output "$raw/${name}" "$raw/$name.nsys-rep" \
        >/dev/null 2>&1 \
        || { [ "$old" != "-" ] && "$NSYS" stats --report "$old" --format csv --force-export=true \
             --output "$raw/${name}" "$raw/$name.nsys-rep" >/dev/null 2>&1; } \
        || echo "nsys stats: no report $new" >&2
done
rm -f "$raw/$name.sqlite"                # the export nsys stats makes: large, and the report has it all
# the traces are large text: compress them, then summarize from them
for f in "$raw/${name}"_*trace*.csv; do if [ -f "$f" ]; then gzip -f "$f"; fi; done
"$PY" bench/nsys_summary.py "$raw/$name" || echo "nsys_summary: failed (the CSVs are still in $raw)" >&2
# into the results: everything small, the gpu trace if under 20 MB; the rest is listed in <name>_raw.txt
for f in "$raw/${name}"_*; do
    case "$f" in
        *_cuda_api_trace.csv.gz) continue ;;
        *_cuda_gpu_trace.csv.gz) if [ "$(stat -c %s "$f")" -ge 20000000 ]; then continue; fi ;;
    esac
    cp "$f" "$out/"
done
{ echo "large Nsight files on $(hostname -s 2>/dev/null || hostname), not in the repo:"
  ls -la "$raw" | grep -E "$name" || true; } > "$out/${name}_raw.txt"
cat "$out/${name}_raw.txt"
