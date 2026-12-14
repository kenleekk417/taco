#!/usr/bin/env bash
# Hardware counters of the decoding thread during a driver run (R3, after #202): why a token takes 2-5x
# longer while another session's tool runs, although the decoding thread never waits for a CPU
# (schedstat wait 0%) and its SMT sibling stays free.
#   bash bench/perf_main.sh <out_dir> <driver args...>
# Runs the driver and, attached to it, three probes that need no root:
#   perf_threads.csv  perf stat --per-thread -I 1000 on the driver process: cycles, instructions,
#                     cache-references, cache-misses (LLC), per thread every second (gzipped at the end). turn_stats carry
#                     decode_tid, so the decoding thread's intervals join to turns and to tool overlap.
#   freq_cpu9.csv     the pinned CPU's clock (scaling_cur_freq) and CPU 29's, every 0.2 s.
#   uncore.csv        memory-controller reads and writes of the whole machine (uncore_imc), if this
#                     kernel allows it to a user; the file says so when it does not.
# perf_event_paranoid and the perf version go to the job output first. If perf is missing or refused,
# the driver still runs and the clock file is still written.
set -uo pipefail
out="$1"; shift
mkdir -p "$out"
echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo ?)"
PERF="${PERF:-$(command -v perf || true)}"
echo "perf: ${PERF:-not found} $( [ -n "$PERF" ] && "$PERF" --version 2>&1 | head -1)"

python -m src.driver.driver "$@" &
drv=$!
sleep 2
pids=()
date +%s.%N > "$out/perf_start.txt"     # perf -I times count from here
if [ -n "$PERF" ]; then
    "$PERF" stat --per-thread -p "$drv" -I 1000 -x, \
        -e cycles,instructions,cache-references,cache-misses -o "$out/perf_threads.csv" 2>"$out/perf_threads.err" &
    pids+=($!)
    "$PERF" stat -a -I 1000 -x, -e uncore_imc/cas_count_read/,uncore_imc/cas_count_write/ \
        -o "$out/uncore.csv" 2>"$out/uncore.err" &
    pids+=($!)
fi
(
    echo "t,cpu9_khz,cpu29_khz"
    while kill -0 "$drv" 2>/dev/null; do
        f9=$(cat /sys/devices/system/cpu/cpu9/cpufreq/scaling_cur_freq 2>/dev/null || echo)
        f29=$(cat /sys/devices/system/cpu/cpu29/cpufreq/scaling_cur_freq 2>/dev/null || echo)
        echo "$(date +%s.%N),$f9,$f29"
        sleep 0.2
    done
) > "$out/freq_cpu9.csv" &
pids+=($!)

wait "$drv"; rc=$?
for p in "${pids[@]}"; do kill -INT "$p" 2>/dev/null; done
wait 2>/dev/null
[ -s "$out/perf_threads.csv" ] && gzip -f "$out/perf_threads.csv"
for f in perf_threads uncore; do
    [ -s "$out/$f.err" ] && { echo "== $f.err"; tail -3 "$out/$f.err"; }
done
ls -la "$out"
exit $rc
