#!/usr/bin/env bash
# Time a clean build of a ManyBugs image at several -j levels.
#
# Usage: bench/manybugs/measure.sh <image> [repeats] [jobs...]
#   defaults: repeats=3, jobs="1 4"
#   MACHINE labels the rows (default: hostname). CPUS, if set, is passed to
#   docker --cpuset-cpus, e.g. CPUS=0-11 on devbox to stay on one NUMA node.
# Prints CSV rows to stdout:
#   image,machine,cmd,jobs,run,real_s,user_s,sys_s
# Each run does `make clean` first, so every row is a full rebuild.
set -euo pipefail

image=${1:?usage: $0 <image> [repeats] [jobs...]}
repeats=${2:-3}
shift $(( $# >= 2 ? 2 : 1 ))
jobs=("$@"); [ ${#jobs[@]} -gt 0 ] || jobs=(1 4)
machine=${MACHINE:-$(hostname)}
cpus=()
[ -n "${CPUS:-}" ] && cpus=(--cpuset-cpus "$CPUS")

for j in "${jobs[@]}"; do
  for r in $(seq 1 "$repeats"); do
    t=$(docker run --rm "${cpus[@]}" "$image" bash -c "
      cd /experiment/src && make clean >/dev/null 2>&1
      TIMEFORMAT='%R,%U,%S'
      { time make -j$j >/dev/null 2>&1 ; } 2>&1 | tail -1")
    echo "$image,$machine,make,$j,$r,$t"
  done
done
