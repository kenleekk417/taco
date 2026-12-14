#!/usr/bin/env bash
# The control for the decode-phases sweep (#105): a cpu-bound tool against a memory-bound tool, on
# the decode process's cores and on four cores of their own, with no decode expert on the CPU, at
# --cache_size 16 and 64. Shows whether the cost of the memory-bound tool is its memory traffic.
# Config: configs/sweep_tool_control.yaml. Arguments go to bench/sweep.py (e.g. --engine mock, --quick).
# cache_size 64 keeps every expert on the GPU, so the default asks for a GPU with 16 GiB free (MIN_FREE_MIB).
#   bash bench/sweep_tool_control.sh --quick --values 16     # two points, a few minutes: check that it runs
export MIN_FREE_MIB="${MIN_FREE_MIB:-16384}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_sweep.sh" tool_control "$@"
