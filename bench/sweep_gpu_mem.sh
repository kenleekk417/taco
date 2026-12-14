#!/usr/bin/env bash
# Fig. 5b (issue #11): decode speed against GPU expert cache size (--cache_size 8...64), with and without a tool.
# Config: configs/sweep_gpu_mem.yaml. Arguments go to bench/sweep.py (e.g. --engine mock, --quick, --values 8 16).
# cache_size 64 keeps every expert on the GPU, so the default asks for a GPU with 16 GiB free (MIN_FREE_MIB).
#   CORES=0-11,24-35 bash bench/sweep_gpu_mem.sh
export MIN_FREE_MIB="${MIN_FREE_MIB:-16384}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_sweep.sh" gpu_mem "$@"
