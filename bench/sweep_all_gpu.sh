#!/usr/bin/env bash
# Issue #85: decode speed with HybriMoE's CPU/GPU split as it is against every expert on the GPU,
# at --cache_size 8...64, with no tool and with the memory-bound tool (stress-ng --vm 4).
# Config: configs/sweep_all_gpu.yaml. Arguments go to bench/sweep.py (e.g. --engine mock, --quick, --values 16).
# cache_size 64 keeps every expert on the GPU, so the default asks for a GPU with 16 GiB free (MIN_FREE_MIB).
#   bash bench/sweep_all_gpu.sh --quick --values 16     # two points, a few minutes: check that it runs
export MIN_FREE_MIB="${MIN_FREE_MIB:-16384}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_sweep.sh" all_gpu "$@"
