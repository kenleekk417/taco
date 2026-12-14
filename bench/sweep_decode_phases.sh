#!/usr/bin/env bash
# Issue #105: where a memory-bound tool's slowdown goes. Decode speed and the main thread's time per
# phase, with the tool on the decode process's cores and on cores of its own, for HybriMoE's split
# as it is and with every expert on the GPU, at --cache_size 16 and 64.
# Config: configs/sweep_decode_phases.yaml. Arguments go to bench/sweep.py (e.g. --engine mock, --quick).
# cache_size 64 keeps every expert on the GPU, so the default asks for a GPU with 16 GiB free (MIN_FREE_MIB).
#   bash bench/sweep_decode_phases.sh --quick --values 16     # four points, a few minutes: check that it runs
export MIN_FREE_MIB="${MIN_FREE_MIB:-16384}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_sweep.sh" decode_phases "$@"
