#!/usr/bin/env bash
# Fig. 5a (issue #11): decode speed against compute threads (cpu_infer 2...all = 1...all-1), with and without a tool.
# Config: configs/sweep_cores.yaml. Arguments go to bench/sweep.py (e.g. --engine mock, --quick, --values 4 8).
#   CORES=0-11,24-35 bash bench/sweep_cores.sh
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_sweep.sh" cores "$@"
