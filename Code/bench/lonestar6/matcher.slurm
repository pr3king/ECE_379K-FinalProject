#!/bin/bash -l
#SBATCH -J enkf-matcher
#SBATCH -A TRA25006
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gpu-a100-dev
#SBATCH -t 00:45:00
#SBATCH -o enkf-matcher-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root or Code/}"
if [[ -f Code/CMakePresets.json ]]; then cd Code; fi
export ENKF_MATCHER_SWEEP=1 ENKF_PROFILE=0
export ENKF_TRACKER_SIZES="${ENKF_TRACKER_SIZES:-1000 10000 100000}"
export ENKF_TRACKER_THREADS="${ENKF_TRACKER_THREADS:-1 2 4 8 16 32 64 128}"
export ENKF_REPEATS="${ENKF_REPEATS:-5}"
source bench/lonestar6/benchmark.slurm
