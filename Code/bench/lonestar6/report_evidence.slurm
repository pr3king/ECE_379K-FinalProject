#!/bin/bash -l
#SBATCH -J enkf-report-evidence
#SBATCH -A TRA25006
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gpu-a100-dev
#SBATCH -t 00:40:00
#SBATCH -o enkf-report-evidence-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root or Code/}"
if [[ -f Code/CMakePresets.json ]]; then cd Code; fi
export ENKF_CUDA=ON ENKF_REPORT_EVIDENCE=1 ENKF_MATCHER_SWEEP=0 ENKF_PROFILE=0
source bench/lonestar6/benchmark.slurm
