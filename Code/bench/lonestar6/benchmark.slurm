#!/bin/bash -l
#SBATCH -J enkf-bench
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gpu-a100-dev
#SBATCH -t 00:45:00
#SBATCH -o enkf-%j.log

set -euo pipefail

# Submit from Code/ so the source and repository provenance are available.
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from Code/}"
if [[ ! -f bench/bench_filter.cpp ]]; then
    echo "Submit from the repository's Code/ directory." >&2
    exit 1
fi

cuda=${ENKF_CUDA:-ON}
module load "${ENKF_GCC_MODULE:-gcc}" "${ENKF_CMAKE_MODULE:-cmake}"
if [[ $cuda == ON ]]; then
    module load "${ENKF_CUDA_MODULE:-cuda}"
fi

output="${ENKF_RUN_DIR:-${SCRATCH:?Set SCRATCH or ENKF_RUN_DIR}/enkf-${SLURM_JOB_ID}}"
mkdir -p "$output"
output=$(cd "$output" && pwd)
printf 'Results directory: %s\n' "$output"

export ENKF_GIT_COMMIT
ENKF_GIT_COMMIT=$(git rev-parse --short HEAD)
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE
available=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
{
    echo "commit: $ENKF_GIT_COMMIT"
    git status --short
    module list 2>&1
    lscpu
    echo "CPUs visible to job: $available"
    echo "OMP_PLACES=$OMP_PLACES OMP_PROC_BIND=$OMP_PROC_BIND OMP_DYNAMIC=$OMP_DYNAMIC"
    c++ --version
    cmake --version
    if [[ $cuda == ON ]]; then
        nvcc --version
        nvidia-smi -L
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    fi
} | tee "$output/environment.txt"

build="$output/build"
cuda_flags=()
if [[ $cuda == ON ]]; then cuda_flags+=(-DCMAKE_CUDA_ARCHITECTURES="${ENKF_CUDA_ARCH:-80}"); fi
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DENKF_BUILD_GUI=OFF \
    -DENKF_DATA_BUILD_TOOLS=OFF -DENKF_ENABLE_CUDA="$cuda" "${cuda_flags[@]}"
targets=(bench_filter run_tracker test_tracker)
if [[ $cuda == ON ]]; then
    targets+=(test_hybrid_tracker)
fi
cmake --build "$build" --target "${targets[@]}" -j "${ENKF_BUILD_JOBS:-8}"
bench="$build/bin/bench_filter"
tracker="$build/bin/run_tracker"
OMP_NUM_THREADS=2 "$build/bin/test_tracker"
if [[ $cuda == ON ]]; then
    "$build/bin/test_hybrid_tracker"
    for model in ct cv; do
        "$bench" --backend cuda --model "$model" --tracks 129 --ensemble 17 --frames 5 --verify
    done
fi

read -r -a tracks <<< "${ENKF_TRACK_COUNTS:-100 1000 10000 100000}"
read -r -a thread_counts <<< "${ENKF_THREADS:-1 4 16 32 64 128}"
read -r -a ensembles <<< "${ENKF_ENSEMBLES:-64}"
frames=${ENKF_FRAMES:-30}
warmup=${ENKF_WARMUP:-5}
repeats=${ENKF_REPEATS:-3}
model=${ENKF_MODEL:-ct}
for count in "${tracks[@]}"; do
    for members in "${ensembles[@]}"; do
        common=(--tracks "$count" --ensemble "$members" --model "$model" --frames "$frames"
                --warmup "$warmup" --repeats "$repeats" --csv "$output/filter.csv")
        for threads in "${thread_counts[@]}"; do
            if (( threads > available )); then
                echo "Skipping $threads threads ($available CPUs visible to the job)"
                continue
            fi
            "$bench" --backend cpu --threads "$threads" "${common[@]}"
        done
        if [[ $cuda == ON ]]; then
            "$bench" --backend cuda "${common[@]}"
        fi
    done
done

# Optional full-tracker experiment. Python only needs NumPy for this generator.
if [[ -n ${ENKF_TRACKER_SIZES:-} ]]; then
    python=${ENKF_PYTHON:-python3}
    tracker_threads=${ENKF_TRACKER_THREADS:-16}
    if (( tracker_threads > available )); then tracker_threads=$available; fi
    read -r -a tracker_sizes <<< "$ENKF_TRACKER_SIZES"
    backends=(cpu)
    if [[ $cuda == ON ]]; then backends+=(hybrid); fi
    for count in "${tracker_sizes[@]}"; do
        sequence="$output/sweep_$count"
        "$python" enkf_data/python/generate_synthetic.py --out "$sequence" --tracks "$count" \
            --frames "$frames" --seed 1 --model "$model" --boundary reflect
        for backend in "${backends[@]}"; do
            for ((repeat=1; repeat<=repeats; ++repeat)); do
                "$tracker" "$sequence" --backend "$backend" --threads "$tracker_threads" \
                    --model "$model" --ensemble "${ensembles[0]}" --csv "$output/tracker.csv" --quiet
            done
        done
    done
fi
