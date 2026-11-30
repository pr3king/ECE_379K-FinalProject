#!/bin/bash -l
#SBATCH -J enkf-bench
#SBATCH -A TRA25006
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gpu-a100-dev
#SBATCH -t 00:45:00
#SBATCH -o enkf-%j.log

set -euo pipefail

# Slurm runs a spooled copy of this script. Resolve the source from the submit directory.
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository or Code/}"
if [[ -f Code/CMakePresets.json && -f Code/bench/bench_filter.cpp ]]; then cd Code; fi
if [[ ! -f CMakePresets.json || ! -f bench/bench_filter.cpp ]]; then
    echo "Submit from the repository root or its Code/ directory." >&2
    exit 1
fi

cuda=${ENKF_CUDA:-ON}
matcher_sweep=${ENKF_MATCHER_SWEEP:-0}
report_evidence=${ENKF_REPORT_EVIDENCE:-0}
export ENKF_PROFILE="${ENKF_PROFILE:-1}"
output="${ENKF_RUN_DIR:-${SCRATCH:?Set SCRATCH or ENKF_RUN_DIR}/enkf/results/${SLURM_JOB_ID}}"
mkdir -p "$output"
output=$(cd "$output" && pwd)
setup="$output/setup"
cpu="$output/cpu-only"
gpu="$output/gpu"
hybrid="$output/hybrid"
mkdir -p "$setup" "$cpu" "$output/comparison"
if [[ $cuda == ON ]]; then mkdir -p "$gpu" "$hybrid"; fi
printf 'Results directory: %s\n' "$output"

# The login shell normally initializes Lmod. Batch builds need no login-node setup.
if ! type module >/dev/null 2>&1 && [[ -r /etc/profile.d/lmod.sh ]]; then
    set +u
    source /etc/profile.d/lmod.sh
    set -u
fi
if ! type module >/dev/null 2>&1; then
    echo "Lonestar6's module command is unavailable in this batch shell." >&2
    exit 1
fi

available_modules() {
    local name=$1
    { module -t avail "$name" 2>&1 || true; } | \
        awk -v prefix="$name/" 'index($1, prefix) == 1 && $1 ~ /\/[0-9]+(\.[0-9]+)+$/ { print $1 }' | sort -uVr
}

cmake_supported() {
    local version
    version=$(cmake --version) || return 1
    [[ $version =~ version[[:space:]]+([0-9]+)\.([0-9]+) ]] &&
        (( BASH_REMATCH[1] > 3 || (BASH_REMATCH[1] == 3 && BASH_REMATCH[2] >= 21) ))
}

cuda_supported() {
    local version
    version=$(nvcc --version) || return 1
    [[ $version =~ release[[:space:]]+([0-9]+)\. ]] && (( BASH_REMATCH[1] >= 12 ))
}

load_toolchain() {
    local candidate
    if [[ -n ${ENKF_GCC_MODULE:-} ]]; then
        module load "$ENKF_GCC_MODULE" || return 1
    else
        module load gcc/11.2.0 || module load gcc || return 1
    fi
    if [[ -n ${ENKF_CMAKE_MODULE:-} ]]; then
        module load "$ENKF_CMAKE_MODULE" && cmake_supported || return 1
    elif ! { module load cmake && cmake_supported; }; then
        while read -r candidate; do
            if module load "$candidate" && cmake_supported; then break; fi
        done < <(available_modules cmake)
        cmake_supported || return 1
    fi
    if [[ $cuda != ON ]]; then return 0; fi
    if [[ -n ${ENKF_CUDA_MODULE:-} ]]; then
        module load "$ENKF_CUDA_MODULE" && cuda_supported
        return
    fi
    if module load cuda/12.8 && cuda_supported; then return 0; fi
    while read -r candidate; do
        if [[ $candidate == cuda/12.* ]] && module load "$candidate" && cuda_supported; then return 0; fi
    done < <(available_modules cuda)
    module load cuda && cuda_supported
}

if ! load_toolchain > "$setup/modules.log" 2>&1; then
    cat "$setup/modules.log" >&2
    echo "Could not load GCC, CMake 3.21+, or the CUDA 12+ toolkit. See $setup/modules.log." >&2
    exit 1
fi
cat "$setup/modules.log"

if [[ $report_evidence == 1 ]]; then
    if [[ $cuda != ON ]]; then
        echo "Report evidence requires the A100 build." >&2
        exit 1
    fi
    if ! command -v python3 >/dev/null; then
        module load python3 >> "$setup/modules.log" 2>&1
    fi
fi

if [[ $matcher_sweep != 0 ]]; then
    if ! command -v python3 >/dev/null; then
        module load python3 >> "$setup/modules.log" 2>&1
    fi
    matcher_output="$output/matcher"
    if [[ $matcher_sweep == 2 ]]; then matcher_output="$output/tuning"; fi
    mkdir -p "$matcher_output"
    if [[ -s $matcher_output/measurements.csv ]]; then
        echo "Matcher measurements already exist in $matcher_output. Use a new results directory." >&2
        exit 1
    fi
    reference=${ENKF_REFERENCE_3610233:-"$PWD/../3610233"}
    summary_args=()
    if [[ $matcher_sweep == 1 && -f $reference/cpu-only/tracker.csv && -f $reference/hybrid/tracker.csv ]]; then
        summary_args+=(--reference-3610233 "$reference")
    elif [[ $matcher_sweep == 1 && -n ${ENKF_REFERENCE_3610233:-} ]]; then
        echo "The reference directory must contain cpu-only/tracker.csv and hybrid/tracker.csv." >&2
        exit 1
    fi
fi

preset=cpu-native
cuda_flags=()
if [[ $cuda == ON ]]; then
    preset=tacc-a100
    if [[ -n ${ENKF_CUDA_ARCH:-} ]]; then
        cuda_flags+=(-DCMAKE_CUDA_ARCHITECTURES="$ENKF_CUDA_ARCH")
    fi
fi
cxx=$(command -v g++)
if [[ $cuda == ON ]]; then
    cuda_flags+=(-DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_HOST_COMPILER="$cxx")
    nvidia-smi > "$setup/nvidia-smi.txt"
    gpu_inventory=$(nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total --format=csv)
    if [[ ${ENKF_CUDA_ARCH:-80} == 80 && $gpu_inventory != *A100* ]]; then
        echo "The A100 build needs an A100 allocation. See $setup/nvidia-smi.txt." >&2
        exit 1
    fi
fi

git_checkout=false
revision=
if git ls-files --error-unmatch CMakeLists.txt >/dev/null 2>&1 &&
    revision=$(git rev-parse --short HEAD 2>/dev/null); then
    git_checkout=true
fi
export ENKF_GIT_COMMIT="${revision:-${ENKF_GIT_COMMIT:-unknown}}"
export HOSTNAME
export OMP_PLACES="${OMP_PLACES:-cores}" OMP_PROC_BIND="${OMP_PROC_BIND:-spread}" OMP_DYNAMIC=FALSE
available=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
if [[ ${OMP_THREAD_LIMIT:-} =~ ^[1-9][0-9]*$ ]] && (( OMP_THREAD_LIMIT < available )); then
    available=$OMP_THREAD_LIMIT
fi
match_workers=${ENKF_MATCHER_WORKERS:-64}
if [[ $matcher_sweep == 2 ]]; then
    if [[ ! $match_workers =~ ^[1-9][0-9]*$ ]]; then
        echo "ENKF_MATCHER_WORKERS must be a positive integer." >&2
        exit 1
    fi
    if (( match_workers > available )); then match_workers=$available; fi
fi

select_threads() {
    local threads
    local -A seen=([1]=1)
    printf '1 '
    for threads in "$@"; do
        if [[ ! $threads =~ ^[1-9][0-9]*$ ]]; then
            printf 'Invalid thread count: %s\n' "$threads" >&2
            return 1
        fi
        if (( threads > available )); then
            printf 'Skipping %s threads (%s CPUs available)\n' "$threads" "$available" >&2
        elif [[ -z ${seen[$threads]:-} ]]; then
            seen[$threads]=1
            printf '%s ' "$threads"
        fi
    done
}

default_threads="1 2 4 8 16 32 64 128"
read -r -a tracks <<< "${ENKF_TRACK_COUNTS:-100 1000 10000 100000}"
read -r -a requested_threads <<< "${ENKF_THREADS:-$default_threads}"
selected_threads=$(select_threads "${requested_threads[@]}")
read -r -a thread_counts <<< "$selected_threads"
read -r -a tracker_sizes <<< "${ENKF_TRACKER_SIZES-1000 10000 100000}"
read -r -a requested_tracker_threads <<< "${ENKF_TRACKER_THREADS:-${ENKF_THREADS:-$default_threads}}"
selected_tracker_threads=$(select_threads "${requested_tracker_threads[@]}")
read -r -a tracker_threads <<< "$selected_tracker_threads"
read -r -a ensembles <<< "${ENKF_ENSEMBLES:-64}"
frames=${ENKF_FRAMES:-30}
warmup=${ENKF_WARMUP:-5}
repeats=${ENKF_REPEATS:-3}
model=${ENKF_MODEL:-ct}
seed=${ENKF_SEED:-0}
data_seed=${ENKF_DATA_SEED:-1}
detector_seed=${ENKF_DET_SEED:-0}
tracker_warmup=$(( 1 + warmup ))
tracker_frames=$(( tracker_warmup + frames ))

{
    echo "commit: $ENKF_GIT_COMMIT"
    echo "Slurm job: $SLURM_JOB_ID"
    echo "Slurm account: ${SLURM_JOB_ACCOUNT:-TRA25006}, partition: ${SLURM_JOB_PARTITION:-gpu-a100-dev}"
    hostname
    echo "CMake preset: $preset"
    if $git_checkout; then
        git status --short
    else
        echo "Source copied without Git metadata"
    fi
    module list 2>&1
    lscpu
    echo "CPUs visible to job: $available"
    awk '/^Cpus_allowed_list:/ { print }' /proc/self/status
    echo "OMP_PLACES=$OMP_PLACES OMP_PROC_BIND=$OMP_PROC_BIND OMP_DYNAMIC=$OMP_DYNAMIC OMP_THREAD_LIMIT=${OMP_THREAD_LIMIT:-unset}"
    echo "model=$model filter_seed=$seed data_seed=$data_seed detector_seed=$detector_seed ensemble_sizes=${ensembles[*]}"
    echo "warmup_frames=$warmup timed_frames=$frames repeats=$repeats"
    echo "filter_counts=${tracks[*]} filter_threads=${thread_counts[*]}"
    echo "tracker_counts=${tracker_sizes[*]} tracker_threads=${tracker_threads[*]} tracker_warmup=$tracker_warmup"
    if [[ $matcher_sweep != 0 ]]; then
        python3 --version
        echo "matcher_reference=${summary_args[*]:-none}"
    fi
    if [[ $matcher_sweep == 2 ]]; then echo "separate_matcher_workers=$match_workers"; fi
    g++ --version
    cmake --version
    if [[ $cuda == ON ]]; then
        nvcc --version
        printf '%s\n' "$gpu_inventory"
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    fi
    for profiler in perf ncu nsys compute-sanitizer; do
        if command -v "$profiler" >/dev/null; then
            "$profiler" --version || true
        else
            echo "$profiler unavailable"
        fi
    done
} | tee "$setup/environment.txt"

build="$setup/build"
if [[ $report_evidence == 1 ]]; then
    build="$setup/report-build"
    cmake --preset "$preset" -B "$build" -DCMAKE_CXX_COMPILER="$cxx" \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DENKF_REPORT_TRACE=ON "${cuda_flags[@]}"
    cmake --build "$build" --target run_tracker test_hybrid_tracker -j "${ENKF_BUILD_JOBS:-8}"
    ( source bench/lonestar6/report_evidence.sh "$output" "$build" "$available" )
    exit $?
fi

cmake --preset "$preset" -B "$build" -DCMAKE_CXX_COMPILER="$cxx" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "${cuda_flags[@]}"
targets=(bench_filter run_tracker test_tracker)
if [[ $cuda == ON ]]; then
    targets+=(test_hybrid_tracker)
fi
cmake --build "$build" --target "${targets[@]}" -j "${ENKF_BUILD_JOBS:-8}"
bench="$build/bin/bench_filter"
tracker="$build/bin/run_tracker"
OMP_NUM_THREADS=2 "$build/bin/test_tracker" 2>&1 | tee "$cpu/correctness.log"
if [[ $cuda == ON ]]; then
    "$build/bin/test_hybrid_tracker" 2>&1 | tee "$hybrid/correctness.log"
    for test_model in ct cv; do
        "$bench" --backend cuda --model "$test_model" --tracks 129 --ensemble 17 --frames 5 --verify || exit $?
        for test_members in 17 64 65 128; do
            "$bench" --backend cuda-warp --model "$test_model" --tracks 129 --ensemble "$test_members" --frames 5 --verify || exit $?
        done
    done 2>&1 | tee "$gpu/correctness.log"
fi

if [[ $matcher_sweep != 0 ]]; then
    set_matcher_flags() {
        case $1 in
            global|components) matcher_flags=(--matcher "$1") ;;
            recovery) matcher_flags=(--matcher components --recovery-sort) ;;
            radius) matcher_flags=(--matcher components --early-radius) ;;
            split) matcher_flags=(--matcher components --match-threads "$match_workers") ;;
            combined)
                matcher_flags=(--matcher components --recovery-sort --early-radius --match-threads "$match_workers")
                ;;
        esac
    }
    select_variants() {
        variants=(global components)
        if [[ $matcher_sweep == 2 ]]; then
            variants=(components recovery radius)
            if (( $1 != match_workers )); then variants+=(split); fi
            variants+=(combined)
        fi
    }
    backends=(cpu)
    if [[ $cuda == ON ]]; then backends+=(hybrid-warp); fi
    for members in "${ensembles[@]}"; do
        common=(--model "$model" --ensemble "$members" --seed "$seed" --data-seed "$data_seed"
                --det-seed "$detector_seed" --quiet)
        for backend in "${backends[@]}"; do
            if [[ $backend == hybrid-warp && $members -gt 128 ]]; then
                echo "Skipping hybrid-warp for $members members"
                continue
            fi
            # Compare all exported tracks within the same filter backend.
            check_threads=$available
            if [[ $matcher_sweep == 2 ]]; then check_threads=1; fi
            select_variants "$check_threads"
            for mode in "${variants[@]}"; do
                set_matcher_flags "$mode"
                check="$matcher_output/check-$backend-$members-$mode.csv"
                "$tracker" --synthetic 1000 --backend "$backend" --threads "$check_threads" --frames 12 \
                    "${matcher_flags[@]}" "${common[@]}" --tracks-out "$check"
                cmp "$matcher_output/check-$backend-$members-${variants[0]}.csv" "$check"
            done
            printf '%s M=%s: tracker exports match byte-for-byte\n' "$backend" "$members" | tee -a "$matcher_output/correctness.log"
            for count in "${tracker_sizes[@]}"; do
                for threads in "${tracker_threads[@]}"; do
                    select_variants "$threads"
                    for ((repeat=1; repeat<=repeats; ++repeat)); do
                        for ((i=0; i<${#variants[@]}; ++i)); do
                            index=$i
                            if (( repeat % 2 == 0 )); then index=$(( ${#variants[@]} - 1 - i )); fi
                            set_matcher_flags "${variants[index]}"
                            "$tracker" --synthetic "$count" --backend "$backend" --threads "$threads" \
                                --frames "$tracker_frames" --warmup "$tracker_warmup" "${matcher_flags[@]}" \
                                "${common[@]}" --match-csv "$matcher_output/measurements.csv"
                        done
                    done
                done
            done
        done
    done
    python3 bench/summarize.py "$output" "${summary_args[@]}"
    echo "Wrote matcher timings and summaries to $matcher_output"
    exit 0
fi

for count in "${tracks[@]}"; do
    for members in "${ensembles[@]}"; do
        common=(--tracks "$count" --ensemble "$members" --model "$model" --frames "$frames"
                --warmup "$warmup" --seed "$seed" --repeats "$repeats")
        for threads in "${thread_counts[@]}"; do
            "$bench" --backend cpu --threads "$threads" "${common[@]}" --csv "$cpu/filter.csv"
        done
        if [[ $cuda == ON ]]; then
            "$bench" --backend cuda "${common[@]}" --csv "$gpu/filter.csv"
            if (( members <= 128 )); then
                "$bench" --backend cuda-warp "${common[@]}" --csv "$gpu/filter.csv"
            fi
        fi
    done
done

# All backends see the same generated ground truth and detector noise.
for count in "${tracker_sizes[@]}"; do
    for members in "${ensembles[@]}"; do
        backends=(cpu)
        if [[ $cuda == ON ]]; then
            backends+=(hybrid)
            if (( members <= 128 )); then backends+=(hybrid-warp); fi
        fi
        common=(--model "$model" --ensemble "$members" --frames "$tracker_frames" --warmup "$tracker_warmup"
                --seed "$seed" --data-seed "$data_seed" --det-seed "$detector_seed" --quiet)
        for threads in "${tracker_threads[@]}"; do
            for ((repeat=1; repeat<=repeats; ++repeat)); do
                for backend in "${backends[@]}"; do
                    tracker_output=$hybrid
                    if [[ $backend == cpu ]]; then tracker_output=$cpu; fi
                    "$tracker" --synthetic "$count" --backend "$backend" --threads "$threads" \
                        "${common[@]}" --csv "$tracker_output/tracker.csv"
                done
            done
        done
    done
done

if command -v python3 >/dev/null && python3 bench/summarize.py "$output"; then
    echo "Wrote performance summaries to $output/comparison"
else
    echo "Raw CSVs are ready. Run python3 bench/summarize.py locally to summarize them."
fi

if [[ ${ENKF_PROFILE:-0} == 1 || ${ENKF_SANITIZE:-0} == 1 ]]; then
    bash bench/lonestar6/profile.sh "$output" "$cuda" "$available" "$model" "${ensembles[0]}" \
        "$seed" "$data_seed" "$detector_seed"
fi
