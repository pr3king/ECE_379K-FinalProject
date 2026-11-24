#!/bin/bash
# Called by benchmark.slurm on its compute node after the unprofiled timing runs.
set -euo pipefail

output=$1
cuda=$2
available=$3
model=$4
members=$5
seed=$6
data_seed=$7
detector_seed=$8
bin="$output/setup/build/bin"
status="$output/setup/profile-status.txt"
: > "$status"

capture() {
    local name=$1
    local log="$profiles/$name.log"
    shift
    if "$@" > "$log" 2>&1; then
        printf '%s: OK\n' "$name" >> "$status"
    else
        printf '%s: failed, see %s\n' "$name" "${log#"$output"/}" >> "$status"
        return 1
    fi
}

check_ncu_counters() {
    local log="$profiles/ncu-counter-check.log"
    if ncu --kernel-name 'regex:forecast_kernel' --launch-count 1 \
        --metrics sm__cycles_elapsed.avg --clock-control none --page details --print-units base \
        "$bin/bench_filter" --backend cuda --tracks 129 --warmup 0 --frames 1 \
        "${common[@]}" > "$log" 2>&1 &&
        awk '$1 == "sm__cycles_elapsed.avg" {
                 gsub(/,/, "", $NF)
                 if ($NF ~ /^[0-9]+(\.[0-9]+)?$/ && $NF + 0 > 0) found = 1
             } END { exit !found }' "$log"; then
        echo "ncu-counter-check: OK" >> "$status"
        return 0
    fi
    if awk '/ERR_NVGPUCTRPERM/ { denied = 1 } END { exit !denied }' "$log"; then
        echo "ncu-counter-check: ERR_NVGPUCTRPERM; skipped Nsight Compute counters" >> "$status"
    else
        echo "ncu-counter-check: no numeric cycle count; skipped Nsight Compute counters" >> "$status"
    fi
    printf 'See %s\n' "${log#"$output"/}" >> "$status"
    return 1
}

tracks=${ENKF_PROFILE_TRACKS:-100000}
threads=${ENKF_PROFILE_THREADS:-16}
if (( threads > available )); then threads=$available; fi
common=(--model "$model" --ensemble "$members" --seed "$seed")

if [[ ${ENKF_PROFILE:-0} == 1 ]]; then
    profiles="$output/cpu-only/profiles"
    mkdir -p "$profiles"
    if command -v perf >/dev/null; then
        cpu_counts=(1)
        if (( threads > 1 )); then cpu_counts+=("$threads"); fi
        for count in "${cpu_counts[@]}"; do
            capture "perf-$count" perf stat --no-big-num -x, -o "$profiles/perf-$count.csv" \
                -e task-clock,cycles,instructions,cache-misses,context-switches,cpu-migrations \
                "$bin/bench_filter" --backend cpu --threads "$count" --tracks "$tracks" \
                --warmup 5 --frames 30 "${common[@]}" || true
        done
    else
        echo "perf: unavailable" >> "$status"
    fi

    if [[ $cuda == ON ]]; then
        backends=(cuda)
        if (( members <= 128 )); then backends+=(cuda-warp); fi

        profiles="$output/gpu/profiles"
        mkdir -p "$profiles"
        if ! command -v ncu >/dev/null; then
            echo "ncu: unavailable" >> "$status"
        elif check_ncu_counters; then
            for backend in "${backends[@]}"; do
                for phase in forecast observation; do
                    skip=5  # skip warmup forecasts
                    if [[ $phase == observation ]]; then skip=6; fi  # also skip initialization
                    name="ncu-$backend-$phase"
                    if capture "$name" ncu --force-overwrite --export "$profiles/$name" \
                        --kernel-name "regex:${phase}_kernel" --launch-skip "$skip" --launch-count 1 \
                        --section LaunchStats --section Occupancy --section SpeedOfLight \
                        --section MemoryWorkloadAnalysis_Tables --section WarpStateStats \
                        "$bin/bench_filter" --backend "$backend" --tracks "$tracks" \
                        --warmup 5 --frames 2 "${common[@]}"; then
                        capture "$name-export" ncu --import "$profiles/$name.ncu-rep" \
                            --page raw --csv --log-file "$profiles/$name.csv" || true
                    fi
                done
            done
        fi

        profiles="$output/hybrid/profiles"
        mkdir -p "$profiles"
        if command -v nsys >/dev/null; then
            for backend in "${backends[@]}"; do
                hybrid=hybrid${backend#cuda}
                name="nsys-$hybrid"
                if capture "$name" nsys profile --force-overwrite=true --trace=cuda,osrt \
                    --sample=none --cpuctxsw=none -o "$profiles/$name" \
                    "$bin/run_tracker" --synthetic "$tracks" --frames 14 --warmup 6 \
                    --backend "$hybrid" --threads "$threads" "${common[@]}" \
                    --data-seed "$data_seed" --det-seed "$detector_seed" --quiet; then
                    capture "$name-stats" nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
                        "$profiles/$name.nsys-rep" || true
                fi
            done
        else
            echo "nsys: unavailable" >> "$status"
        fi
    fi
fi

if [[ ${ENKF_SANITIZE:-0} == 1 && $cuda == ON ]]; then
    profiles="$output/hybrid/profiles"
    mkdir -p "$profiles"
    if command -v compute-sanitizer >/dev/null; then
        for tool in memcheck synccheck; do
            capture "$tool" compute-sanitizer --tool "$tool" --error-exitcode 1 \
                "$bin/test_hybrid_tracker" || true
        done
    else
        echo "compute-sanitizer: unavailable" >> "$status"
    fi
fi

cat "$status"
