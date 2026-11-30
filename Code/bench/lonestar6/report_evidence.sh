#!/bin/bash
set -euo pipefail

output="$1/report-evidence"
build=$2
available=$3
mkdir -p "$output/trace" "$output/sanitizers"

tracks=${ENKF_EVIDENCE_TRACKS:-100000}
workers=${ENKF_EVIDENCE_MATCH_THREADS:-64}
frames=${ENKF_EVIDENCE_FRAMES:-30}
san_tracks=${ENKF_EVIDENCE_SANITIZER_TRACKS:-10000}
for value in "$tracks" "$workers" "$frames" "$san_tracks"; do
    if [[ ! $value =~ ^[1-9][0-9]*$ ]]; then
        echo "Evidence workload settings must be positive integers." >&2
        exit 1
    fi
done
if (( workers > available )); then
    echo "The requested $workers matcher workers exceed the $available CPUs available." >&2
    exit 1
fi

status="$output/status.tsv"
if [[ -e $status ]]; then
    echo "Evidence results already exist. Use a new results directory." >&2
    exit 1
fi
printf 'check\tstatus\texit_code\n' > "$status"
failed=0
record_status() {
    local name=$1 result=$2
    case $result in
        0) printf '%s\tPASS\t0\n' "$name" >> "$status" ;;
        77) printf '%s\tUNAVAILABLE_OR_UNVALIDATED\t77\n' "$name" >> "$status" ;;
        *) printf '%s\tFAIL\t%s\n' "$name" "$result" >> "$status"; failed=1 ;;
    esac
    return "$result"
}
capture() {
    local name=$1 logfile=$2 result=0
    shift 2
    "$@" > "$logfile" 2>&1 || result=$?
    record_status "$name" "$result"
}

synthetic_tracker=("$build/bin/run_tracker" --synthetic)
fixture="$build/bin/test_hybrid_tracker"
final=(--backend hybrid-warp --model ct --ensemble 64 --seed 0 --data-seed 1 --det-seed 0
       --threads 1 --matcher components --match-threads "$workers" --recovery-sort --early-radius --quiet)
printf 'trace_tracks=%s warmup=6 traced_frames=%s matcher_threads=%s sanitizer_tracks=%s\n' \
    "$tracks" "$frames" "$workers" "$san_tracks" > "$output/configuration.txt"
printf 'tracker_flags:' >> "$output/configuration.txt"
printf ' %q' "${final[@]}" >> "$output/configuration.txt"
printf '\n' >> "$output/configuration.txt"

if command -v nsys >/dev/null; then
    trace="$output/trace"
    if capture trace "$trace/profile.log" nsys profile --trace=cuda,nvtx,osrt \
        --sample=none --cpuctxsw=none -o "$trace/final-warp" \
        "${synthetic_tracker[@]}" "$tracks" "${final[@]}" --frames "$((frames + 6))" --warmup 6 \
        --match-csv "$trace/profiled-tracker.csv" &&
        capture trace_export "$trace/export.log" nsys export --type sqlite \
            --output "$trace/final-warp.sqlite" "$trace/final-warp.nsys-rep"; then
        capture warm_frames "$trace/summary.log" python3 bench/summarize_tracker_trace.py \
            "$trace/final-warp.sqlite" "$trace" --frames "$frames" || true
    fi
else
    printf 'trace\tUNAVAILABLE_OR_UNVALIDATED\t77\n' >> "$status"
    failed=1
fi

if command -v compute-sanitizer >/dev/null; then
    sanitizer_check() {
        local tool=$1 name=$2 log=$3 result=0
        shift 3
        compute-sanitizer --tool "$tool" --error-exitcode 1 "$@" > "$log" 2>&1 || result=$?
        if (( result == 0 )) && ! grep -Eq 'ERROR SUMMARY:[[:space:]]+0 errors' "$log"; then
            echo "A zero-error sanitizer summary was not found." >> "$log"
            result=1
        fi
        record_status "$name" "$result"
    }
    for tool in memcheck synccheck; do
        for scope in fixtures final; do
            log="$output/sanitizers/${tool}-${scope}.log"
            run_args=("$fixture")
            if [[ $scope == final ]]; then
                run_args=("${synthetic_tracker[@]}" "$san_tracks" "${final[@]}" --frames 6 --warmup 2)
            fi
            sanitizer_check "$tool" "${tool}_${scope}" "$log" "${run_args[@]}" || true
        done
    done
else
    printf 'compute-sanitizer\tUNAVAILABLE_OR_UNVALIDATED\t77\n' >> "$status"
    failed=1
fi

run_tsan() (
    if [[ -n ${ENKF_TSAN_MODULE:-} ]]; then
        module load "$ENKF_TSAN_MODULE" || return 77
    fi
    bash bench/check_openmp_tsan.sh "$output/tsan"
)
capture openmp_tsan "$output/sanitizers/tsan.log" run_tsan || true
cat "$status"
exit "$failed"
