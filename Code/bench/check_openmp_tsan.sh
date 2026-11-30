#!/bin/bash
set -euo pipefail

output=${1:?Pass a fresh output directory}
mkdir -p "$output"
output=$(cd "$output" && pwd)
source_dir=$(cd "$(dirname "$0")/.." && pwd)
clang=${ENKF_TSAN_CXX:-clang++}

unvalidated() {
    printf '%s\n' "$*" >&2
    exit 77
}

command -v "$clang" >/dev/null || unvalidated "Clang is unavailable. Load an LLVM OpenMP toolchain."
resource=$("$clang" -print-resource-dir)
archer=${ENKF_ARCHER_LIB:-$("$clang" -print-file-name=libarcher.so)}
if [[ -z ${ENKF_ARCHER_LIB:-} && ! -r $archer ]]; then
    archer="$resource/../../libarcher.so"
fi
[[ -r $archer ]] || unvalidated "libarcher.so is unavailable. Set ENKF_ARCHER_LIB to the LLVM Archer library."
archer=$(realpath "$archer")

"$clang" --version
printf 'Archer: %s\n' "$archer"
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=4
export OMP_TOOL=enabled OMP_TOOL_LIBRARIES="$archer"
export TSAN_OPTIONS=ignore_noninstrumented_modules=1:halt_on_error=1:exitcode=66

cat > "$output/control.cpp" <<'CPP'
#include <algorithm>
#include <array>

int main(int argc, char**) {
    if (argc > 1) {
        volatile int shared_value = 0;
        #pragma omp parallel num_threads(4)
        {
            const int value = shared_value;
            shared_value = value + 1;
        }
        return 0;
    }
    std::array<int, 256> values{};
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < static_cast<int>(values.size()); ++i) values[i] = 256 - i;
    std::sort(values.begin(), values.end());
    return values.front() != 1;
}
CPP

"$clang" -O1 -g -fno-omit-frame-pointer -fopenmp -fsanitize=thread \
    "$output/control.cpp" -o "$output/control" > "$output/control-build.log" 2>&1 ||
    unvalidated "Could not build OpenMP/TSan control. See $output/control-build.log."
ldd "$output/control" > "$output/runtime.txt"
if ! grep -q 'libomp\.so' "$output/runtime.txt"; then
    unvalidated "The control must link to LLVM libomp. See $output/runtime.txt."
fi
"$output/control" > "$output/safe-control.log" 2>&1 ||
    unvalidated "The known-safe control failed. See $output/safe-control.log."
race_exit=0
"$output/control" race > "$output/race-control.log" 2>&1 || race_exit=$?
if [[ $race_exit != 66 ]] || ! grep -q 'WARNING: ThreadSanitizer: data race' "$output/race-control.log"; then
    unvalidated "The deliberate race control was not detected. See $output/race-control.log."
fi

# Validate the toolchain before treating tracker warnings as evidence.
clang=$(command -v "$clang")
cmake -S "$source_dir" -B "$output/build" -DCMAKE_CXX_COMPILER="$clang" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENKF_NATIVE=OFF -DENKF_ENABLE_CUDA=OFF \
    -DENKF_BUILD_GUI=OFF -DENKF_DATA_BUILD_TOOLS=OFF \
    -DCMAKE_CXX_FLAGS='-fsanitize=thread -fno-omit-frame-pointer -g' \
    -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread > "$output/tracker-build.log" 2>&1 &&
    cmake --build "$output/build" --target test_tracker -j "${ENKF_BUILD_JOBS:-4}" \
        >> "$output/tracker-build.log" 2>&1 ||
    unvalidated "Could not build tracker with OpenMP/TSan. See $output/tracker-build.log."

ldd "$output/build/bin/test_tracker" > "$output/tracker-runtime.txt"
if ! grep -q 'libomp\.so' "$output/tracker-runtime.txt"; then
    unvalidated "The tracker did not link to LLVM libomp. See $output/tracker-runtime.txt."
fi
"$output/build/bin/test_tracker" > "$output/tracker.log" 2>&1
printf 'OpenMP controls and instrumented tracker tests passed. Logs: %s\n' "$output"
