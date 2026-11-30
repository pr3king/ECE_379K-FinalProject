# Headless EnKF benchmarks

The tracker forecasts a position and its uncertainty for every track, matches
noisy detections to those forecasts, and updates the matched ensembles. The
filter-only benchmark isolates the forecast and update. The full tracker
benchmark measures how much that improvement carries through association,
track management and transfers.

| Executable and backend | What runs inside the measurement |
| --- | --- |
| `bench_filter --backend cpu --threads N` | The CPU EnKF on one thread or OpenMP threads, with one preassigned observation per track per frame |
| `bench_filter --backend cuda` | GPU-resident EnKF with one CUDA thread per track and a layout interleaved across warp lanes |
| `bench_filter --backend cuda-warp` | GPU-resident EnKF with one warp per track, coalesced member loads, and register reductions for ensembles of 2–128 members |
| `run_tracker --backend cpu\|hybrid\|hybrid-warp` | Full tracking with CPU matching and track management. The hybrid backends use the respective CUDA kernels and include host/device copies and waits. |

`run_tracker` receives CPU-generated measurements, runs the chosen tracker
and scores its coordinates against ground truth. Both hybrid variants do
matching and track management on the CPU and run the filter on CUDA. The GUI
is a separate executable for visualization. Neither benchmark needs a window,
display server, or SSH forwarding.

## Laptop and A100 builds

The two CMake presets use separate build directories and the same filter math.
They require CMake 3.21 or newer. Run the commands from `Code/`.

```bash
# Laptop, CPU only
cmake --preset cpu-native
cmake --build --preset cpu-native -j
./build-cpu/bin/bench_filter --tracks 10000 --threads 1 --repeats 3
./build-cpu/bin/bench_filter --tracks 10000 --threads 8 --repeats 3 --verify
```

On an 8-core, 16-thread laptop, compare `--threads 8` and `--threads 16` to
measure the effect of simultaneous multithreading. Both presets use Release
optimization and `-march=native` with GCC or Clang on the machine that builds
them. Build a fresh binary on each machine so its CPU flags fit that host.

```bash
# A100 compute node with the GCC, CMake, and CUDA modules loaded
cmake --preset tacc-a100
cmake --build --preset tacc-a100 -j
./build-tacc-a100/bin/test_hybrid_tracker
./build-tacc-a100/bin/bench_filter --backend cuda --tracks 10000 --verify
./build-tacc-a100/bin/bench_filter --backend cuda-warp --tracks 10000 --verify
```

The A100 build adds the GPU filter and hybrid tracker alongside the CPU
backend. Its CUDA kernels target `sm_80` and support both CT and CV motion.
The exact Kalman filter is available on the CPU with
`run_tracker --filter kf --model cv`.

Use the first A100 run as your baseline. You can implement optimizations here
and check CPU correctness and CUDA compilation before submitting. Tune
OpenMP placement and thread counts on each machine. Measure the effect of
CUDA changes on the A100 using the same input, compiler settings, and seed as
the baseline.

### Workload and timing

- The filter-only executable generates all observations in memory from
  `--tracks`, `--frames`, `--warmup`, `--model` and `--seed`. Each track has
  independent process and measurement noise, a fixed slot and one measurement
  per frame. Run CPU and CUDA from the **same build** with identical settings.
  No input files or Python packages are needed.
- Frame 0 initializes the ensembles. The next `--warmup` frames are discarded
  from timing, then `--frames` forecast/update pairs are timed. GPU upload and
  final download sit outside that window. CPU phase times are wall times and
  CUDA phase times are device-event intervals. Compare **`wall_ms_per_frame`**
  across backends because it includes dispatch and completion on both.
- `--verify` compares every final filtered coordinate against a one-thread CPU
  run using a 0.05 px Euclidean tolerance. The CSV also records final-frame
  position RMSE against synthetic truth. In the full tracker, small floating-point
  differences can change assignments near a gate or a tie, so compare RMSE,
  coverage and ID switches alongside runtime.
- `run_tracker --synthetic N` generates a fixed population in memory with
  reflecting boundaries and approximately constant density. `--data-seed`
  controls the ground truth. All backends with the same settings see identical
  inputs, including the detector noise. `run_tracker PATH` still accepts the
  existing sequence files.

  ```bash
  ./build-cpu/bin/run_tracker --synthetic 100000 --frames 36 --warmup 6 --threads 8 --backend cpu
  ```

  `--frames` is the total number of frames for `run_tracker`. `--warmup 6`
  excludes the first six tracker steps from steady-state timing. The Slurm job
  uses one initialization frame plus `ENKF_WARMUP` warmup frames, then times
  `ENKF_FRAMES` frames for both benchmarks. The tracker records `first_frame_ms`
  separately. Accuracy metrics cover all processed frames. Add `--tracks-out`
  to export estimated coordinates for a short run.
- Tracker time measures the step from detections to updated tracks and includes
  matching, management, CUDA kernels, transfers and waits. Detector time is
  reported separately. Generation, grading and output writes run outside the
  timed tracker step. `transfer_ms` is a subset of the stage times and already
  included in `total_ms_per_frame`.

## UT TACC Lonestar6

The job uses allocation `TRA25006` and requests one `gpu-a100-dev` node for up
to 45 minutes. Submit from the repository root or `Code/`. The job loads GCC,
CMake 3.21+, and CUDA 12+ and builds on the allocated compute node. It then
runs the correctness checks, timing sweeps, and available profilers. Headless
data generation and timing require zero Python packages or downloads. Python
3.6+ is optional for the standard-library summary script. A source-only copy
of `Code/` works and records the commit as `unknown` when Git metadata is absent.
You can select the regular A100 queue with `sbatch -p gpu-a100` if the development
queue is busy.
See the [Lonestar6 user guide](https://docs.tacc.utexas.edu/hpc/lonestar6/).

```bash
# From the repository root
sbatch Code/bench/lonestar6/benchmark.slurm

# From Code/
sbatch bench/lonestar6/benchmark.slurm

# Short timing-only trial from Code/
ENKF_TRACK_COUNTS="129 1000" ENKF_TRACKER_SIZES="129 1000" \
    ENKF_THREADS="1 4" ENKF_FRAMES=5 ENKF_REPEATS=1 ENKF_PROFILE=0 \
    sbatch bench/lonestar6/benchmark.slurm
```

The default uses 64 ensemble members, 30 timed frames, five warmup frames, and
three repeats. The filter sweep uses 100, 1,000, 10,000, and 100,000 tracks. The
full tracker uses 1,000, 10,000, and 100,000 tracks. Both sweep CPU thread counts
of 1, 2, 4, 8, 16, 32, 64, and 128 within the job's affinity and OpenMP limits.
The full tracker evaluates each hybrid backend at the same host thread counts
as its CPU baseline. Both sweeps use the warp variant for sizes up to 128
members. The job checks tracker and filter outputs against the CPU before timing.

`ENKF_TRACK_COUNTS` and `ENKF_TRACKER_SIZES` select workload sizes. An empty
`ENKF_TRACKER_SIZES` runs the filter sweep only. Use `ENKF_ENSEMBLES="16 64 128"`
to study work per track and `ENKF_THREADS` or `ENKF_TRACKER_THREADS` to limit
the thread sweep. The script always includes one CPU thread. `ENKF_SEED`,
`ENKF_DATA_SEED`, and `ENKF_DET_SEED` control the reproducible inputs.

The job prefers `gcc/11.2.0` and `cuda/12.8`, the toolchain from the SGEMM
lab example. It tries other visible CUDA 12.x modules if needed and checks
the versions of the tools it actually loads. Override module selection with
`ENKF_GCC_MODULE`, `ENKF_CMAKE_MODULE`, or `ENKF_CUDA_MODULE` if needed.
`ENKF_CUDA=OFF sbatch -p development` with the same script runs the CPU-only
version. The job defaults to `OMP_PLACES=cores` and `OMP_PROC_BIND=spread`.

### Results to keep

Files go to `$SCRATCH/enkf/results/<jobid>/` by default. The job prints the path in
`enkf-<jobid>.log`.

| Path inside the results folder | What it gives you |
| --- | --- |
| `cpu-only/` | CPU `filter.csv` and `tracker.csv`, correctness log, and `perf` captures when available |
| `gpu/` | GPU-resident `filter.csv` with both kernel mappings, correctness log, and Nsight Compute captures |
| `hybrid/` | `tracker.csv` for both hybrid variants, correctness log, and Nsight Systems captures |
| `comparison/` | Cross-backend `filter_summary.csv` and `tracker_summary.csv` with median/min/max, throughput, efficiency, and speedup against CPU baselines |
| `setup/` | Module load log, environment and tool versions, GPU inventory, profiler status, and the build with `compile_commands.json` |

The job generates summaries when `python3` is available. You can regenerate
them after copying the raw CSVs with `python3 bench/summarize.py RUN_DIRECTORY`.

### What to measure for the report

1. **CPU strong scaling.** At a fixed track count and ensemble size, plot
   throughput and median frame time versus threads, with min–max bars. Report
   speedup as `T1 / Tp` and parallel efficiency as `T1 / (p × Tp)`.
2. **GPU crossover.** At 64 members, plot median wall time against track
   count for the serial CPU, the fastest measured OpenMP setting, and both
   CUDA mappings. At each workload use the faster CUDA result for the speedup
   relative to the fastest OpenMP result. Repeat at other ensemble sizes to
   vary the work per track.
3. **Full tracker.** Compare the best hybrid with the best CPU-only tracker
   and show the same-host-thread comparison. Plot a stage breakdown and show
   coverage, RMSE, and ID switches beside the speedup. The summary includes an
   Amdahl estimate `1 / (1 − f)`, where `f` is the fastest CPU tracker's timed
   forecast-plus-update share. This estimates the ceiling when only those two
   stages accelerate. The hybrid may also change management cost and adds
   transfer overhead. Show transfer as a subset of stage times.

### Profilers

The job runs separate profiler passes after the timing sweep. Set
`ENKF_PROFILE=0` for timing only. `ENKF_PROFILE_TRACKS` and
`ENKF_PROFILE_THREADS` select the profiler case. The job checks that Nsight
Compute can read a numeric `sm__cycles_elapsed.avg` before collecting detailed
counters. If access is denied, it records `ERR_NVGPUCTRPERM` and continues
with the other measurements. See `setup/profile-status.txt` for the status
and `gpu/profiles/ncu-counter-check.log` for the counter check. Use
`ENKF_SANITIZE=1` to add Compute Sanitizer memcheck and synccheck.

```bash
ENKF_SANITIZE=1 ENKF_TRACK_COUNTS=10000 ENKF_TRACKER_SIZES=10000 \
    ENKF_THREADS="1 16" ENKF_PROFILE_TRACKS=10000 \
    sbatch bench/lonestar6/benchmark.slurm
```

- **`perf stat`** records CPU task-clock, cycles, instructions, cache misses,
  context switches and migrations at one thread and the selected profile
  thread count. Counters cover the whole benchmark process, including setup.
- **Nsight Compute** captures one steady-state forecast and update launch per
  CUDA mapping. Use registers/thread, achieved occupancy, SM and DRAM
  utilization, DRAM bytes, global-load sectors/request, and warp stalls to
  explain the difference. Compare profiler results with each other and use the
  unprofiled `filter.csv` for headline speedups. The EnKF workload includes
  random number generation and transcendental functions, so use track updates/s
  as the throughput unit. [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- **Nsight Systems** traces each hybrid backend. Inspect kernel execution,
  H2D/D2H copies, CUDA synchronization, and gaps between launches. The trace
  and job timing CSVs remain useful when hardware counters are unavailable.
  [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/)

## Matcher experiment

[Performance log and presentation plan](../docs/planning/performance-log.md)

`bench/lonestar6/matcher.slurm` uses allocation `TRA25006` and the
`gpu-a100-dev` queue on Lonestar6. The batch job loads GCC, CMake and CUDA on
the compute node, finds Python 3, builds the headless binaries, and generates
the synthetic inputs in memory. It compares
`--matcher global` versus `--matcher components`. Each case holds the filter
backend, input and host thread count fixed. The job verifies equal exported
tracks first, then alternates matcher order across timed repeats.

From the local directory containing `Code/` and `3610233/`, bundle the code
and the two small historical tracker CSVs.

```bash
tar --exclude='Code/build' --exclude='Code/build-*' \
    --exclude='Code/data' --exclude='Code/example_reports' \
    --exclude='Code/.venv' --exclude='Code/figures' \
    -czf enkf-matcher-source.tar.gz Code \
    3610233/cpu-only/tracker.csv 3610233/hybrid/tracker.csv
scp enkf-matcher-source.tar.gz prk565@ls6.tacc.utexas.edu:
ssh prk565@ls6.tacc.utexas.edu
```

On Lonestar6, unpack into a separate directory so your previous checkout
and job remain available.

```bash
mkdir -p "$WORK/enkf-matcher"
tar -xzf ~/enkf-matcher-source.tar.gz -C "$WORK/enkf-matcher"
cd "$WORK/enkf-matcher/Code"
sbatch bench/lonestar6/matcher.slurm
```

The defaults are CPU and warp-hybrid, 1,000, 10,000 and 100,000 tracks, 64 CT
members, 1/2/4/8/16/32/64/128 host threads within the allocation, 30 timed
frames after six excluded frames, and five repeats. The sizes, seeds, timing
window, and thread sweep match job 3610233. The reference CSVs are optional.
For a short smoke run, set `ENKF_TRACKER_SIZES=1000`,
`ENKF_TRACKER_THREADS="1 8"`, `ENKF_FRAMES=5` and `ENKF_REPEATS=1` before
`sbatch`. Use the full sweep for report timings.

Results go under `$SCRATCH/enkf/results/<jobid>/`.

- `matcher/measurements.csv` has one row per repeat. Stage timings average
  across timed frames and graph maxima cover all timed frames. The matcher
  measures the grid, candidate search, candidate-buffer merge, graph
  partitioning, sorting, and assignment. Component counts and eligible
  recovery edges are recorded for the components variant.
- `matcher/summary.csv` has paired medians, ranges, quality checks and
  speedups. Compare `filter_finish_ms` (forecast + match + update) to see how
  much sooner the update stage completes, and `filter_ms` (forecast + update)
  to see how long the two filter stages actually took. `total_ms` also
  includes track management. It excludes the synthetic detector, grading,
  and output I/O. Hybrid transfers are already included in the stage times.
  Throughput is reported in frames/s and active track-frames/s. The latter
  counts tracks on each processed frame, including coasting tracks.
- `matcher/historical_comparison.csv` lines up comparable tracker workloads
  from job 3610233 with both new versions when the reference CSVs are
  available. Use it to check the new global baseline against the older job.
  Use the paired results from the same job for the matcher speedup. The
  standalone filter benchmark from 3610233 remains the kernel-throughput
  reference.
- `matcher/correctness.log` and `setup/environment.txt` record the export
  checks, compiler and module versions, hardware, and OpenMP core binding.

To bring the results back, substitute the ID printed by `sbatch` and bundle
the result files on Lonestar6.

~~~bash
job_id=1234567
tar -czf "$HOME/enkf-matcher-$job_id.tar.gz" \
    -C "$SCRATCH/enkf/results/$job_id" matcher setup/environment.txt
~~~

On your local machine, use the same job ID.

~~~bash
job_id=1234567
scp "prk565@ls6.tacc.utexas.edu:enkf-matcher-$job_id.tar.gz" .
mkdir -p "$job_id"
tar -xzf "enkf-matcher-$job_id.tar.gz" -C "$job_id"
~~~

## Matcher tuning experiment

Transfer a fresh source archive using the [matcher experiment commands](#matcher-experiment).
The two historical CSVs are optional for this job. On Lonestar6, unpack the
archive, enter `Code/`, and submit:

```bash
sbatch bench/lonestar6/matcher_tuning.slurm
```

The job builds on the A100 node using the same module setup. It checks
byte-identical exports within each backend, then compares the original
component matcher with direct recovery sorting, early radius rejection,
a separate matcher thread count, and all three switches together. It
reverses the order on alternating repeats. Defaults are CPU and warp
hybrid, 1,000/10,000/100,000 tracks, 1/8/64 tracker threads, up to 64
matcher workers in the split case, 64 CT members, and five repeats of
30 timed frames. Set `ENKF_MATCHER_WORKERS` to try a different split. A
standalone split case is redundant when both worker counts are equal.

Find raw repeats, correctness logs, and the paired summary in
`$SCRATCH/enkf/results/<jobid>/tuning/`. Each speedup uses the same-job
component matcher at the same backend, track count, and base tracker
thread count. The summary gives the full-frame min–max range, matcher
phases and time through update. To retrieve these results using the
archive commands above, substitute `tuning` for `matcher`.

The same controls are available locally in the headless binary:

```bash
./build-cpu/bin/run_tracker --synthetic 10000 --backend cpu --threads 8 --matcher components
./build-cpu/bin/run_tracker --synthetic 10000 --backend cpu --threads 8 --matcher components --recovery-sort
```

## Final report evidence

Transfer a fresh source archive using the [matcher experiment commands](#matcher-experiment).
Generate the archive with `Code/` alone. Historical CSVs are optional.
Submit from its `Code/` directory on Lonestar6.

```bash
sbatch bench/lonestar6/report_evidence.slurm
```

The focused job uses `TRA25006` on `gpu-a100-dev` and builds with the same
module setup. It traces the job 3618970 final configuration at 100,000
synthetic tracks, one host worker outside matching and 64 matcher workers.
It marks only the 30 tracker frames after the six excluded frames. The detector
and grader sit outside those ranges. A separate build enables NVTX for this
job. The original benchmark presets default to instrumentation off.

The job also runs Compute Sanitizer `memcheck` and `synccheck` on both the
hybrid fixtures and a 10,000-track run with the final tuning flags. A passing
log requires a zero-error summary. Pull these results from
`$SCRATCH/enkf/results/<jobid>/`:

- `report-evidence/status.tsv` and `configuration.txt` record which checks ran
  and the exact workload.
- `report-evidence/trace/mean.csv` and `frames.csv` contain the warmed-phase
  measurements. The exclusive columns add up to frame time. GPU kernel and
  H2D/D2H/D2D spans are disjoint in that breakdown, with simultaneous GPU work
  in `gpu_overlap_ms`. `host_wait_only_ms` counts synchronous CUDA API time
  outside GPU activity. `host_other_ms` is the remaining wall time, including
  host work, launch overhead and any waits outside the identified APIs.
- `report-evidence/trace/final-warp.nsys-rep` and `final-warp.sqlite` support
  inspection and reanalysis. The `gpu_active_with_blocking_api_ms` and
  `gpu_active_without_blocking_api_ms` fields describe the timeline. The
  latter can contain host launch overhead and does not directly measure
  useful concurrent CPU work. `gpu_kernel_pct` in the mean CSV is the mean of
  the per-frame kernel shares. Keep original unprofiled medians for speedups.
- `report-evidence/sanitizers/` contains the sanitizer logs.
  `setup/environment.txt` records compilers, modules and placement.

The batch job attempts the CPU race check when a compatible Clang, LLVM
`libomp` and Archer are available. If needed, submit with
`ENKF_TSAN_MODULE` or `ENKF_ARCHER_LIB` set for the installed toolchain.
This also runs on a CPU-only system with that toolchain:

```bash
bash bench/check_openmp_tsan.sh /tmp/enkf-openmp-tsan
```

It requires a known-safe control to complete and a deliberately racy
control to trigger TSan before it tests the tracker. An unavailable or
unvalidated setup is reported separately from a passed tracker check.
[LLVM Archer](https://github.com/llvm/llvm-project/tree/main/openmp/tools/archer)
· [Nsight Systems export and analysis](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)
· [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
