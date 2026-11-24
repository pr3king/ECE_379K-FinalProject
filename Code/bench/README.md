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
