# Headless EnKF benchmarks

The tracker forecasts a position and its uncertainty for every track, matches
noisy detections to those forecasts, and updates the matched ensembles. The
filter-only benchmark isolates the forecast and update. The full tracker
benchmark measures how much that improvement carries through association,
track management and transfers.

| Executable and backend | What runs inside the measurement |
| --- | --- |
| `bench_filter --backend cpu --threads N` | The CPU EnKF on one thread or OpenMP threads, with one preassigned observation per track per frame |
| `bench_filter --backend cuda` | The CUDA EnKF with input and state resident on one GPU for the timed loop, with the same preassigned observations |
| `run_tracker --backend cpu\|hybrid` | The full tracker with gated matching, track lifecycle and reporting coordinates. The hybrid backend runs EnKF math on one GPU and includes host/device copies and waits in the phase times. |

Both executables exclude the GUI, input generation/loading, grading and output
writes from their timings. The CUDA math-only benchmark skips the matching step
by construction. A GPU implementation of matching would be a separate
experiment if matching or the round trips dominate the hybrid run.

## Local run

From `Code/`:

```bash
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DENKF_BUILD_GUI=OFF
cmake --build build-bench -j
./build-bench/bin/bench_filter --tracks 10000 --threads 1 --repeats 3
./build-bench/bin/bench_filter --tracks 10000 --threads 8 --repeats 3 --verify
```

Build with `-DENKF_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80` in a separate
build directory for an NVIDIA A100. Then run `test_hybrid_tracker` and
`bench_filter --backend cuda --tracks 10000 --verify` on the GPU node. CUDA
supports the EnKF with both CT and CV motion. The exact Kalman filter remains
available on the CPU with `run_tracker --filter kf --model cv`.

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
- To generate track data for the full tracker, use the existing generator. It
  keeps the number of cells fixed with reflecting boundaries and preserves
  density as the image grows. For example, with NumPy installed:

  ```bash
  python3 enkf_data/python/generate_synthetic.py --out data/sweep_100000_bench \
      --tracks 100000 --frames 30 --boundary reflect --seed 1
  ./build-bench/bin/run_tracker data/sweep_100000_bench --threads 8 --backend cpu
  ```

  Use `--backend hybrid` with the CUDA build on the same sequence. To export
  estimated coordinates for a short run, add `--tracks-out FILE`. The full
  tracker CSV averages all requested frames, including first-frame track
  creation. Its `transfer_ms` is already included in the phase times and
  `total_ms_per_frame`.

## UT TACC Lonestar6

Submit from `Code/` on Lonestar6 using your class allocation. The job requests
one A100 node and runs both CPU and CUDA on that node. The suite uses one GPU.
It records the software and node metadata in `environment.txt`.
See the [Lonestar6 user guide](https://docs.tacc.utexas.edu/hpc/lonestar6/).

```bash
# Short trial
ENKF_TRACK_COUNTS="129 1000" ENKF_THREADS="1 4" ENKF_FRAMES=5 ENKF_REPEATS=1 \
    sbatch -A YOUR_ALLOCATION bench/lonestar6/benchmark.slurm

# Main math sweep plus the optional full tracker comparison (NumPy needed)
ENKF_TRACKER_SIZES="1000 10000 100000" ENKF_TRACKER_THREADS=16 \
    sbatch -A YOUR_ALLOCATION bench/lonestar6/benchmark.slurm
```

The default math sweep uses 100, 1,000, 10,000 and 100,000 tracks, 64 members,
30 timed frames, five warmup frames and three repeats. CPU thread counts are
1, 4, 16, 32, 64 and 128, subject to the CPUs visible to the job. To study
ensemble size, use `ENKF_ENSEMBLES="16 64 128"` with fewer track counts or
threads. Outputs go to `$SCRATCH/enkf-<jobid>/` by default. The job prints that
path in `enkf-<jobid>.log`. The standard outputs are `filter.csv` and, when
enabled, `tracker.csv`. Keep the CPU and CUDA measurements from the same
job together.

The job loads GCC, CMake and CUDA modules. You can pin versions with
`ENKF_GCC_MODULE`, `ENKF_CMAKE_MODULE` and `ENKF_CUDA_MODULE` using the names
reported by `module spider`. Set `ENKF_PYTHON` to a Python with NumPy when
running full tracker datasets. For an independent CPU-only scaling job, set
`ENKF_CUDA=OFF` and submit with `sbatch -p development`.

### What to measure for the report

1. **CPU scaling.** At 100,000 tracks and 64 members, plot median frame time
   and speedup relative to one CPU thread. If scaling stalls, compare
   `predict_ms` with `update_ms` and check OpenMP placement and the actual
   thread counts in the CSV.
2. **GPU crossover.** At 64 members, plot median wall time against track
   count for the serial CPU, the fastest measured CPU setting and CUDA.
   Report the first size where CUDA beats the fastest CPU, if it does. Repeat
   at other ensemble sizes to vary the work per track.
3. **Full tracker.** Compare CPU and hybrid at a thread count supported by
   your scaling results. Use the stage breakdown to see whether matching,
   copies, or management account for the time that remains. Show the
   tracking accuracy metrics beside the speedup.

### Profilers

Collect profiler runs separately from the timing sweep. On a GPU compute node,
reload the modules from the job environment and set `bin` to the run's
`build/bin` directory. Use `command -v nsys ncu` to see which tools are on
the path. An interactive A100 allocation uses
`idev -A YOUR_ALLOCATION -p gpu-a100-dev -N 1 -n 1 -t 01:00:00`.

```bash
out="$SCRATCH/enkf-<jobid>"
bin="$out/build/bin"

nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none \
    -o "$out/resident" "$bin/bench_filter" --backend cuda \
    --tracks 100000 --ensemble 64 --warmup 5 --frames 12
nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none \
    -o "$out/hybrid" "$bin/run_tracker" "$out/sweep_100000" --backend hybrid \
    --threads 16 --frames 20
nsys stats --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum "$out/hybrid.nsys-rep"

ncu --set basic --kernel-name 'regex:observation_kernel' --launch-skip 6 --launch-count 1 \
    -o "$out/analysis" "$bin/bench_filter" --backend cuda \
    --tracks 100000 --ensemble 64 --warmup 5 --frames 3
```

In Nsight Systems, inspect the forecast and analysis kernels, PCIe copies,
and gaps between launches. In Nsight Compute, look at occupancy, register
usage and memory throughput. The command skips the initialization kernel and
the five warmup analysis launches. If hardware counters are restricted on the
node, the Nsight Systems trace and benchmark CSV still provide timings.
See the [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/)
and [Nsight Compute CLI guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/).

For a CPU counter run, use `perf stat` on the compute node if available. At a
large track count and frame count, the filter loop dominates the process-wide
counts. Compare `task-clock`, cycles, instructions and cache misses at one
thread and at the thread count where scaling starts to flatten.

```bash
OMP_PLACES=cores OMP_PROC_BIND=spread perf stat -e task-clock,cycles,instructions,cache-misses \
    "$bin/bench_filter" --backend cpu --threads 16 --tracks 100000 --ensemble 64 --frames 50
```
