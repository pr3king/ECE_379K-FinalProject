# EnKF design and performance log

This log records what changed, the hypothesis behind it, the evidence, and the next experiment. Add the job ID, workload, compiler and affinity settings, timings with repeat ranges, correctness checks, and team contributions when new results arrive.

## Presentation direction

The course brief calls for a mixed CPU/GPU program and asks the team to investigate speedup and Amdahl's law. A compelling presentation can answer one question throughout: **How much of the GPU filter's speedup survives in the complete tracker, and what limits the rest?** The project brief is reproduced with the course materials in [Project.pdf](../../example_reports/Project.pdf).

A possible slide sequence:

1. Show one frame's dataflow. The CPU associates detections and manages track IDs. CPU or CUDA kernels predict and update the EnKF ensembles. Show a short local demo if it helps explain the output.
2. Explain the fair baseline. Hold the scene, noise, model, and ensemble size fixed. Sweep CPU threads and compare the two GPU kernel mappings on the same A100 node. Show correctness checks before comparing timings.
3. Show one kernel design change and the evidence behind it. Moving from one CUDA thread per track to one warp per track changed how member state and observation noise were reused. Pair the timing result with the measured update memory traffic.
4. Reveal the gap. The GPU-resident filter had a 10.09× speedup over the best CPU filter at 100,000 tracks. The complete hybrid improved by about 7% in the same job. Use the stage breakdown to explain why, and show the CPU repeat range.
5. Close with the matching experiment. State the hypothesis, the equivalence test, the net tracker result, and what limited it. A result where grouping costs more than it saves is useful evidence when the phase timings explain it.

Preserve the lab-report distinction between unprofiled timings and instrumented kernel measurements. Record each teammate's actual contributions to architecture, coordination, performance work, and software/QA as the course brief requests.

## Iteration 0 · A CPU tracker and a reproducible workload

- The tracker forecasts each cell's state and position uncertainty, associates unlabeled detections, updates matched ensembles, and manages track birth and deletion. The grader sees the hidden ground-truth IDs. The tracker receives only the noisy measurements.
- OpenMP distributes independent tracks across CPU workers. The exact constant-velocity Kalman filter provides a correctness reference for the EnKF. The local GUI visualizes the engine through a separate executable.
- The detector and sequence-loading code already supported synthetic and annotated data. The benchmark job later added deterministic C++ in-memory generation for both filter-only and full-tracker runs, so the target build does not require a display, NumPy, or downloaded data.

## Iteration 1 · Measure filter math and complete tracking separately

- Added the headless `bench_filter` and `run_tracker` workflows. The filter benchmark provides known associations to isolate forecast and update. The tracker benchmark keeps the real association and track lifecycle. It times the tracker step, with synthetic detector time recorded separately.
- Added CUDA EnKF forecast, initialization, and update through the same filter equations. The hybrid transfers predicted statistics and assigned observations, while ensemble state stays on the device. The CPU handles matching and track lifecycle decisions.
- Added the CPU-native and A100 Release builds. The A100 Slurm job builds from a source-only checkout and produces raw timings, comparative summaries, correctness logs, and optional profiler captures. It records the seeds, compiler, affinity, and hardware. Benchmarks separate warmup from steady state.

## Iteration 2 · Reduce CPU contention and GPU memory traffic

- Aligned the CPU ensemble slots and matcher worker buffer headers to 64-byte cache lines. CPU workers maintain private accumulators and noise scratch. Ensemble members for each state component are contiguous.
- Fused position means into existing passes and generated only the Gaussian values used by the observation update. A local A/B at 10,000 tracks and 64 members gave medians of **97.20 → 76.81 ms/frame** at one thread and **15.70 → 12.20 ms/frame** at eight threads. CT and CV coordinate exports matched byte-for-byte in the local checks.
- Kept the one-CUDA-thread-per-track mapping and added a warp-per-track mapping. At 64 members each of 32 lanes handles two members. Warp shuffles reduce statistics, while the lanes retain member state and noise in registers during update. Both A100 mappings compile without register spills in the local compile check.

### Lonestar6 evidence · Job 3610233

One A100 PCIe GPU and two 64-core AMD EPYC 7763 sockets. GCC 11.2.0, CUDA 12.8, CT motion, 64 members, 30 timed frames, three repeats, and OpenMP 1–128 threads (`OMP_PLACES=cores`, `OMP_PROC_BIND=spread`). The process-wide `perf` counters include startup and do not identify migrations during timed frames. A source-only transfer left the Git revision marked `unknown`.

| Tracks | Best CPU filter (ms/frame) | Thread CUDA (ms/frame) | Warp CUDA (ms/frame) | Warp vs. best CPU | Best full CPU (ms/frame) | Best warp hybrid (ms/frame) | Best full speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.0430 | 0.2490 | 0.0283 | 1.52× | — | — | — |
| 1,000 | 0.1105 | 0.2548 | 0.0314 | 3.52× | 0.4163 | 0.3188 | 1.31× |
| 10,000 | 0.5782 | 0.2830 | 0.0919 | 6.29× | 3.0895 | 2.6815 | 1.15× |
| 100,000 | 5.9622 | 1.0328 | 0.5909 | 10.09× | 32.9434 | 30.6888 | 1.07× |

- At 100,000 tracks, 128 CPU threads gave **96.05× filter speedup** (75.0% efficiency) and **18.02× full-tracker speedup** (14.1% efficiency) against the one-thread medians.
- At 100,000 tracks, one warmed Nsight launch per mapping showed the warp forecast moving from **344 to 317 µs** and the warp update from **671 to 365 µs**. Update DRAM traffic fell from **599 to 240 MB**. Warp occupancy was **71.0%** for forecast and **58.2%** for update, close to the register-limited ceilings of **75.0%** and **62.5%**. Relative to the thread CUDA kernel, the unprofiled warp filter was about **1.75×** faster.
- The best warp hybrid configuration used 64 host threads. Its median-total repeat spent **21.10 of 30.69 ms/frame** matching. Forecast and update accounted for about **23.9%** of the fastest CPU tracker's median-total repeat, giving an approximate **1.31×** upper bound if only those two CPU phases became instantaneous and other costs stayed fixed.
- The three 128-thread CPU tracker repeats at 100,000 tracks were **32.35, 32.94, and 71.78 ms/frame**. The best warp hybrid ranged from **30.46 to 30.81 ms/frame**. Treat the 1.07× result as a single-job median and show the range.
- All 20 recorded CPU correctness checks, the hybrid suite, and all 10 GPU comparisons passed. The largest reported CPU/GPU difference in the verification fixtures was about **0.0001 px** versus a **0.05 px** tolerance. All 336 timing rows and expected profiler captures were present.

[Compiled performance report](../report/enkf-performance-3610233.pdf) · [Filter summary](../../../3610233/comparison/filter_summary.csv) · [Tracker summary](../../../3610233/comparison/tracker_summary.csv)

## Iteration 3 · Parallel matching by connected components

**Hypothesis.** The existing matcher already parallelizes gated candidate search. Its global sort and greedy assignment serialize across the frame. If the candidate graph has many small independent components, local sorts plus parallel assignment may offset the cost of grouping.

**Implementation.** `global` retains the existing full ordering. `components` first finds connected components of the normal track–detection edges and then sorts and greedily assigns each component independently. It forms a new graph from recovery edges whose endpoints remain free. The comparator still prioritizes normal over recovery matches, confirmed over tentative tracks within a pass, and resolves equal costs using the original track and measurement indices. Each component claims only its own endpoints, so OpenMP workers can write disjoint outputs. Candidate collection and grouping costs remain visible in the CSV.

**Correctness.** The matcher tests compare against brute force on random scenes and exercise parallel assignment across many disconnected groups with equal costs, confirmed/tentative priority, and recovery edges. The batch job also compares complete coordinate and assignment exports byte-for-byte within each filter backend before timing.

**Next TACC run.** Compare both matchers in one job with the same CPU and warp-hybrid backends, workload, compiler, seeds, and host thread counts. Use 1,000, 10,000 and 100,000 tracks, 64 CT members, six excluded and 30 timed frames, and the 1/2/4/8/16/32/64/128 thread sweep from job 3610233. Alternate matcher order across five repeats. Record grid, candidate search, merge, partition, sort and assignment time, quality, component counts, and the largest component in each pass.

**User-facing latency and throughput.** `filter_finish_ms` is the elapsed tracker time through forecast, matching, and update. It shows how much sooner the updated ensembles are ready. `filter_ms` measures the forecast and update stages alone. Full tracker time includes track management and drives the frames/s and active track-frames/s rates. Compare both new matchers with the archived 3610233 global runs at matching workloads, then use the fresh global/components comparison to quantify the effect of changing the matcher. Keep the earlier filter-only measurements as the kernel-throughput reference.

**Decision rule.** Compare median total and matcher time, together with the min–max ranges and identical output checks. If grouping dominates or one component is large, inspect phase timings before choosing between parallel sorting, reducing candidate work, or an alternative assignment strategy. Use complete tracker times to establish the application-level gain.

### Local check · November 27, 2026

Release CPU-native build, eight OpenMP workers with core binding and spread placement, 64 CT ensemble members, four excluded frames and nine timed frames. Each number is the median of three runs with alternating matcher order. The range in brackets is min–max. All quality metrics agreed between matcher variants.

| Tracks | Global match (ms/frame) | Component match (ms/frame) | Matching speedup | Global tracker (ms/frame) | Component tracker (ms/frame) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 2.51 [2.51–3.57] | 1.14 [1.08–1.23] | 2.20× | 16.76 [15.52–20.06] | 13.88 [13.72–15.23] |
| 100,000 | 28.83 [28.58–28.98] | 11.97 [11.77–12.43] | 2.41× | 148.73 [146.97–151.90] | 131.81 [130.92–143.02] |

The 100,000-track run averaged about 91,716 normal components. The largest had 17 candidate pairs, and the largest surviving recovery component had five. Median sort time dropped from 22.06 to 0.26 ms/frame, with 5.48 ms/frame spent on partitioning. The improved sort performs fewer comparisons because it sorts smaller lists, and several workers can sort at once. The one-thread A/B on TACC will help separate the benefit of decomposition from worker parallelism.

**Batch validation.** The exact transfer archive built and ran in a local CPU smoke test with one and four threads, 30 timed frames and two repeats. The tracker exports matched byte-for-byte, all eight measurement rows went into two paired summaries, and both workload rows joined to job 3610233. The A100 build compiled and linked locally. Runtime verification of the warp hybrid and new Lonestar6 timings are pending. See the [matcher experiment commands](../../bench/README.md#matcher-experiment).
