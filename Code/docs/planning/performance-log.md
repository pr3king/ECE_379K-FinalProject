# EnKF design and performance log

This log records what changed, the hypothesis behind it, the evidence, and the next experiment. Add the job ID, workload, compiler and affinity settings, timings with repeat ranges, correctness checks, and team contributions when new results arrive.

## Presentation direction

The course brief calls for a mixed CPU/GPU program and asks the team to investigate speedup and Amdahl's law. A compelling presentation can answer one question throughout: **How much of the GPU filter's speedup survives in the complete tracker, and what limits the rest?** The project brief is reproduced with the course materials in [Project.pdf](../../example_reports/Project.pdf).

A possible slide sequence:

1. Show one frame's dataflow. The CPU associates detections and manages track IDs. CPU or CUDA kernels predict and update the EnKF ensembles. Show a short local demo if it helps explain the output.
2. Explain the fair baseline. Hold the scene, noise, model, and ensemble size fixed. Sweep CPU threads and compare the two GPU kernel mappings on the same A100 node. Show correctness checks before comparing timings.
3. Show one kernel design change and the evidence behind it. Moving from one CUDA thread per track to one warp per track changed how member state and observation noise were reused. Pair the timing result with the measured update memory traffic.
4. Reveal the gap. The GPU-resident filter had a 10.09× speedup over the best CPU filter at 100,000 tracks. The complete hybrid improved by about 7% in the same job. Use the stage breakdown to explain why, and show the CPU repeat range.
5. Show job 3617744. At 100,000 tracks, the 64-thread warp hybrid spent 23.14 → 13.21 ms/frame matching and 32.89 → 22.80 ms/frame in the tracker. Show the sort savings, the cost of partitioning, and the 1,000-track cases where the added work outweighed the savings.
6. If time allows, follow with job 3618970. At 100,000 tracks, giving the matcher 64 workers while using one worker for the rest of the hybrid tracker produced most of the gain. The same split regressed at 1,000 tracks. [TACC tuning results](#lonestar6-job-3618970)

Preserve the lab-report distinction between unprofiled timings and instrumented kernel measurements. Record each teammate's actual contributions to architecture, coordination, performance work, and software/QA as the course brief requests.

Use the [before-and-after code excerpts](#before-and-after-code-excerpts) to explain the CUDA lane mapping and the matcher’s independent work units. Put the corresponding measurement alongside each excerpt. The CPU implementation excerpts can serve as backup slides.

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

**TACC experiment design.** Compare both matchers in one job with the same CPU and warp-hybrid backends, workload, compiler, seeds, and host thread counts. Use 1,000, 10,000 and 100,000 tracks, 64 CT members, six excluded and 30 timed frames, and the 1/2/4/8/16/32/64/128 thread sweep from job 3610233. Alternate matcher order across five repeats. Record grid, candidate search, merge, partition, sort and assignment time, quality, component counts, and the largest component in each pass.

**User-facing latency and throughput.** `filter_finish_ms` is the elapsed tracker time through forecast, matching, and update. It shows how much sooner the updated ensembles are ready. `filter_ms` measures the forecast and update stages alone. Full tracker time includes track management and drives the frames/s and active track-frames/s rates. Compare both new matchers with the archived 3610233 global runs at matching workloads, then use the fresh global/components comparison to quantify the effect of changing the matcher. Keep the earlier filter-only measurements as the kernel-throughput reference.

**Decision rule.** Compare median total and matcher time, together with the min–max ranges and identical output checks. If grouping dominates or one component is large, inspect phase timings before choosing between parallel sorting, reducing candidate work, or an alternative assignment strategy. Use complete tracker times to establish the application-level gain.

### Local check · November 27, 2026

Release CPU-native build, eight OpenMP workers with core binding and spread placement, 64 CT ensemble members, four excluded frames and nine timed frames. Each number is the median of three runs with alternating matcher order. The range in brackets is min–max. All quality metrics agreed between matcher variants.

| Tracks | Global match (ms/frame) | Component match (ms/frame) | Matching speedup | Global tracker (ms/frame) | Component tracker (ms/frame) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 2.51 [2.51–3.57] | 1.14 [1.08–1.23] | 2.20× | 16.76 [15.52–20.06] | 13.88 [13.72–15.23] |
| 100,000 | 28.83 [28.58–28.98] | 11.97 [11.77–12.43] | 2.41× | 148.73 [146.97–151.90] | 131.81 [130.92–143.02] |

The 100,000-track run averaged about 91,716 normal components. The largest had 17 candidate pairs, and the largest surviving recovery component had five. Median sort time dropped from 22.06 to 0.26 ms/frame, with 5.48 ms/frame spent on partitioning. The improved sort performs fewer comparisons because it sorts smaller lists, and several workers can sort at once. The one-thread A/B on TACC will help separate the benefit of decomposition from worker parallelism.

**Batch validation.** The exact transfer archive built and ran in a local CPU smoke test with one and four threads, 30 timed frames and two repeats. The tracker exports matched byte-for-byte, all eight measurement rows went into two paired summaries, and both workload rows joined to job 3610233. The A100 build compiled and linked locally before the Lonestar6 run. See the [matcher experiment commands](../../bench/README.md#matcher-experiment).

### Lonestar6 evidence · Job 3617744 · November 27, 2026

The job completed all **480 timing runs** across **48 paired configurations** on `c301-001`, the same node recorded in job 3610233. Both runs used GCC 11.2.0, CUDA 12.8, the A100 PCIe backend, and the 128-core dual-socket EPYC host with OpenMP core places and spread binding. Job 3617744 used the workload and repeat order above. The local copy contains both reproducible summaries. All 23 CPU checks, the CUDA hybrid suite, and all 10 GPU verification cases passed. The 1,000-track verification exports matched byte-for-byte within both backends. All seven recorded quality fields agreed across repeats and matcher modes within each of the 48 configurations.

#### Best observed full-tracker times

Times are medians in ms/frame. The number in parentheses is the host thread count. Each column takes the fastest median over the tested thread counts.

| Tracks | Backend | 3610233 global | 3617744 global | 3617744 components | Same-job best-to-best speedup |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,000 | CPU | 0.416 (128) | 0.448 (64) | 0.484 (64) | 0.93× |
| 1,000 | Warp hybrid | 0.319 (1) | 0.333 (1) | 0.274 (1) | 1.21× |
| 10,000 | CPU | 3.090 (128) | 3.237 (128) | 2.546 (128) | 1.27× |
| 10,000 | Warp hybrid | 2.682 (1) | 2.835 (1) | 1.924 (1) | 1.47× |
| 100,000 | CPU | 32.943 (128) | 34.999 (128) | 24.659 (128) | 1.42× |
| 100,000 | Warp hybrid | 30.689 (64) | 32.695 (16) | 22.364 (1) | 1.46× |

Matching and full-frame medians improved at **every tested thread count** on both backends at 10,000 and 100,000 tracks. At 100,000 tracks, the full-frame min–max repeat ranges were disjoint in 15 of the 16 comparisons. At 1,000 tracks, both backends improved with one thread and regressed at every tested thread count above one. For example, at 64 threads on the small hybrid scene, sorting saved 0.080 ms/frame, while partitioning and extra assignment time cost about 0.099 ms/frame combined.

The historical CSV joins all 48 workloads. At 100,000 tracks, the best new component runs were 1.34× faster for CPU and 1.37× faster for warp hybrid than their respective best runs in 3610233. The fresh global baseline for the 64-thread hybrid was itself 7.2% slower than its historical counterpart (32.89 versus 30.69 ms/frame). Use the paired settings within 3617744 for the optimization claim.

#### Same-thread comparison at 100,000 tracks

Each arrow is global → components. Values are medians in ms/frame except throughput and speedup. Brackets show min–max full-frame repeat times.

| Backend and host threads | Matching | Elapsed through update | Forecast + update stages | Complete tracker | Tracker speedup | Frames/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU, 128 | 23.53 → 13.70 | 31.59 → 21.34 | 8.07 → 7.51 | 35.00 [34.82–35.31] → 24.66 [24.09–26.10] | 1.42× | 28.57 → 40.55 |
| Warp hybrid, 64 | 23.14 → 13.21 | 29.16 → 19.20 | 6.00 → 5.97 | 32.89 [32.71–33.39] → 22.80 [22.41–23.14] | 1.44× | 30.40 → 43.86 |
| Warp hybrid, 1 | 28.53 → 17.53 | 32.56 → 21.67 | 4.06 → 4.14 | 33.29 [33.00–33.35] → 22.36 [22.19–22.51] | 1.49× | 30.04 → 44.71 |

- **Sort savings paid for partitioning.** The 64-thread hybrid collected about 152,095 candidate pairs per frame across both passes. The normal pass found roughly 88,271 components per frame, with a maximum of 32 pairs in any normal component. The biggest recovery component had six pairs. Sort time fell from 17.08 to 0.50 ms/frame, against 6.22 ms/frame of new partitioning work. Matching still accounted for about 58% of the improved 64-thread frame time.
- **The ensembles were ready sooner because the CPU matched sooner.** The 64-thread hybrid completed the update 9.96 ms/frame earlier, while the two filter stages changed by about 0.03 ms/frame. The global run spent about 70% of frame time matching. Amdahl's law with that fraction and the 1.75× matcher speedup predicts 1.43× for the full tracker if other stages stay fixed. The measured speedup was 1.44×.
- **Graph decomposition helps even on one core.** At one host thread, the hybrid's sort fell from 15.35 to 0.82 ms/frame and matching sped up 1.63×. With components enabled, 64 host threads cut candidate search from 10.43 to 1.56 ms/frame versus one thread, but time in partitioning, the filter stages, grid construction, and track management increased. The one-thread hybrid produced the fastest full-frame median, while 64 threads produced the fastest median through update. Their full-frame repeat ranges overlap, so treat the full-frame ordering as tentative. This sweep gives phase costs and leaves the cause of the higher threaded costs open.
- **The CPU gained too.** With the same component matcher, the best hybrid was 1.10× faster than the best CPU tracker at 100,000 tracks. The optimized CPU alone finished faster than either job's best global warp hybrid. These application ratios and the earlier 10.09× filter-only result measure different scopes.

#### Presentation notes

- Use the **100,000-track, 64-thread warp hybrid** for the matched before-and-after slide. Pair a stage breakdown with the Amdahl estimate, then show the sort savings and partition cost inside the matching bar. If stacking stages, take all timings from the same median-total repeat so the bar sums to that repeat's full-frame time.
- Plot full-frame median and min–max versus host thread count for 1,000 and 100,000 tracks. Mark the one-thread hybrid result to show that decomposing the problem saved work even before adding workers. The 1,000-track crossover explains why matcher and thread count should be evaluated together.
- State the scope of the evidence. This sweep used one A100 node and one seed per synthetic workload with mostly small components. Dense or more ambiguous scenes could form larger components. A density or gate-width sweep would test that limit before choosing a default across workloads.

[Raw timing runs](../../../3617744/matcher/measurements.csv) · [Paired summary](../../../3617744/matcher/summary.csv) · [Historical comparison](../../../3617744/matcher/historical_comparison.csv) · [Environment](../../../3617744/setup/environment.txt)

## Before and after code excerpts

These excerpts omit surrounding code and timing calls. The CPU changes compare commits `b4ebb9a` and `c7b9a40`. The CUDA and matcher excerpts show the two paths used in the corresponding A/B runs.

### CPU filter · Accumulate the mean while updating each member

**Before.** The filter updated the ensemble in place. Reading the updated position later required a separate mean pass. This is the body of the old mean loop.

```cpp
for (int m = 0; m < L.M; ++m) {
    sx += ens[m * L.stride_m];
    sy += ens[L.stride_d + m * L.stride_m];
}
```

**After.** Inside the existing member-update loop, accumulate the position from each value just computed. The filter returns the mean and the CPU tracker stores it in `means_[s]`.

```cpp
for (int d = 0; d < N; ++d) {
    const float updated = x[d * L.stride_d] + (K[d][0] * ix + K[d][1] * iy);
    x[d * L.stride_d] = updated;
    if (d == 0) sum.x += updated;
    if (d == 1) sum.y += updated;
}
// After the outer member loop:
return {sum.x / M, sum.y / M};
```

The same change set switched observation noise from `normals4` to `normals2` because the observation has two coordinates. The local 10,000-track, eight-thread time fell from **15.70 to 12.20 ms/frame** for the combined CPU changes. That A/B measured the changes together. [Filter update source](../../engine/include/enkf/engine/filters.hpp#L145) · [CPU filter policy](../../engine/include/enkf/engine/tracker.hpp#L150)

### CPU memory layout · Separate worker buffer headers

**Before.** Workers already appended to separate vectors. Adjacent vector headers could occupy the same cache line.

```cpp
std::vector<std::vector<Pair>> local_;
```

**After.** Each header starts on a 64-byte cache-line boundary. Each worker still writes to its own buffer, and the merge reserves the final capacity before copying candidates.

```cpp
struct alignas(cache_line_bytes) CandidateBuffer {
    std::vector<Pair> pairs;
};
std::vector<CandidateBuffer> local_;
```

The CPU ensemble change applies the same principle to track state using an aligned allocation and a stride rounded up to a multiple of 64 bytes. The layout reduces the opportunity for false sharing at those boundaries. Attribute the measured speedup to the combined CPU changes. [Worker buffers and merge](../../engine/include/enkf/engine/matcher.hpp#L239) · [Aligned CPU ensemble](../../engine/include/enkf/engine/tracker.hpp#L125)

### CUDA update · Map one warp to a track

**Before.** Each CUDA thread mapped to one track and processed all its members. The benchmarked thread-per-track path already used an interleaved layout across tracks. Its update kept observation noise in device scratch.

```cuda
const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
// In the update branch, with state, layout, and observation already selected:
float* noise = track_data(scratch, i, 2 * static_cast<size_t>(members));
means[i] = enkf_analysis<Model::N>(state, layout, z.x, z.y, sigma, seed, frame,
                                  track.uid, noise, warp_size);
```

**After.** All 32 lanes share one track index. At 64 members, each lane works on two members. Neighboring lanes load adjacent member values for each state dimension. Each lane reuses its member state and noise across the update, and warp shuffles combine the lane-local sums.

```cuda
const uint32_t i = blockIdx.x * warps_per_block + threadIdx.x / warp_size;
if (i >= count) return;
const int lane = threadIdx.x % warp_size;
float member[Tiles][N];
FilterPoint noise[Tiles];
// Inside the tile loop:
const int m = tile * warp_size + lane;
// Inside the state-dimension loop:
member[tile][d] = state[d * stride + m];
mean[d] += member[tile][d];
// After the tile loop:
for (int d = 0; d < N; ++d) mean[d] = warp_sum(mean[d]) / members;
```

For the profiler slide, pair the indexing change with the warmed A100 update result in job 3610233, **671 → 365 µs** and **599 → 240 MB** of DRAM traffic at 100,000 tracks. The local A100-target compile reported zero register spills for the profiled mapping. [Thread-per-track update and warp reduction](../../engine/src/cuda_filter.cu#L92) · [Warp-per-track update](../../engine/src/cuda_filter.cu#L165)

### Matching · Sort and assign independent components

**Before.** Candidate search already used OpenMP. The global path then sorted and greedily assigned one list for the entire frame.

```cpp
std::sort(pairs_.begin(), pairs_.end(), precedes);
recovered_ = assign(pairs_.begin(), pairs_.end(), track_meas, meas_track);
```

**After.** Union-find groups candidate edges that share a track or detection. The normal pass runs first. The recovery pass then groups only edges whose endpoints are still free. Within each pass, the packed ranges have disjoint endpoints and keep the original comparator.

```cpp
#pragma omp parallel for schedule(dynamic, 16) num_threads(workers) if(parallel)
for (int64_t group = 0; group < groups; ++group)
    std::sort(grouped_.begin() + ends_[group], grouped_.begin() + ends_[group + 1], precedes);

size_t recovered = 0;
#pragma omp parallel for schedule(dynamic, 16) num_threads(workers) if(parallel) reduction(+:recovered)
for (int64_t group = 0; group < groups; ++group)
    recovered += assign(grouped_.begin() + ends_[group], grouped_.begin() + ends_[group + 1],
                        track_meas, meas_track);
recovered_ += recovered;
```

Each worker writes assignments only for its component. OpenMP combines the recovery counts at the end of the loop. On the 100,000-track, 64-thread warp hybrid, sorting fell from **17.08 to 0.50 ms/frame** and the full tracker improved **1.44×**. A small diagram of two groups with no shared endpoints can sit next to the loops to explain why they can run independently. [Global baseline](../../engine/include/enkf/engine/matcher.hpp#L90) · [Component construction](../../engine/include/enkf/engine/matcher.hpp#L158) · [Parallel sort and assignment](../../engine/include/enkf/engine/matcher.hpp#L214)

## Iteration 4 · Test the remaining matcher costs

The reference for these experiments is the `components` path from job 3617744. At 100,000 tracks and 64 host threads, the warp hybrid used **22.80 ms/frame**, including **13.21 ms** of matching. Graph partitioning accounted for **6.22 ms** and sorting for **0.50 ms**. The recorded partition time combines the normal and recovery passes. [Job 3617744 summary](../../../3617744/matcher/summary.csv)

| Opportunity | Current code and evidence | Experiment and deciding metric |
| --- | --- | --- |
| Cheaper recovery | After normal assignment, `components_pass(true, ...)` filters free endpoints, initializes graph arrays sized for all tracks and detections, and groups the surviving edges. In the 100,000-track hybrid case, only about **2,126 recovery pairs/frame** survived. | `--recovery-sort` filters eligible edges and applies the same comparator and greedy assignment directly. The normal pass stays on components. Compare recovery preparation and full-frame time. Include the sort time when judging whether the smaller recovery path pays off. [Both recovery paths](../../engine/include/enkf/engine/matcher.hpp) |
| Match with a separate thread count | `step_impl` used `nth_` for matcher work and other tracker stages. At 100,000 tracks, moving the hybrid from one to 64 threads cut candidate search **10.43 → 1.56 ms/frame**, while management rose **0.70 → 3.56 ms/frame** and forecast rose **2.64 → 4.36 ms/frame**. | `--match-threads N` overrides the CPU matcher only. Compare search, forecast, management, and total at fixed tracker threads. The earlier sweep changed all those worker counts together. [Tracker dispatch](../../engine/include/enkf/engine/tracker.hpp#L285) |
| Apply the radius check first | `collect_candidates` computed the Mahalanobis distance for every detection in the scanned cells before checking the applicable circle radii. Candidate search was **10.43 ms/frame** on the one-thread 100,000-track hybrid. | `--early-radius` skips the distance calculation when the detection falls outside both applicable radii. The original eligibility and strict distance thresholds still govern acceptance. The extra branch can cost time if few detections are rejected. Compare search and total time. [Candidate search](../../engine/include/enkf/engine/matcher.hpp) |

The combined case enables all three switches. Test it alongside each single change because the effects may interact. Use the same-job component baseline, check exact fixture assignments and track exports, then compare medians and repeat ranges across 1,000, 10,000 and 100,000 tracks. New timing rows record normal partitioning and recovery preparation separately. The recovery-sort row includes the recovery sort in `sort_ms`; its recovery component counts are blank because it performs no component construction. [Tuning job instructions](../../bench/README.md#matcher-tuning-experiment)

The reference code sends the same worker count to matching as to the tracker, then builds components for both passes.

```cpp
// TrackPipeline::step_impl
matcher_.run(pred_, meas.x.data(), meas.y.data(), n, cfg_.gate, nth_, track_meas_, meas_track_,
             cfg_.recover_gate, cfg_.matcher);

// GatedMatcher::run, components path
components_pass(false, threads, track_meas, meas_track);
if (recover_gate > gate) components_pass(true, threads, track_meas, meas_track);
```

The candidate search used this order. The early-radius variant adds a rejection between the two distance calculations.

```cpp
const float e2 = dx * dx + dy * dy;
const float d2 = dx * (tr.ia * dx + tr.ib * dy) + dy * (tr.ib * dx + tr.ic * dy);
```

### Experimental code paths

**Separate worker counts.** `--match-threads` supplies `cfg_.matcher_threads` at dispatch. The OpenMP loops for forecast preparation and track-view construction still use `nth_`. On the warp hybrid, the A100 still runs the EnKF kernels.

```cpp
else matcher_.run(pred_, meas.x.data(), meas.y.data(), n, cfg_.gate,
                  cfg_.matcher_threads > 0 ? cfg_.matcher_threads : nth_, track_meas_, meas_track_,
                  cfg_.recover_gate, cfg_.matcher, cfg_.matcher_tuning);
```

[Tracker dispatch](../../engine/include/enkf/engine/tracker.hpp#L317)

**Direct recovery sort.** The normal pass runs first. The experiment packs only recovery edges with two free endpoints, then uses the same comparator and greedy assignment.

```cpp
for (const Pair& p : pairs_) {
    if (p.recovery && track_meas[p.track] < 0 && meas_track[p.meas] < 0)
        grouped_.push_back(p);
}
// Timing and empty-list check omitted.
std::sort(grouped_.begin(), grouped_.end(), precedes);
recovered_ += assign(grouped_.begin(), grouped_.end(), track_meas, meas_track);
```

[Recovery implementation](../../engine/include/enkf/engine/matcher.hpp#L245)

**Early radius rejection.** The templated candidate loop inserts this check after computing Euclidean distance and before computing Mahalanobis distance. The later acceptance checks still apply the original thresholds.

```cpp
if constexpr (EarlyRadius) {
    if (!(e2 <= r2 || (recover && e2 <= rr2))) continue;
}
```

[Candidate search](../../engine/include/enkf/engine/matcher.hpp#L340)

### Local trial · November 27, 2026

Release CPU-native build, 100,000 synthetic tracks, 64 CT members, eight tracker threads with core binding and spread placement, four excluded frames and nine timed frames. The split case deliberately used four matcher threads to test independent control on the laptop. The TACC job defaults to up to 64 matcher threads for the split case. These are medians of three runs, with full-frame ranges in brackets. All recorded quality fields matched.

| Variant | Candidate search (ms/frame) | Recovery preparation (ms/frame) | Matching (ms/frame) | Complete tracker (ms/frame) |
| --- | ---: | ---: | ---: | ---: |
| Component baseline | 2.46 | 0.88 | 14.24 | 134.77 [134.60–215.23] |
| Direct recovery sort | 2.33 | 0.62 | 15.12 | 143.00 [141.68–173.91] |
| Early radius | 2.21 | 1.03 | 15.52 | 139.64 [130.61–194.33] |
| Split threads, eight tracker and four matcher | 4.03 | 0.87 | 17.22 | 138.76 [133.15–151.70] |
| All three | 4.02 | 0.55 | 17.04 | 141.03 [136.56–143.26] |

Direct recovery lowered recovery preparation by **0.26 ms/frame** while total sort time rose from **0.35 to 0.57 ms/frame**. Early radius lowered the candidate search median by **0.25 ms/frame**. The component baseline retained the fastest complete tracker median, with overlapping ranges across all variants. Use the full TACC sweep to determine whether either phase savings carries through to the hybrid tracker.

The local CPU batch smoke test ran 28 timings across 14 variant configurations with matching tracker exports. The A100 targets compiled and linked locally before the TACC sweep.

### Lonestar6 job 3618970

The November 27, 2026 job recorded **420 runs** across **84 variant configurations and 18 workload groups** on `c301-004`. It used an A100 PCIe GPU, GCC 11.2.0, CUDA 12.8, 64 CT ensemble members, 30 timed frames after six excluded frames, and five repeats with alternating run order. The CPU and warp-hybrid backends each ran 1,000, 10,000, and 100,000 tracks with 1, 8, and 64 tracker threads. The split used 64 matcher workers. The job skipped the standalone split when the tracker already used 64. OpenMP reported core places and spread binding.

All 25 CPU checks, the hybrid suite, and all 10 GPU verification cases passed. The 1,000-track exports matched byte-for-byte across variants within each backend, and all seven recorded quality fields agreed within every timed workload group. The summary reproduced byte-for-byte from the raw measurements.

#### Main result · Warp hybrid, 100,000 tracks, one tracker thread

Times are medians in ms/frame. Brackets show the min–max of five full-frame repeats. The speedups use the same-job component baseline.

| Variant | Matcher workers | Candidate search | Matching | Through update | Full tracker | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Components | 1 | 10.41 | 17.49 | 21.68 | 22.38 [22.32–22.45] | 1.00× |
| Direct recovery sort | 1 | 10.41 | 17.42 | 21.56 | 22.27 [22.16–22.28] | 1.005× |
| Early radius | 1 | 10.19 | 17.23 | 21.39 | 22.10 [21.99–22.14] | 1.013× |
| Split workers | 64 | 1.67 | 12.10 | 16.96 | 17.70 [17.65–17.79] | 1.26× |
| All three | 64 | 1.65 | 11.86 | 16.73 | 17.50 [17.45–17.60] | 1.28× |

- **Worker separation accounted for most of the gain.** The split cut candidate search by 8.74 ms/frame. Normal partitioning rose from **3.02 to 5.04 ms/frame**, and forecast plus update rose from **4.15 to 4.87 ms/frame**. The net full-frame savings was **4.68 ms/frame**. The combined variant saved another **0.20 ms/frame** and raised throughput from **44.68 to 57.15 frames/s** relative to the original component baseline.
- **Both code tweaks helped the targeted phase.** Early radius saved **0.22 ms/frame** in the one-worker candidate search. Direct recovery cut preparation from **0.54 to 0.37 ms/frame**, with total sort time rising from **0.81 to 0.94 ms/frame**. The gains from either switch alone were modest and specific to this configuration.
- **The split hurt small workloads.** At 1,000 tracks in the one-thread hybrid, the split took **0.371 ms/frame** versus **0.279** for the baseline. With eight tracker threads, it took **3.924 versus 0.440 ms/frame**. Candidate search itself rose from **0.062 to 3.463 ms/frame** in that eight-thread case. The experiment shows where the 64-worker configuration lost time. It did not isolate OpenMP scheduling, core placement, or memory effects.
- **The clear wins were concentrated in one configuration.** All four tuning variants beat the full-frame baseline range at 100,000 tracks with one tracker thread on the hybrid. Every other lower full-frame median overlapped its baseline repeat range. The split also cut matching on the one-thread CPU at 100,000 tracks (**17.74 → 13.10 ms/frame**), while full-frame time rose (**582.39 → 589.75 ms/frame**). Keep CPU and hybrid conclusions separate when explaining the phase results.

#### Presentation notes

Use the one-thread hybrid at 100,000 tracks to show the three full-frame medians **22.38 → 17.70 → 17.50 ms/frame**. Put the matcher-dispatch code beside the first step and show the five-repeat ranges. Put the 1,000-track result next to it to show why 64 matcher workers should depend on workload size. The recovery and radius code are good backup material because their isolated phase effects were much smaller.

Job 3617744 measured **33.29 → 22.36 ms/frame** for global → components at the same 100,000-track, one-thread hybrid setting. Job 3618970 reproduced the component baseline at **22.38 ms/frame** on a different node and measured **17.50 ms/frame** with all three changes. Label both job IDs on the slide and use each job's own baseline for its speedup. This sweep tested one split worker count, one synthetic seed, and one node. It establishes the benefit for the tested large hybrid scene.

[Raw timing runs](../../../3618970/tuning/measurements.csv) · [Paired summary](../../../3618970/tuning/summary.csv) · [Correctness log](../../../3618970/tuning/correctness.log) · [Environment](../../../3618970/setup/environment.txt)
