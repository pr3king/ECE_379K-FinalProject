# Cell Tracking Acceleration

**Team members:** Mircea Tatulescu (mnt884), Preston King (prk565), and Grant Reeder (ghr388).

**Team name:** Cell Tracking Acceleration  
**Course:** ECE 379K, Fall 2026  
**Repository:** [ECE_379K-FinalProject](https://github.com/pr3king/ECE_379K-FinalProject)  
**Submitted revision:** [final-submission](https://github.com/pr3king/ECE_379K-FinalProject/tree/final-submission), commit `a37f730dc1a514ac2188ddfc3464355eccbcf2b2`\
**Date:** December 7, 2026

## 1. Summary

We built a program that follows moving cells across microscope frames and measured how much faster it can track them when a GPU helps with prediction and correction.

The demo draws estimated cell paths over HeLa microscopy and lets users adjust detection noise. The headless version generates repeatable synthetic scenes for timing. The GPU handles the ensemble Kalman filter, which predicts each cell’s motion and corrects it after a detection is assigned. The CPU decides which detection belongs to which track.

Our proposal stated, “We will know the project worked if our graphics card implementation tracks over 100 simultaneous cells at least 5 times faster than our optimized multi-threaded processor baseline. We will also measure our accuracy, aiming to mathematically eliminate at least 70% of the artificial visual stutter we inject into the video.” **Not met.** On Lonestar6 A100 node `c301-004`, job **3618970** tracked 100,000 synthetic cells in **17.50 ms/frame** versus **28.79 ms/frame** for the fastest CPU configuration in that job, a **1.65×** speedup using five-repeat medians. Using matched position RMSE as a proxy for stutter, the same configuration reduced **2.826 px** of raw error to **1.884 px**, a **33.3%** reduction. Matching remained the dominant cost at **about 68%** of the fastest measured frame. [Job 3618970 summary](../../../3618970/tuning/summary.csv) · [Raw repeats](../../../3618970/tuning/measurements.csv)

## 2. What we built

~~~text
Prepared microscopy coordinates or synthetic trajectories
                             |
                   CPU detector workers
                   noisy x,y + separate truth ---> grader
                             |
                CPU host thread, one frame at a time
                             |
     +-----------------------+-------------------------------+
     | CPU filter path       | Hybrid path                   |
     | OpenMP per-track      | slot/UID buffers --H2D--> GPU |
     | forecast              | forecast; statistics <--D2H--|
     +-----------------------+-------------------------------+
                             |
      CPU matcher: spatial grid -> worker candidate buffers
                 -> disjoint groups -> assignment arrays
                             |
     +-----------------------+-------------------------------+
     | CPU filter path       | Hybrid path                   |
     | OpenMP per-track      | assignments/observations H2D |
     | update                | GPU update; means return D2H |
     +-----------------------+-------------------------------+
                             |
     CPU track lifecycle, GPU initialization of hybrid births
              Active state loops to the next frame
                 Tracker views also go to the GUI
~~~

**Division of work between CPU and GPU.** The calling host thread launches batches on CUDA’s default stream. OpenMP distributes CPU forecast/update work over track slots and candidate search over tracks. The hybrid keeps the ensemble in device allocations. The host packs slot/UID keys and observations into ordinary vectors and uses synchronous `cudaMemcpy`. It waits at `cudaStreamSynchronize` before reading forecast statistics or updated means. Those results feed the next stage, so there is no scheduled overlap between host association, transfers, and kernels. Each frame completes before the next one starts. The GUI calls the same tracker from its playback loop. [Tracker pipeline](../../engine/include/enkf/engine/tracker.hpp#L273) · [Hybrid policy](../../engine/src/hybrid_tracker.cpp#L23) · [CUDA copy and wait path](../../engine/src/cuda_filter.cu#L395)

**Shared data and what makes it safe**

| Shared data | Reached by | Protected by | Why that is correct |
|---|---|---|---|
| Measurements, predictions and spatial grid | Matcher workers | Immutable during search | The host finishes building the grid before search and reads results after the parallel region. |
| Candidate lists and filter noise scratch | OpenMP workers | Thread-private ownership | Workers append to private lists and use thread-local scratch. The host merges after they finish. |
| Track ensembles and output | CPU workers or CUDA threads | Disjoint slots, warp-local reductions | Each track owns its slot. Lanes working on one track write separate members and reduce with warp shuffles. |
| Match arrays | Component workers | Disjoint endpoints within a pass | Components share no track or detection entries. Normal assignment finishes before recovery starts. |
| Slot allocator, UID map and batch buffers | Calling host thread and GPU kernels | Host ownership, ordered copies and waits | Slot reuse happens outside parallel loops and the host waits before consuming a GPU result. |
| Detector scratch and sorted keys | Detector workers, then host | Disjoint indices and an OpenMP join | Workers fill distinct indices. Host sorting begins after the parallel loop. |

**Decisions that mattered**

| Decision | Alternative rejected | Reason |
|---|---|---|
| Keep a device-resident ensemble and CPU association. | Move all tracking state and matching to CUDA. | Both backends share a deterministic matcher. The final hybrid spends 0.56 ms/frame in copy calls versus 11.85 ms in matching (Figure 3). |
| Map one warp to a track. | Give one CUDA thread every member. | The sampled A100 update took 364.86 instead of 671.36 µs and moved 240.11 instead of 599.08 MB (job 3610233, §4.4). |
| Group candidates and tune matcher workers separately. | One global sort and a single worker count. | Same-job tests show gains at 100,000 tracks. The fixed 64-worker split slows the 1,000-track hybrid (§4.3–4.5). |

**Changes since the design document.** The proposal planned image thresholding and a GPU linear-algebra focus. The demo reads positions prepared from Cell Tracking Challenge annotations and displays the microscope frames. A Philox counter-based generator makes detector noise and dropout independent of thread scheduling [3]. Timing jobs generate inputs in memory. Profiling redirected effort to CPU association, which uses a spatial gate and a deterministic two-pass greedy matcher, with independent components as a selectable path. [September proposal](<../proposal/ECE 379K - Final Project Proposal.pdf>) · [Data preparation](../../README.md) · [Performance log](../planning/performance-log.md)

## 3. Correctness

**Reference and tolerance.** We check exact CPU assignments against brute-force enumeration with the same gates, priorities and greedy rule. The linear constant-velocity EnKF is compared with the exact Kalman filter using known identities. Hybrid fixtures compare CPU and CUDA with a **0.05 px** tolerance because warp reductions change the order of floating-point sums. The 10 GPU cases in job 3618970 show a largest rounded CPU difference of about **0.0001 px**. Each matcher job also checks byte-identical 1,000-track exports within each backend. [CPU tests](../../engine/tests/test_tracker.cpp) · [Hybrid tests](../../engine/tests/test_hybrid_tracker.cpp) · [GPU checks](../../../3618970/gpu/correctness.log) · [Export checks](../../../3618970/tuning/correctness.log)

**Tests and CI.** Automated cases cover convergence, recovery, dropout, track lifetime, thread-count determinism, ties and disjoint components. The headless GUI suite covers playback, settings and replay. Preston checked the CPU demo on his laptop (`fac8a57`). Lonestar6 batch jobs ran CPU and CUDA correctness fixtures. Section 7 gives the test commands. [Demo tests](../../gui/tests/test_demo.cpp) · [Lonestar6 CPU tests](../../../3618970/cpu-only/correctness.log) · [Lonestar6 CUDA tests](../../../3618970/hybrid/correctness.log)

**Concurrency checks**

| Tool | Machine | Input | Result |
|---|---|---|---|
| ThreadSanitizer | WSL2, Ryzen 7 6800H, Clang 21.1.8, LLVM libomp and Archer | `test_tracker` with four default OpenMP workers, plus safe and deliberately racy controls | The safe control passed, the deliberate race was detected, and the tracker exited cleanly without a TSan report. The earlier GCC/libgomp run warned on the safe control and was inconclusive. [Verification record](evidence/cpu-tsan-2026-11-30.txt) |
| Compute Sanitizer memcheck | Lonestar6 A100, job 3625525 | `test_hybrid_tracker` and six frames at 10,000 tracks with final tuning flags | Both passed with zero errors. [Fixtures](../../../3625525/report-evidence/sanitizers/memcheck-fixtures.log) · [Final workload](../../../3625525/report-evidence/sanitizers/memcheck-final.log) |
| Compute Sanitizer synccheck | Lonestar6 A100, job 3625525 | Same fixtures and 10,000-track workload | Both passed with zero errors. The kernels use warp shuffles and have no explicit shared-memory arrays for `racecheck`. [Fixtures](../../../3625525/report-evidence/sanitizers/synccheck-fixtures.log) · [Final workload](../../../3625525/report-evidence/sanitizers/synccheck-final.log) |

**Known defects and limitations.** Greedy association can swap identities when paths overlap or noise moves candidates close together. Exact export equality checks equivalence to the baseline. Ground-truth accuracy uses separate metrics. Warp kernels support 2–128 members. The large scaling results are from synthetic scenes with one principal seed and one GPU per run. The real-data demo does not measure image segmentation or microscope-video throughput.

## 4. Performance

### 4.1 Method

| Item | Value |
|---|---|
| Machine and node type | Lonestar6 `gpu-a100-dev`. Jobs 3610233 and 3617744 used `c301-001`. Jobs 3618970 and 3625525 used `c301-004`. |
| CPU and GPU | Dual AMD EPYC 7763, 64 cores per socket, one hardware thread per core visible. One NVIDIA A100 PCIe 40 GB per hybrid run. |
| Toolchain | GCC 11.2, CUDA 12.8, CMake 4.1.1. Release `-O3 -DNDEBUG`, host `-march=native -fopenmp`, CUDA target `sm_80` with `-lineinfo`. |
| Workload | Synthetic coordinated-turn motion, 64 ensemble members. Filter seed 0, tracker data seed 1, detector seed 0. Tracker uses 1,000/10,000/100,000 tracks, 2 px noise, zero dropout. Filter-only also uses 100 tracks and supplies known associations. |
| Repeat statistic | 30 timed frames after five filter-only or six tracker warmup frames. Each run reports a frame mean. Use the median run mean and min–max. Job 3610233 uses three runs, and 3617744/3618970 use five. Nsight Compute samples one warmed launch per kernel and mapping. |
| Timer scope | Tracker forecast, association, update and lifecycle, including recurring copies and waits. The timer excludes detector, grading, I/O, GUI and warmup. Resident filter timings exclude initial upload and final download. |
| Thread placement | `OMP_PLACES=cores`, `OMP_PROC_BIND=spread`, `OMP_DYNAMIC=FALSE`. CPUs 0–127 available. The split variants in job 3618970 use 64 matcher workers. |

All performance results in this section come from the archived Lonestar6 runs in Appendix A. We used preliminary laptop timings during development. Direct speedups use unprofiled runs from the same job. Job 3625525 uses Nsight Systems 2024.6.2 and one 30-frame trace after six warmup frames, with NVTX ranges around each tracker step. [Development timing notes](../planning/performance-log.md)

### 4.2 Baselines

| Job 3618970, 100,000 tracks | Workers | Median ms/frame | Five-repeat min–max |
|---|---|---:|---:|
| Optimized CPU, components | 1 | 582.39 | 582.00–586.94 |
| Fastest tested multicore CPU, direct recovery sort | 64 | 28.79 | 28.13–30.65 |
| Final warp hybrid, all three tuning flags | 1 outside matcher, 64 for matcher | 17.50 | 17.45–17.60 |

The final hybrid is **1.65×** faster than the best CPU configuration tested in this job. Job 3618970 did not repeat the 128-thread CPU case. Earlier job 3617744 reached **24.66 ms/frame** at 128 threads with components, so the same-job ratio applies to the recorded thread sweep. [3618970, rows 12, 27, 58](../../../3618970/tuning/summary.csv) · [3617744 matcher summary](../../../3617744/matcher/summary.csv)

### 4.3 Results

![CPU speedup against OpenMP thread count, including the ideal line.](figures/cpu-scaling.png){width=88%}

*Figure 1. Lonestar6, `c301-001`, job 3617744. CPU full tracker at 100,000 tracks, five runs per point. Both axes are logarithmic. Each version’s one-thread median is its baseline. Components reaches 23.68× at 128 threads versus 17.01× for global matching.*

![Median tracker runtime against input size for CPU and CUDA hybrid configurations.](figures/runtime-by-size.png){width=92%}

*Figure 2. Lonestar6 A100 PCIe. Job 3610233 (`c301-001`, three repeats) supplies the best CUDA-thread hybrid at each size. Job 3617744 (same node, five repeats) supplies warp/global and warp/components with one host worker. Job 3618970 (`c301-004`, five repeats) supplies the CPU and final fixed-split curves. Both axes are logarithmic. A 1/64 host/matcher split improves the 100,000-track case but takes 0.357 ms at 1,000 tracks, compared with 0.279 ms for the same-job, one-worker warp components run.* [Tuning summary](../../../3618970/tuning/summary.csv)

![Final hybrid application stages and an exclusive host and GPU timeline.](figures/final-frame-phases.png){width=90%}

*Figure 3. Lonestar6 A100, `c301-004`, 100,000 tracks, warp hybrid with 64 matcher workers. (A) Median-total repeat of five, with 0.56 ms of host copy-call time included in the stages. (B) Mean across 30 profiled frames. H2D and D2H denote host-to-device and device-to-host copies.* [Unprofiled row 366](../../../3618970/tuning/measurements.csv#L366) · [Trace mean](../../../3625525/report-evidence/trace/mean.csv)

Matching accounts for **68%** of the unprofiled frame. The trace measured **1.029 ms/frame** of GPU activity with zero copy–kernel overlap in all 30 frames. GPU activity outside recorded blocking CUDA calls averaged **0.017 ms/frame**, which can include host launch overhead. The host-wait category counts time in blocking CUDA calls outside GPU activity. Host remainder includes CPU work and any unclassified overhead or waits. [Per-frame trace](../../../3625525/report-evidence/trace/frames.csv)

### 4.4 Analysis

**CPU.** In job 3617744, the component matcher's speedup rose from **20.29× at 64 threads to 23.68× at 128**, a 17% gain from doubling the workers. At 128 threads, parallel efficiency was **13.3%** for global matching and **18.5%** for components. The effective Amdahl serial fraction from `(1/S − 1/p)/(1 − 1/p)` fell from **5.14%** to **3.47%**, with overhead and memory effects folded into the estimate [2]. The paired phase timings locate the largest change in sorting (§4.5). Job 3610233’s single filter-only `perf stat` captures show **14.76M → 17.72M** cache misses from one to 16 threads. The multiplexed counts include startup and offer no attribution by tracker phase, cache line or NUMA node. [CPU matcher summary](../../../3617744/matcher/summary.csv) · [Perf counters](../../../3610233/cpu-only/profiles/)

**GPU.** At 100,000 tracks in job 3610233, the sampled update fell **671.36 → 364.86 µs**. DRAM reads plus writes fell **599.08 → 240.11 MB**. Global-load requests fell **3.61M → 1.20M** and sectors per request fell **4.01 → 3.50**. Both measurements support less memory traffic per update. The warp kernel used **42.3%** of peak sustained DRAM throughput and **72.8%** of peak sustained SM throughput, versus **57.4%** and **24.7%** for the thread mapping. The original update showed more memory pressure and the warp update used the SMs more heavily. The counters leave open the exact limiting pipeline. Achieved occupancy rose **42.3% → 58.2%** despite a lower register-limited ceiling (**75.0% → 62.5%**). Predicated-on threads per warp instruction changed **31.12 → 30.84** of 32, an aggregate measure rather than evidence of a dominant divergent branch. Appendix A lists the profiler fields. [Thread update CSV](../../../3610233/gpu/profiles/ncu-cuda-observation.csv#L3) · [Warp update CSV](../../../3610233/gpu/profiles/ncu-cuda-warp-observation.csv#L3)

The forecast launch in the same job improved by **7.8% (344.13 → 317.41 µs)**. Load sectors stayed at **4.00 per request** while requests fell from **1.40M to 1.00M**. Achieved occupancy rose **35.3% → 71.0%** and predicated-on threads per warp instruction fell **30.57 → 29.44** of 32. The warp forecast reached **75.3%** of sustained peak SM throughput and **48.7%** of sustained peak DRAM throughput, suggesting that execution resources were under more pressure than DRAM bandwidth in this sample. [Thread forecast CSV](../../../3610233/gpu/profiles/ncu-cuda-forecast.csv#L3) · [Warp forecast CSV](../../../3610233/gpu/profiles/ncu-cuda-warp-forecast.csv#L3)

**End to end.** In job 3610233 at 100,000 tracks, the resident GPU filter was **10.09×** faster than the best CPU filter, while the fastest hybrid tracker was **1.07×** faster than that job’s best CPU tracker. On the final configuration, GPU kernels occupied **3.79%** of wall time on average across the profiled frames. Removing all kernel time would yield about **1.04×** (`18.439 / (18.439 − 0.691)`) if the rest of the profiled frame stayed fixed. Halving the unprofiled 17.50 ms through matching alone would require reducing matching from **11.85 ms** to about **3.10 ms**, a **3.8×** matcher speedup. [Original tracker summary](../../../3610233/comparison/tracker_summary.csv) · [Trace mean](../../../3625525/report-evidence/trace/mean.csv) · [Final phase row](../../../3618970/tuning/measurements.csv#L366)

### 4.5 One optimization, start to finish

**Symptom and diagnosis.** On job 3617744’s A100 node at 100,000 tracks with 64 host threads, global association took **23.14 ms** of the warp hybrid’s **32.89 ms/frame**. Sorting accounted for **17.08 ms**. We grouped candidate edges into connected components, then sorted and assigned each independently with the existing comparator and endpoint rules. [Component matcher](../../engine/include/enkf/engine/matcher.hpp#L164)

**Result and new bottleneck.** Full frame fell to **22.80 ms** and matching to **13.21 ms**. Sorting fell to **0.50 ms** with **6.22 ms** of new partition work. With a 70.4% baseline matching share and **1.75×** matcher speedup, Amdahl predicts **1.43×** full-frame speedup, close to **1.44×** measured. Partitioning became the larger matcher subphase. In job 3618970 at 100,000 tracks, using one host worker outside the matcher and 64 inside it cut candidate search from **10.41 to 1.67 ms/frame**. Normal partitioning grew from **3.02 to 5.04 ms/frame**. The net frame time fell from **22.38 to 17.70 ms**, and direct recovery sorting and early radius rejection together saved another **0.20 ms/frame**. Each comparison uses five-repeat medians within its job. [3617744, row 46](../../../3617744/matcher/summary.csv#L46) · [3618970, rows 54–58](../../../3618970/tuning/summary.csv#L54)

## 5. Against the proposal

**Success criterion.** “We will know the project worked if our graphics card implementation tracks over 100 simultaneous cells at least 5 times faster than our optimized multi-threaded processor baseline. We will also measure our accuracy, aiming to mathematically eliminate at least 70% of the artificial visual stutter we inject into the video.” **Not met.** In job 3618970 at 100,000 tracks, the same-job CPU median of 28.79 ms/frame would require a 5.76 ms hybrid frame for 5×. The final hybrid takes 17.50 ms, of which 11.85 ms is matching. Reaching the target would require removing nearly all of that matching time if all other stages held steady. The 33.3% reduction in matched-position RMSE is the available noise-reduction result. The proposal did not define a temporal stutter metric, so this proxy cannot directly validate that goal. [September proposal](<../proposal/ECE 379K - Final Project Proposal.pdf>) · [Final measured repeat](../../../3618970/tuning/measurements.csv#L366)

**Risks**

| Risk from proposal | Did it happen? | What we noticed and did |
|---|---|---|
| Processor-to-graphics-card data transfers introduce latency that eliminates our parallel speedup. | Partly | Nsight Systems showed 0.34 ms/frame of device copies in job 3625525. We kept the ensemble resident on the GPU and CPU matching remained the largest cost (§4.3). |
| Dense cell clusters cause the nearest-neighbor matching logic to swap cell identities. | Yes | The grader records identity switches even when the coordinate exports agree across matcher variants. We used labelled truth to score coverage and switches separately, and retained the recovery pass. |
| Race conditions and deadlocks stall our C++ thread pool, or undetected memory leaks and out-of-bounds array accesses corrupt the video ingestion buffers. | No errors in the checked workloads | CPU fixtures passed OpenMP-aware TSan. CUDA fixtures and the six-frame 10,000-track workload passed memcheck and synccheck (§3). |
| Transferring massive TIFF video datasets to and from TACC for processing introduces severe I/O bottlenecks and file transfer delays. | No | The demo loads prepared coordinates locally. TACC jobs create coordinates in memory, so the timing jobs require no image transfers. |
| A team member falls ill or experiences severe course scheduling conflicts near milestones. | Partly | Scheduling conflicts made it harder to find shared work sessions. We used Thanksgiving break to finish the implementation and had limited time for further tuning. |
| *(Unanticipated)* CPU association dominates after GPU acceleration. | Yes | The 10.09× filter-only and 1.07× full-tracker results in job 3610233 prompted the component matcher and worker-count experiments. |

**Scope.** During design, we made the EnKF, parallel CPU and CUDA implementations, and tracker integration shared learning goals. We used Codex to build the GUI for the demo and focused our development time on those goals. We used prepared microscopy detections for the demo and generated synthetic trajectories for the benchmarks. After the first TACC profiles, we added component matching and separate matcher-worker sweeps. [Demo source](../../gui/src/main.cpp) · [Performance log](../planning/performance-log.md)

## 6. Team and process

### 6.1 Who owned what

Our proposal assigned separate leads for the filter, data and association, and GUI and benchmarking. During design, we shifted to shared ownership of the tracking pipeline so each teammate could work on the EnKF, the CPU baseline, the CUDA kernels, and their integration. [Proposal roles](<../proposal/ECE 379K - Final Project Proposal.pdf>)

| Team member | Contribution | Evidence |
|---|---|---|
| Mircea | Independently researched the EnKF, reviewed the pipeline design, and worked with the team on the CPU and CUDA implementations, verification, and tuning. | Shared [filter source](../../engine/include/enkf/engine/filters.hpp), [CUDA kernels](../../engine/src/cuda_filter.cu), and [correctness fixtures](../../engine/tests/test_hybrid_tracker.cpp). |
| Preston | Proposed comparing CPU and GPU filter backends, took part in the shared research, implementation, verification, and tuning, and committed the team's changes. | [Backend integration](../../engine/src/hybrid_tracker.cpp), CUDA integration `b4ebb9a`, matcher changes `8504895` and `0b1fd39`. |
| Grant | Independently researched the EnKF, reviewed the pipeline design, and worked with the team on implementation, verification, and performance experiments. | Shared [tracker pipeline](../../engine/include/enkf/engine/tracker.hpp), [CPU tests](../../engine/tests/test_tracker.cpp), and [matcher measurements](../../../3618970/tuning/summary.csv). |

### 6.2 How we worked

We used ChatGPT to sketch how detections, filter state, and matches would flow through the pipeline. Mircea, Preston, and Grant reviewed the proposed design and agreed on the CPU and CUDA filter backends. Each of us researched the EnKF independently. We then used VS Code Live Share to work through the implementation together, using AI coding tools to draft code that we reviewed, revised, and tested as a team.

We verified the CPU baseline first, then implemented and tested the CUDA kernels. We applied what we learned in Lab 2/3 to profile the kernels and iterate on the mapping of CUDA threads to tracks. The Lonestar6 runs showed how much of the filter speedup carried through to the full tracker. Once CPU matching emerged as the bottleneck, we tested component grouping and separate matcher worker counts. [CPU fixtures](../../engine/tests/test_tracker.cpp) · [CUDA fixtures](../../engine/tests/test_hybrid_tracker.cpp) · [Design and performance log](../planning/performance-log.md)

We used CPU validation, CUDA integration, and profiling as successive checkpoints. We reviewed revisions and Lonestar6 results together in VS Code Live Share, then Preston committed the team's changes directly to `main`. The history through `72c898d` contains 12 commits under his account and zero merge commits. The repository has no tracked GitHub Actions workflow. We ran correctness checks locally and in Lonestar6 batch jobs (§3).

The first report-evidence job put `--synthetic` after the options, so the tracker rejected the input before profiling or final-workload sanitization began. We corrected the launch, verified argument parsing locally and collected the missing evidence in job 3625525. A small command-line smoke test before submission would have caught the error. [First job status](../../../3625476/report-evidence/status.tsv) · [Rerun status](../../../3625525/report-evidence/status.tsv)

### 6.3 Retrospective

On Lonestar6 job 3610233 at 100,000 tracks, the three-repeat medians showed a 10.09× speedup for the resident GPU filter and a 1.07× speedup for the complete tracker. This illustrates Amdahl's law. Accelerating the filter can save only the time the tracker spends on filtering. We used the remaining time to tune CPU matching. Component grouping and separate worker counts improved full-tracker time, and the follow-up tuning produced smaller gains (§4.5). Next time, we would profile the full CPU pipeline earlier and budget time for the bottlenecks that emerge after GPU integration. [Benchmark summary](../../../3610233/comparison/tracker_summary.csv) · [Filter summary](../../../3610233/comparison/filter_summary.csv)

We would also define a temporal accuracy metric and dataset at proposal time, record an exact commit for each batch job, and schedule the final Nsight Systems trace and sanitizer checks before report preparation.

## 7. Reproducing our results

- **Fresh-clone verification.** Preston cloned `final-submission` on Lonestar6 and submitted `matcher_tuning.slurm`. Job 3650711 on `c301-004` recorded commit `a37f730`, completed with exit code `0:0`, and passed the CPU and CUDA hybrid tracker checks. A separate fresh local checkout of the same tag reproduced Figures 1–3, the §4.2 baselines, and the trace CSVs from the archived data. The original measurement jobs used source archives and record `commit: unknown`. Section 4 and Appendix A identify those jobs.
- **Build.** On Lonestar6 the jobs load `gcc/11.2.0`, `cuda/12.8`, CMake and Python, then build the `tacc-a100` preset. On a CPU machine, use `cd Code && cmake --preset cpu-native && cmake --build --preset cpu-native`. Run `OMP_NUM_THREADS=4 ./build-cpu/bin/test_tracker` and `OMP_NUM_THREADS=4 ./build-cpu/bin/test_demo`.
- **Jobs.** Submit from `Code/`. Each uses allocation `TRA25006` and queue `gpu-a100-dev`. Results go in `$SCRATCH/enkf/results/<jobid>/`.
- **Synthetic inputs.** The Lonestar6 jobs generate their benchmark inputs in memory using the seeds in §4.1. For a synthetic GUI demo, install the Python dependencies and run `python scripts/make_datasets.py --only syn_small` from `Code/`. [Benchmark instructions](../../bench/README.md) · [Demo setup](../../README.md#prepare-a-demo-sequence)
- **Microscopy inputs.** We excluded the official Fluo-N2DL-HeLa microscopy frames and annotations from the repository to comply with the Cell Tracking Challenge's redistribution restrictions [4]. Download the training archive from the Challenge and extract it under `Code/data/raw/`. From `Code/`, run `python scripts/make_datasets.py --only hela01` to prepare sequence 01 for the GUI. [HeLa demo setup](../../README.md#hela-video-demo)

~~~bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch final-submission \
    https://github.com/pr3king/ECE_379K-FinalProject.git
cd ECE_379K-FinalProject/Code
sbatch bench/lonestar6/benchmark.slurm       # 3610233 workloads and profiles
sbatch bench/lonestar6/matcher.slurm         # 3617744 global/components sweep
sbatch bench/lonestar6/matcher_tuning.slurm  # 3618970 matcher tuning sweep
sbatch bench/lonestar6/report_evidence.slurm # 3625525 trace and sanitizer checks
~~~

Run the following locally from the repository root with Python 3 and Ghostscript. The tagged checkout includes the archived jobs alongside `Code/`. Figure 3B reads `3625525/report-evidence/trace/mean.csv`. Appendix A shows how to regenerate that file from the archived SQLite trace. The figure script builds Figures 1–3. Section 4.1 uses the archived environments and compile commands. The `awk` command extracts the backend, variant, worker counts and timing fields for the Section 4.2 table.

~~~bash
python3 Code/bench/summarize.py 3618970
awk -F, 'NR == 1 || NR == 12 || NR == 27 || NR == 58 {
    print $3, $20, $4, $21, $32, $29, $30
}' 3618970/tuning/summary.csv
python3 Code/docs/report/build_final_report_figures.py
~~~

## References

1. Geir Evensen (2003). *The Ensemble Kalman Filter: Theoretical Formulation and Practical Implementation*. Ocean Dynamics 53, 343–367. [Paper](https://doi.org/10.1007/s10236-003-0036-9)
2. Gene M. Amdahl (1967). *Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities*. AFIPS Spring Joint Computer Conference. [Paper](https://doi.org/10.1145/1465482.1465560)
3. John K. Salmon et al. (2011). *Parallel Random Numbers: As Easy as 1, 2, 3*. SC11. Algorithm source for Philox. [Paper](https://doi.org/10.1145/2063384.2063405) · [Implementation in this project](../../enkf_data/cpp/include/enkf/detector.hpp#L106)
4. Cell Tracking Challenge. *2D+Time Datasets*, Fluo-N2DL-HeLa training data. [Dataset](https://celltrackingchallenge.net/2d-datasets/) · [Conditions of use](https://celltrackingchallenge.net/datasets/) · [Challenge paper](https://doi.org/10.1038/s41592-023-01879-y)
5. OpenMP Architecture Review Board (2021). *OpenMP API Specification 5.2*. [Specification](https://www.openmp.org/spec-html/5.2/openmp.html)
6. NVIDIA. *Nsight Compute Profiling Guide*, *Nsight Systems User Guide*, and *Compute Sanitizer*. [Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
7. Texas Advanced Computing Center. *Lonestar6 User Guide*. [Guide](https://docs.tacc.utexas.edu/hpc/lonestar6/)
8. GUI libraries. Dear ImGui 1.91.9 (MIT) and GLFW 3.4 (zlib/libpng). [Dear ImGui license](https://github.com/ocornut/imgui/blob/v1.91.9/LICENSE.txt) · [GLFW license](https://www.glfw.org/license)

## Appendices

### A. Evidence locations

- **3610233:** [Environment](../../../3610233/setup/environment.txt), [filter summary](../../../3610233/comparison/filter_summary.csv), [tracker summary](../../../3610233/comparison/tracker_summary.csv), and [global-matcher Nsight Systems summary](../../../3610233/hybrid/profiles/nsys-hybrid-warp-stats.log). The older trace covers startup and warmup as well as tracking.
- **3617744:** [Environment](../../../3617744/setup/environment.txt), [summary](../../../3617744/matcher/summary.csv) and [480 timing repeats](../../../3617744/matcher/measurements.csv). Figure 1 uses `global_total_ms` and `components_total_ms` from the CPU rows at 100,000 tracks. The paired warp-hybrid result is summary line 46.
- **3618970:** [Environment](../../../3618970/setup/environment.txt), [summary](../../../3618970/tuning/summary.csv) and [420 timing repeats](../../../3618970/tuning/measurements.csv). Figure 3A uses raw line 366, the median-total repeat among five for the combined 100,000-track configuration. The raw CSV also carries the RMSE fields used in §1.
- **3625525:** [Environment](../../../3625525/setup/environment.txt), [configuration](../../../3625525/report-evidence/configuration.txt), [SQLite trace](../../../3625525/report-evidence/trace/final-warp.sqlite), [per-frame data](../../../3625525/report-evidence/trace/frames.csv), [trace mean](../../../3625525/report-evidence/trace/mean.csv) and [check status](../../../3625525/report-evidence/status.tsv). Figure 3B uses the exclusive phase columns. The SQLite ranges omit detector, grading and warmup. The optional TACC TSan attempt lacked Clang. Section 3 gives the local CPU check.
- **Nsight Compute fields (each observation CSV, line 3):** `gpu__time_duration.sum`, `dram__bytes_read.sum` plus `dram__bytes_write.sum`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` divided by `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`, `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__warps_active.avg.pct_of_peak_sustained_active`, `sm__maximum_warps_per_active_cycle_pct`, and `smsp__thread_inst_executed_pred_on_per_inst_executed.ratio`. [Thread mapping raw export](../../../3610233/gpu/profiles/ncu-cuda-observation.csv#L3) · [Warp mapping raw export](../../../3610233/gpu/profiles/ncu-cuda-warp-observation.csv#L3)

To regenerate the trace CSVs into a temporary directory from the repository root, run the trace summarizer on the archived SQLite file.

~~~bash
trace_check=$(mktemp -d)
python3 Code/bench/summarize_tracker_trace.py \
    3625525/report-evidence/trace/final-warp.sqlite "$trace_check" --frames 30
~~~

The CPU sanitizer check can also be repeated with `bash bench/check_openmp_tsan.sh <output-directory>` from `Code/` using Clang, LLVM libomp and Archer. That script first validates the race detector using both controls. [Local verification record](evidence/cpu-tsan-2026-11-30.txt)
