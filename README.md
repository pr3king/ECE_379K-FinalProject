# Cell Tracking Acceleration

ECE 379K final project comparing a multithreaded CPU cell tracker with a hybrid tracker that runs its ensemble Kalman filter on CUDA. We benchmarked both on TACC Lonestar6.

## Start here

- [Final report (PDF)](Code/docs/report/final-project-report.pdf) and [report source with reproduction instructions](Code/docs/report/final-project-report.md).
- [Build and run the project](Code/README.md). The source, CMake presets, and demo are under `Code/`.
- [Run the benchmarks on Lonestar6](Code/bench/README.md). The submitted code is tagged [`final-submission`](https://github.com/pr3king/ECE_379K-FinalProject/tree/final-submission) at commit `a37f730`, verified by job `3650711`.

## Archived benchmark results

The numbered folders are Lonestar6 job outputs. They contain the timings, logs, and profiling data cited in the report.

| Job | Contents |
| --- | --- |
| [3610233](3610233/) | Initial CPU and CUDA comparisons, filter-only and full-tracker timings, and profiler captures |
| [3617744](3617744/matcher/) | Global versus component-based matching and the CPU thread-scaling sweep |
| [3618970](3618970/tuning/) | Final matcher tuning and the main CPU versus hybrid comparison |
| [3625476](3625476/report-evidence/) | Initial trace and sanitizer attempt |
| [3625525](3625525/report-evidence/) | Successful rerun with the final Nsight Systems trace and CUDA sanitizer results |

The `enkf-*.tar.gz` files are source bundles from earlier Lonestar6 runs. `files.zip` is an earlier source snapshot. Use the tagged checkout for the build and reproduction steps above.

The benchmark jobs generate synthetic inputs in memory. For the GUI, follow the instructions to [generate a synthetic sequence](Code/README.md#prepare-a-demo-sequence) or [download and prepare the official HeLa dataset](Code/README.md#hela-video-demo).
