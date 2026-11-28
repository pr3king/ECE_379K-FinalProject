#!/usr/bin/env python3
"""Summarize one benchmark job's raw CSVs using the Python standard library."""

import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median


def summarize(sources, destination, workload_fields, backend_field, time_field, metric_fields,
              throughput_field, stage_fields):
    groups = defaultdict(lambda: defaultdict(list))
    for source in sources:
        with source.open(newline="") as stream:
            reader = csv.DictReader(stream)
            required = {backend_field, time_field, "threads", *workload_fields}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("missing columns in {}".format(source))
            for row in reader:
                if not row[time_field] or float(row[time_field]) <= 0:
                    raise ValueError("nonpositive timing in {}".format(source))
                workload = tuple(row[field] for field in workload_fields)
                variant = (row[backend_field], int(row["threads"]))
                groups[workload][variant].append(row)

    perf_fields = [
        "samples", "median_ms_per_frame", "min_ms_per_frame", "max_ms_per_frame",
        "median_{}".format(throughput_field), "speedup_vs_1_cpu_thread",
        "cpu_parallel_efficiency_pct", "speedup_vs_same_thread_cpu",
        "best_cpu_threads", "speedup_vs_best_cpu",
    ]
    derived_fields = []
    if stage_fields:
        derived_fields = [field[:-3] + "_pct" for field in stage_fields]
        derived_fields += ["best_cpu_forecast_update_pct", "best_cpu_forecast_update_only_limit"]
    columns = [
        *workload_fields, "backend", "threads", *perf_fields,
        *("median_" + field for field in metric_fields), *derived_fields,
    ]

    def factor(base, value):
        return base / value if base is not None and value > 0 else None

    def values(rows, field):
        return [float(row[field]) for row in rows if row.get(field)]

    def midpoint(rows, field):
        samples = values(rows, field)
        return median(samples) if samples else None

    def share(rows, fields):
        return median(sum(float(row[field]) for field in fields) / float(row[time_field])
                      for row in rows)

    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for workload, variants in sorted(groups.items()):
            times = {
                variant: values(rows, time_field) for variant, rows in variants.items()
            }
            medians = {variant: median(samples) for variant, samples in times.items()}
            cpu = {threads: value for (backend, threads), value in medians.items() if backend == "cpu"}
            best_threads = min(cpu, key=cpu.get) if cpu else None
            fraction = None
            if stage_fields and best_threads is not None:
                fraction = share(variants["cpu", best_threads], ("predict_ms", "update_ms"))
            for variant, rows in sorted(variants.items()):
                backend, threads = variant
                elapsed = medians[variant]
                speedup = factor(cpu.get(1), elapsed)
                out = dict(zip(workload_fields, workload))
                out.update(
                    backend=backend, threads=threads, samples=len(rows), median_ms_per_frame=elapsed,
                    min_ms_per_frame=min(times[variant]), max_ms_per_frame=max(times[variant]),
                    speedup_vs_1_cpu_thread=speedup, best_cpu_threads=best_threads,
                    speedup_vs_same_thread_cpu=factor(cpu.get(threads), elapsed),
                    speedup_vs_best_cpu=factor(cpu.get(best_threads), elapsed),
                )
                if backend == "cpu" and threads > 0 and speedup is not None:
                    out["cpu_parallel_efficiency_pct"] = speedup / threads * 100
                out["median_" + throughput_field] = midpoint(rows, throughput_field)
                for field in metric_fields:
                    out["median_" + field] = midpoint(rows, field)
                for field in stage_fields:
                    out[field[:-3] + "_pct"] = 100 * share(rows, (field,))
                if fraction is not None:
                    out["best_cpu_forecast_update_pct"] = 100 * fraction
                    if fraction < 1:
                        out["best_cpu_forecast_update_only_limit"] = 1 / (1 - fraction)
                writer.writerow(out)


TRACKER_METRICS = ("total_ms", "forecast_ms", "match_ms", "update_ms", "manage_ms", "transfer_ms",
                   "filter_ms", "filter_finish_ms", "first_frame_ms", "detector_ms_per_frame",
                   "frames_per_sec", "active_tracks_per_frame", "active_track_frames_per_sec")
MATCHER_WORKLOAD = ("host", "git_commit", "backend", "threads", "filter", "model", "dataset", "tracks",
                    "ensemble", "timed_frames", "warmup_frames", "filter_seed", "detector_seed", "sigma",
                    "filter_sigma", "dropout", "gate", "recover_gate", "tile")
TRACKER_QUALITY = ("rmse_px", "matched_rmse_px", "raw_rmse_px", "coverage", "id_switches", "new_tracks", "new_cells")


def summarize_matcher(source, destination, reference):
    workload = MATCHER_WORKLOAD
    metrics = (*TRACKER_METRICS, "grid_ms", "search_ms", "merge_ms", "partition_ms", "sort_ms", "assign_ms")
    ranges = ("total_ms", "match_ms", "filter_ms", "filter_finish_ms")
    speedups = {"tracker_speedup": "total_ms", "match_speedup": "match_ms",
                "filter_stage_speedup": "filter_ms", "filter_finish_speedup": "filter_finish_ms"}
    counts = ("candidates_per_frame", "normal_components_per_frame", "recovery_components_per_frame",
              "eligible_recovery_pairs_per_frame")
    maxima = ("largest_normal_pairs", "largest_recovery_pairs")
    groups = defaultdict(lambda: defaultdict(list))
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[tuple(row[field] for field in workload)][row["matcher"]].append(row)

    columns = [*workload, "repeats_per_matcher", *speedups, "quality_equal",
               *(f"{mode}_{field}" for mode in ("global", "components") for field in metrics),
               *(f"{mode}_{field}_{bound}" for mode in ("global", "components")
                 for field in ranges for bound in ("min", "max")),
               *counts, *maxima]
    results = []
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key, matched in sorted(groups.items()):
            baseline, experiment = matched["global"], matched["components"]
            if not baseline or len(baseline) != len(experiment):
                raise ValueError(f"incomplete matcher comparison for {key}")
            result = dict(zip(workload, key), repeats_per_matcher=len(baseline))
            for mode, rows in matched.items():
                for field in metrics:
                    samples = [float(row[field]) for row in rows]
                    result[f"{mode}_{field}"] = median(samples)
                    if field in ranges:
                        result[f"{mode}_{field}_min"] = min(samples)
                        result[f"{mode}_{field}_max"] = max(samples)
            for name, field in speedups.items():
                elapsed = result[f"components_{field}"]
                result[name] = result[f"global_{field}"] / elapsed if elapsed > 0 else None
            result["quality_equal"] = len({tuple(row[field] for field in TRACKER_QUALITY)
                                           for row in baseline + experiment}) == 1
            for field in counts:
                result[field] = median(float(row[field]) for row in experiment)
            for field in maxima:
                result[field] = max(int(row[field]) for row in experiment)
            writer.writerow(result)
            results.append(result)

    if reference is not None:
        compare_with_3610233(results, reference, destination.with_name("historical_comparison.csv"))


def summarize_tuning(source, destination):
    metrics = (*TRACKER_METRICS, "grid_ms", "search_ms", "merge_ms", "partition_ms",
               "normal_partition_ms", "recovery_partition_ms", "sort_ms", "assign_ms",
               "eligible_recovery_pairs_per_frame")
    groups = defaultdict(lambda: defaultdict(list))
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["matcher"] != "components":
                raise ValueError("tuning comparisons require the components matcher")
            workload = tuple(row[field] for field in MATCHER_WORKLOAD)
            variant = (row["recovery_sort"], row["early_radius"], row["matcher_threads"])
            groups[workload][variant].append(row)

    columns = [*MATCHER_WORKLOAD, "variant", "matcher_threads", "recovery_sort", "early_radius",
               "repeats", "quality_equal", "tracker_speedup", "match_speedup", "filter_finish_speedup",
               "total_ms_min", "total_ms_max", "baseline_total_ms", *metrics]
    quality_mismatch = False
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key, variants in sorted(groups.items()):
            workload = dict(zip(MATCHER_WORKLOAD, key))
            baseline = variants.get(("0", "0", workload["threads"]))
            if not baseline:
                raise ValueError(f"missing tuning baseline for {key}")
            baseline_quality = {tuple(row[field] for field in TRACKER_QUALITY) for row in baseline}
            times = {field: median(float(row[field]) for row in baseline)
                     for field in ("total_ms", "match_ms", "filter_finish_ms")}
            for (recovery, radius, threads), rows in sorted(variants.items()):
                if len(rows) != len(baseline):
                    raise ValueError(f"incomplete tuning comparison for {key}")
                if recovery == radius == "1":
                    name = "combined"
                elif recovery == "1":
                    name = "recovery"
                elif radius == "1":
                    name = "radius"
                else:
                    name = "components" if threads == workload["threads"] else "split"
                values = {field: median(float(row[field]) for row in rows) for field in metrics}
                quality = {tuple(row[field] for field in TRACKER_QUALITY) for row in rows}
                quality_equal = len(baseline_quality) == 1 and quality == baseline_quality
                quality_mismatch |= not quality_equal
                totals = [float(row["total_ms"]) for row in rows]
                writer.writerow(dict(workload, **values, variant=name, matcher_threads=threads,
                                     recovery_sort=recovery, early_radius=radius, repeats=len(rows),
                                     quality_equal=quality_equal, baseline_total_ms=times["total_ms"],
                                     total_ms_min=min(totals), total_ms_max=max(totals),
                                     tracker_speedup=times["total_ms"] / values["total_ms"],
                                     match_speedup=times["match_ms"] / values["match_ms"] if values["match_ms"] else None,
                                     filter_finish_speedup=times["filter_finish_ms"] / values["filter_finish_ms"]))
    if quality_mismatch:
        raise ValueError(f"tuning changed tracker quality metrics; see {destination}")


def compare_with_3610233(results, reference, destination):
    workload = ("backend", "threads", "filter", "model", "dataset", "tracks", "ensemble",
                "timed_frames", "warmup_frames", "filter_seed", "detector_seed", "sigma",
                "filter_sigma", "dropout", "tile")
    original_names = {"backend": "engine", "ensemble": "ensemble_size",
                      "total_ms": "total_ms_per_frame", "forecast_ms": "predict_ms"}
    historical = defaultdict(list)
    for subdir in ("cpu-only", "hybrid"):
        with (reference / subdir / "tracker.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["engine"] not in ("cpu", "hybrid-warp") or row["oracle"] != "0":
                    continue
                key = tuple(row[original_names.get(field, field)] for field in workload)
                baseline = {field: float(row[original_names.get(field, field)]) for field in TRACKER_METRICS
                            if field not in ("filter_ms", "filter_finish_ms", "active_track_frames_per_sec")}
                baseline["filter_ms"] = baseline["forecast_ms"] + baseline["update_ms"]
                baseline["filter_finish_ms"] = baseline["filter_ms"] + baseline["match_ms"]
                baseline["active_track_frames_per_sec"] = baseline["active_tracks_per_frame"] * baseline["frames_per_sec"]
                historical[key].append(baseline)

    prefixes = ("job_3610233_global", "current_global", "current_components")
    columns = ["historical_job", "current_host", *workload, "historical_repeats", "current_repeats",
               *(f"{prefix}_{field}" for prefix in prefixes for field in TRACKER_METRICS)]
    matched_count = 0
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for result in results:
            key = tuple(result[field] for field in workload)
            previous = historical.get(key)
            # Job 3610233 used the default gates, which its CSV did not record.
            same_gates = isclose(float(result["gate"]), 9.21, abs_tol=1e-6) and float(result["recover_gate"]) == 30
            if not previous or not same_gates:
                continue
            row = dict(zip(workload, key), historical_job=3610233, current_host=result["host"],
                       historical_repeats=len(previous), current_repeats=result["repeats_per_matcher"])
            for field in TRACKER_METRICS:
                row[f"job_3610233_global_{field}"] = median(sample[field] for sample in previous)
                row[f"current_global_{field}"] = result[f"global_{field}"]
                row[f"current_components_{field}"] = result[f"components_{field}"]
            writer.writerow(row)
            matched_count += 1
    print(f"Wrote {matched_count} workloads comparable to job 3610233 to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--reference-3610233", type=Path, help="directory holding the archived job's raw tracker CSVs")
    args = parser.parse_args()
    directory = args.run_directory
    matcher = directory / "matcher" / "measurements.csv"
    if matcher.is_file():
        summarize_matcher(matcher, matcher.with_name("summary.csv"), args.reference_3610233)
    tuning = directory / "tuning" / "measurements.csv"
    if tuning.is_file():
        summarize_tuning(tuning, tuning.with_name("summary.csv"))
    if (directory / "cpu-only").is_dir():
        filter_sources = [directory / "cpu-only" / "filter.csv", directory / "gpu" / "filter.csv"]
        tracker_sources = [directory / "cpu-only" / "tracker.csv", directory / "hybrid" / "tracker.csv"]
        comparison = directory / "comparison"
        comparison.mkdir(exist_ok=True)
    else:
        filter_sources = [directory / "filter.csv"]
        tracker_sources = [directory / "tracker.csv"]
        comparison = directory
    filter_sources = [source for source in filter_sources if source.is_file()]
    tracker_sources = [source for source in tracker_sources if source.is_file()]
    if not filter_sources and not tracker_sources and not matcher.is_file() and not tuning.is_file():
        parser.error("no timing CSVs found in {}".format(directory))

    if filter_sources:
        summarize(
            filter_sources, comparison / "filter_summary.csv",
            ("host", "git_commit", "model", "tracks", "ensemble", "frames", "warmup", "seed"),
            "backend", "wall_ms_per_frame",
            ("predict_ms", "update_ms", "raw_rmse_px", "filtered_rmse_px", "forecast_rmse_px"),
            "track_updates_per_sec", (),
        )
    if tracker_sources:
        summarize(
            tracker_sources, comparison / "tracker_summary.csv",
            ("host", "git_commit", "filter", "model", "dataset", "tracks", "ensemble_size",
             "frames", "timed_frames", "warmup_frames", "sigma", "filter_sigma", "dropout",
             "oracle", "tile", "filter_seed", "detector_seed"),
            "engine", "total_ms_per_frame",
            ("predict_ms", "match_ms", "update_ms", "manage_ms", "transfer_ms", "first_frame_ms",
             "detector_ms_per_frame", "measurements_per_sec", "active_tracks_per_frame",
             "rmse_px", "matched_rmse_px", "raw_rmse_px", "coverage", "id_switches"),
            "frames_per_sec", ("predict_ms", "match_ms", "update_ms", "manage_ms", "transfer_ms"),
        )


if __name__ == "__main__":
    main()
