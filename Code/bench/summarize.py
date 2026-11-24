#!/usr/bin/env python3
"""Summarize one benchmark job's raw CSVs using the Python standard library."""

import argparse
import csv
from collections import defaultdict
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    directory = parser.parse_args().run_directory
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
    if not filter_sources and not tracker_sources:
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
