#!/usr/bin/env python3
"""Partition warm tracker wall time from an Nsight Systems SQLite export."""

import argparse
from collections import Counter
import csv
from itertools import groupby
from pathlib import Path
import sqlite3
from statistics import mean


FRAME_LABEL = "ENKF timed tracker frame"
COPY_KINDS = {
    1: "gpu_h2d",
    2: "gpu_d2h",
    8: "gpu_d2d",
}
WAIT_APIS = {"cudaMemcpy", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"}
STACK = ("host_other", "host_wait_only", "gpu_h2d", "gpu_d2h", "gpu_d2d", "gpu_other_copy",
         "gpu_kernel", "gpu_overlap")
MEASUREMENTS = ("frame", "wall_ms", *(f"{key}_ms" for key in STACK), "gpu_active_ms",
                "gpu_kernel_active_ms", "gpu_active_with_blocking_api_ms",
                "gpu_active_without_blocking_api_ms", "gpu_copy_kernel_overlap_ms", "gpu_kernel_pct")


def read_frames(connection):
    connection.row_factory = sqlite3.Row
    frames = connection.execute("""
        SELECT nv.start, nv.end, nv.globalTid
        FROM NVTX_EVENTS AS nv LEFT JOIN StringIds AS strings ON strings.id = nv.textId
        WHERE COALESCE(NULLIF(nv.text, ''), strings.value) = ? AND nv.end > nv.start
        ORDER BY nv.start
    """, (FRAME_LABEL,)).fetchall()
    if not frames:
        raise ValueError("no timed tracker frame ranges found; build with ENKF_REPORT_TRACE and trace NVTX")
    if len({frame["globalTid"] for frame in frames}) != 1:
        raise ValueError("expected one tracker host thread")
    if any(a["end"] > b["start"] for a, b in zip(frames, frames[1:])):
        raise ValueError("timed tracker frame ranges overlap")
    return frames


def timeline(connection, frames):
    tid = frames[0]["globalTid"]
    bound_start, bound_end = frames[0]["start"], frames[-1]["end"]
    args = (tid, bound_start, bound_end)
    gpu_intervals = []
    for table, extra in (("CUPTI_ACTIVITY_KIND_KERNEL", ""), ("CUPTI_ACTIVITY_KIND_MEMCPY", ", a.copyKind")):
        sql = f"""
            SELECT DISTINCT a.start, a.end, a.correlationId {extra}
            FROM {table} AS a JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r
            ON a.correlationId = r.correlationId
            WHERE r.globalTid = ? AND a.end > ? AND a.start < ?
        """
        for row in connection.execute(sql, args):
            key = "gpu_kernel" if not extra else COPY_KINDS.get(row["copyKind"], "gpu_other_copy")
            gpu_intervals.append((row["start"], row["end"], key))
    host_intervals = []
    for row in connection.execute("""
        SELECT r.start, r.end, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
        JOIN StringIds AS s ON r.nameId = s.id
        WHERE r.globalTid = ? AND r.end > ? AND r.start < ?
    """, args):
        if row["value"].split("_v", 1)[0] in WAIT_APIS:
            host_intervals.append((row["start"], row["end"], "host_wait"))

    return [summarize_frame(i, frame["start"], frame["end"], gpu_intervals + host_intervals)
            for i, frame in enumerate(frames, start=1)]


def summarize_frame(index, start, end, intervals):
    events = [(start, "", 0), (end, "", 0)]
    for a, b, key in intervals:
        a, b = max(start, a), min(end, b)
        if a < b:
            events.extend(((a, key, 1), (b, key, -1)))
    active = Counter()
    spans = Counter()
    previous = start
    for stamp, changes in groupby(sorted(events), key=lambda t: t[0]):
        width = stamp - previous
        gpu = [key for key, count in active.items() if count and key.startswith("gpu_")]
        waiting = active["host_wait"] > 0
        if gpu:
            spans[gpu[0] if len(gpu) == 1 else "gpu_overlap"] += width
            spans["gpu_active"] += width
            spans["gpu_active_with_blocking_api" if waiting else "gpu_active_without_blocking_api"] += width
            if "gpu_kernel" in gpu:
                spans["gpu_kernel_active"] += width
                if len(gpu) > 1:
                    spans["gpu_copy_kernel_overlap"] += width
            for key in ("gpu_h2d", "gpu_d2h"):
                if key in gpu:
                    spans[f"{key}_active"] += width
        else:
            spans["host_wait_only" if waiting else "host_other"] += width
        for _, key, delta in changes:
            active[key] += delta
        previous = stamp

    wall = end - start
    if sum(spans[key] for key in STACK) != wall:
        raise ValueError(f"frame {index}: exclusive phases do not sum to elapsed time")
    if any(not spans[key] for key in ("gpu_h2d_active", "gpu_d2h_active", "gpu_kernel_active")):
        raise ValueError(f"frame {index}: missing kernel or copy trace data")
    row = {"frame": index, "wall_ms": wall / 1e6, "gpu_kernel_pct": 100 * spans["gpu_kernel_active"] / wall}
    for name in MEASUREMENTS[2:-1]:
        row[name] = spans[name[:-3]] / 1e6
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, required=True, help="expected timed tracker frame count")
    args = parser.parse_args()
    try:
        with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
            frames = read_frames(db)
            if len(frames) != args.frames:
                raise ValueError(f"expected {args.frames} timed frames, found {len(frames)}")
            results = timeline(db, frames)
    except (ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))

    for file, rows in (("frames.csv", results), ("mean.csv", [
        {"frame": len(results), **{key: mean(row[key] for row in results) for key in MEASUREMENTS[1:]}}
    ])):
        with (args.output / file).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MEASUREMENTS)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
