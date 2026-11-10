#!/usr/bin/env python3
"""
validate_seq.py: check a sequence directory against FORMAT.md and print
summary statistics and the checksum.

Where this fits
---------------
    producers ─> sequence dir ─> validate_seq.py ─> C++/CUDA engine

Run it on every sequence, whatever produced it, before handing it to the
engine. It exits with status 1 if any check fails, so it works in scripts
and CI.

What it checks
--------------
  * header, file size, offsets (structure)
  * ids are >= 1 and strictly increasing within each frame (so no duplicates)
  * coordinates are finite and inside the image
  * every id has a tracks.txt line, every line has detections,
    and detections only occur within [B, E]
  * parents exist and end strictly before their daughters begin
  * meta.json agrees with the binary header
Gaps inside [B, E] are reported but allowed.

What it prints
--------------
  * counts: frames, tracks, detections, divisions, gaps
  * detections per frame (min / mean / max)
  * per-frame step size of each track (px/frame)
  * nearest-neighbour distance between cells in the same frame (px)
  * the checksum, which seq_info (C++) must reproduce exactly

The step and nearest-neighbour numbers are the two that decide how hard
association is. A ratio of noise σ to nearest-neighbour distance near 0.5
is where nearest-neighbour matching starts to swap identities. Compare these
numbers between a CTC sequence and your synthetic data to tune
generate_synthetic.py (--speed, --spacing).

Examples
--------
  python validate_seq.py data/syn_small
  python validate_seq.py data/hela01 data/syn_small data/isbi_vesicle_low
  python validate_seq.py --quiet data/sweep_*     # only errors and checksums
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import seqio


class Report:
    def __init__(self, name, quiet):
        self.name = name
        self.quiet = quiet
        self.errors = []
        self.warnings = []

    def error(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    def info(self, msg):
        if not self.quiet:
            print(f"  {msg}")


def check_structure(seq, r):
    off = seq.offsets
    if off[0] != 0:
        r.error(f"offsets[0] = {off[0]}, expected 0")
    if np.any(np.diff(off.astype(np.int64)) < 0):
        r.error("offsets are not non-decreasing")
    if int(off[-1]) != seq.num_dets:
        r.error(f"offsets[-1] = {off[-1]}, expected num_dets = {seq.num_dets}")


def check_ids_and_coords(seq, frame_of, r):
    ids = seq.true_id.astype(np.int64)
    if ids.size and ids.min() < 1:
        r.error(f"{int((ids < 1).sum())} detections have id < 1 (0 is background)")
    # Strictly increasing within each frame.
    same_frame = frame_of[1:] == frame_of[:-1]
    bad = same_frame & (ids[1:] <= ids[:-1])
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        r.error(
            f"{int(bad.sum())} places where ids are not strictly increasing within a frame "
            f"(first: frame {frame_of[i]}, ids {ids[i]} then {ids[i + 1]}); "
            "duplicates or unsorted data"
        )
    x, y = seq.x, seq.y
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        r.error("non-finite coordinates")
    out = (x < -0.5) | (x >= seq.width) | (y < -0.5) | (y >= seq.height)
    if out.any():
        i = int(np.flatnonzero(out)[0])
        r.error(
            f"{int(out.sum())} detections outside the image "
            f"(first: frame {frame_of[i]} id {ids[i]} at ({x[i]:.2f}, {y[i]:.2f}); "
            f"image is {seq.width}x{seq.height})"
        )


def check_tracks(seq, frame_of, r):
    tr = seq.tracks
    labels = tr[:, 0]
    if np.unique(labels).size != labels.size:
        r.error("tracks.txt has duplicate labels")
    if np.any(tr[:, 1] > tr[:, 2]):
        r.error("tracks.txt has rows with B > E")
    if np.any(tr[:, 1] < 0) or np.any(tr[:, 2] >= seq.num_frames):
        r.error("tracks.txt has B or E outside [0, num_frames)")

    ids = seq.true_id.astype(np.int64)
    order = np.argsort(labels)
    sorted_labels = labels[order]
    if sorted_labels.size == 0:
        pos_c = np.zeros(ids.size, dtype=np.int64)
        listed = np.zeros(ids.size, dtype=bool)
    else:
        pos_c = np.clip(np.searchsorted(sorted_labels, ids), 0, sorted_labels.size - 1)
        listed = sorted_labels[pos_c] == ids
    if ids.size and not np.all(listed):
        missing = np.unique(ids[~listed])
        r.error(f"{missing.size} ids in detections.bin have no tracks.txt line (e.g. {missing[:5]})")

    if ids.size and np.any(listed):
        row = order[pos_c[listed]]
        f = frame_of[listed]
        outside = (f < tr[row, 1]) | (f > tr[row, 2])
        if outside.any():
            r.error(f"{int(outside.sum())} detections fall outside their track's [B, E]")

    det_labels, det_counts = np.unique(ids, return_counts=True)
    empty = np.setdiff1d(labels, det_labels)
    if empty.size:
        r.error(f"{empty.size} tracks.txt lines have no detections (e.g. {empty[:5]})")

    # Gaps: a track present in fewer frames than its span.
    span = dict(zip(labels.tolist(), (tr[:, 2] - tr[:, 1] + 1).tolist()))
    n_gappy = sum(1 for l, c in zip(det_labels.tolist(), det_counts.tolist()) if c < span.get(l, c))
    if n_gappy:
        r.warn(f"{n_gappy} tracks have gaps inside [B, E] (allowed; the engine must cope)")

    # Parents.
    info = {int(l): (int(b), int(e)) for l, b, e, _ in tr}
    n_bad_parent = 0
    for l, b, e, p in tr:
        if p == 0:
            continue
        if p == l or int(p) not in info or info[int(p)][1] >= b:
            n_bad_parent += 1
    if n_bad_parent:
        r.error(f"{n_bad_parent} tracks have a missing parent or a parent that doesn't end first")
    return n_gappy


def check_meta(seq, r):
    m = seq.meta
    if not m:
        r.warn("meta.json missing or empty")
        return
    for key in ("width", "height", "num_frames"):
        if key in m and int(m[key]) != getattr(seq, key):
            r.error(f"meta.json {key} = {m[key]} but header says {getattr(seq, key)}")
    if m.get("format_version", seqio.FORMAT_VERSION) != seqio.FORMAT_VERSION:
        r.error(f"meta.json format_version = {m['format_version']}")
    if "source" not in m:
        r.warn("meta.json has no 'source' key")


def step_stats(seq, frame_of):
    ids = seq.true_id.astype(np.int64)
    order = np.lexsort((frame_of, ids))
    i, f = ids[order], frame_of[order]
    x, y = seq.x[order].astype(np.float64), seq.y[order].astype(np.float64)
    consecutive = (i[1:] == i[:-1]) & (f[1:] == f[:-1] + 1)
    return np.hypot(np.diff(x), np.diff(y))[consecutive]


def nn_stats(seq, rng, max_frames=5):
    """Nearest-neighbour distances on a few sampled frames.

    Uses scipy's KD-tree if installed; otherwise brute force on a random
    subset of query points (still exact distances, just fewer of them).
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    max_points = 1_000_000 if cKDTree is not None else 300
    counts = np.diff(seq.offsets).astype(np.int64)
    candidates = np.flatnonzero(counts >= 2)
    if candidates.size == 0:
        return np.zeros(0)
    picks = np.linspace(0, candidates.size - 1, min(max_frames, candidates.size)).astype(int)
    out = []
    for t in candidates[picks]:
        s = seq.frame_slice(int(t))
        pts = np.stack([seq.x[s], seq.y[s]], axis=1).astype(np.float64)
        queries = pts
        if pts.shape[0] > max_points:
            queries = pts[rng.choice(pts.shape[0], max_points, replace=False)]
        if cKDTree is not None:
            d, _ = cKDTree(pts).query(queries, k=2)
            out.append(d[:, 1])
            continue
        for c in range(0, queries.shape[0], 256):
            q = queries[c : c + 256]
            d2 = ((q[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
            d2[d2 == 0] = np.inf  # ignore self (and exact duplicates)
            out.append(np.sqrt(d2.min(axis=1)))
    return np.concatenate(out) if out else np.zeros(0)


def describe(a):
    if a.size == 0:
        return "n/a"
    p = np.percentile(a, [5, 50, 95])
    return f"median {p[1]:.2f}, 5-95% {p[0]:.2f}..{p[2]:.2f}, mean {a.mean():.2f}"


def validate(path, quiet):
    r = Report(path, quiet)
    print(f"{path}")
    try:
        seq = seqio.read_sequence(path)
    except (seqio.FormatError, OSError, ValueError, json.JSONDecodeError) as e:
        r.error(str(e))
        print(f"  ERROR: {e}")
        return False

    check_structure(seq, r)
    if r.errors:  # the rest assumes valid offsets
        for e in r.errors:
            print(f"  ERROR: {e}")
        return False
    frame_of = seq.frame_index()
    check_ids_and_coords(seq, frame_of, r)
    n_gappy = check_tracks(seq, frame_of, r)
    check_meta(seq, r)

    counts = np.diff(seq.offsets).astype(np.int64)
    n_div = len({(int(p), int(b)) for _, b, _, p in seq.tracks if p != 0})
    r.info(
        f"source {seq.meta.get('source', '?')}, {seq.width}x{seq.height} px, "
        f"{seq.num_frames} frames, {seq.tracks.shape[0]} tracks, {seq.num_dets} detections"
    )
    r.info(f"divisions {n_div}, tracks with gaps {n_gappy}")
    r.info(f"detections/frame: min {counts.min()}, mean {counts.mean():.1f}, max {counts.max()}")
    if not quiet:
        r.info(f"step (px/frame): {describe(step_stats(seq, frame_of))}")
        r.info(f"nearest neighbour (px): {describe(nn_stats(seq, np.random.default_rng(0)))}")
    print(f"  checksum 0x{seqio.checksum(seq):016x}")

    for w in r.warnings:
        print(f"  warning: {w}")
    for e in r.errors:
        print(f"  ERROR: {e}")
    print(f"  {'OK' if not r.errors else 'FAILED'}")
    return not r.errors


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("seq_dirs", nargs="+", help="sequence directories to check")
    p.add_argument("--quiet", action="store_true", help="skip statistics")
    args = p.parse_args(argv)
    ok = all([validate(d, args.quiet) for d in args.seq_dirs])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
