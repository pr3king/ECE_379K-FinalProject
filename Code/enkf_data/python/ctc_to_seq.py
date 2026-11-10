#!/usr/bin/env python3
"""
ctc_to_seq.py: convert Cell Tracking Challenge (CTC) tracking ground truth
into the sequence format (FORMAT.md).

Where this fits
---------------
    generate_synthetic.py ─┐
    ctc_to_seq.py ─────────┼─> sequence dir ─> validate_seq.py ─> C++/CUDA engine
    isbi_to_seq.py ────────┘

What it reads
-------------
A CTC training dataset unpacks like this:

    Fluo-N2DL-HeLa/
      01/                  raw images t000.tif, t001.tif, ...
      01_GT/
        TRA/               man_track000.tif, man_track001.tif, ..., man_track.txt
        SEG/               (not used)

Point --tra-dir at the TRA folder. Each man_trackNNN.tif is a label image
where pixel value L marks track L in that frame (the labels are persistent
across frames). man_track.txt gives "L B E P" for each track. Positions are
the centroid of each label's pixels.

Coordinate convention
---------------------
x is the COLUMN and y is the ROW (origin top left, pixel centers at integer
coordinates). This script computes centroids from flat pixel indices with
row, col = divmod(index, width), so the convention is explicit. Watch out if
you ever swap in skimage.measure.regionprops: its .centroid is (row, col),
the reverse of (x, y).

Note that CTC forbids redistributing its data. Keep the converted sequences
out of your repository too and commit a download script instead.

Examples
--------
  # Whole sequence
  python ctc_to_seq.py --tra-dir data/raw/Fluo-N2DL-HeLa/01_GT/TRA \\
      --out data/hela01

  # Where are the divisions? (prints a table, writes nothing)
  python ctc_to_seq.py --tra-dir data/raw/Fluo-N2DL-HeLa/01_GT/TRA \\
      --report-divisions 10

  # Keep only original frames 20..59 (renumbered to 0..39)
  python ctc_to_seq.py --tra-dir data/raw/Fluo-N2DL-HeLa/01_GT/TRA \\
      --out data/hela01_calm --first 20 --last 59
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shlex
import sys

import numpy as np

import seqio

try:
    import tifffile
except ImportError:  # pragma: no cover
    sys.exit("error: ctc_to_seq.py needs tifffile (pip install tifffile)")


FRAME_RE = re.compile(r"man_track(\d+)\.tiff?$", re.IGNORECASE)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tra-dir", required=True, help="path to <dataset>/<seq>_GT/TRA")
    p.add_argument("--out", help="output sequence directory")
    p.add_argument("--first", type=int, help="first original frame to keep (inclusive)")
    p.add_argument("--last", type=int, help="last original frame to keep (inclusive)")
    p.add_argument(
        "--report-divisions",
        type=int,
        metavar="WINDOW",
        help="print the number of divisions per WINDOW frames and exit",
    )
    args = p.parse_args(argv)
    if args.report_divisions is None and not args.out:
        p.error("--out is required unless --report-divisions is given")
    return args


def find_frames(tra_dir: str) -> dict[int, str]:
    frames = {}
    for path in glob.glob(os.path.join(tra_dir, "man_track*.tif*")):
        m = FRAME_RE.search(os.path.basename(path))
        if m:
            frames[int(m.group(1))] = path
    if not frames:
        sys.exit(f"error: no man_trackNNN.tif files in {tra_dir}")
    return dict(sorted(frames.items()))


def read_man_track(tra_dir: str) -> np.ndarray:
    path = os.path.join(tra_dir, "man_track.txt")
    if not os.path.exists(path):
        sys.exit(f"error: {path} not found")
    table = np.loadtxt(path, dtype=np.int64, ndmin=2)
    if table.size == 0:
        return np.zeros((0, 4), dtype=np.int64)
    if table.shape[1] != 4:
        sys.exit(f"error: {path} should have 4 columns (L B E P)")
    return table


def report_divisions(table: np.ndarray, frame_ids: list[int], window: int) -> None:
    """A division shows up as daughters (P != 0) beginning at frame B."""
    daughters = table[table[:, 3] != 0]
    # Two daughters per division, so count distinct (parent, B) pairs.
    events = {(int(p), int(b)) for _, b, _, p in daughters}
    div_frames = np.array(sorted(b for _, b in events), dtype=np.int64)
    lo, hi = min(frame_ids), max(frame_ids)
    print(f"{len(events)} divisions in frames {lo}..{hi}")
    print(f"{'frames':>14}  divisions  tracks alive at start")
    for start in range(lo, hi + 1, window):
        stop = min(start + window - 1, hi)
        n = int(((div_frames >= start) & (div_frames <= stop)).sum())
        alive = int(((table[:, 1] <= start) & (table[:, 2] >= start)).sum())
        print(f"{start:>6}..{stop:<6}  {n:>9}  {alive:>21}")


def centroids(label_img: np.ndarray):
    """Centroid (x=col, y=row) of every nonzero label in a 2D label image."""
    h, w = label_img.shape
    flat = label_img.ravel()
    nz = np.flatnonzero(flat)
    if nz.size == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    labels = flat[nz].astype(np.int64)
    rows, cols = np.divmod(nz, w)
    counts = np.bincount(labels)
    sx = np.bincount(labels, weights=cols)
    sy = np.bincount(labels, weights=rows)
    present = np.flatnonzero(counts)
    return present, sx[present] / counts[present], sy[present] / counts[present]


def guess_names(tra_dir: str):
    tra_dir = os.path.abspath(tra_dir)
    gt_dir = os.path.dirname(tra_dir)  # .../01_GT
    dataset_dir = os.path.dirname(gt_dir)  # .../Fluo-N2DL-HeLa
    seq = os.path.basename(gt_dir).replace("_GT", "")
    raw_dir = os.path.join(dataset_dir, seq)
    return os.path.basename(dataset_dir), seq, raw_dir


def main(argv=None):
    args = parse_args(argv)
    files = find_frames(args.tra_dir)
    table = read_man_track(args.tra_dir)

    if args.report_divisions is not None:
        report_divisions(table, list(files), args.report_divisions)
        return

    all_ids = list(files)
    first = all_ids[0] if args.first is None else args.first
    last = all_ids[-1] if args.last is None else args.last
    if first > last:
        sys.exit("error: --first is after --last")
    missing = [t for t in range(first, last + 1) if t not in files]
    if missing:
        sys.exit(f"error: missing mask files for frames {missing[:10]}")

    frames_l, ids_l, x_l, y_l = [], [], [], []
    width = height = None
    for t in range(first, last + 1):
        try:
            img = np.squeeze(tifffile.imread(files[t]))
        except ValueError as e:
            if "imagecodecs" in str(e):
                sys.exit(
                    f"error: {files[t]} is compressed and tifffile needs the imagecodecs "
                    "package to decode it.\n"
                    "       Install it into the same Python you run this script with:\n"
                    "         python -m pip install imagecodecs"
                )
            raise
        if img.ndim != 2:
            sys.exit(
                f"error: {files[t]} has shape {img.shape}; only 2D datasets are supported"
            )
        if width is None:
            height, width = img.shape
        elif img.shape != (height, width):
            sys.exit(f"error: {files[t]} has shape {img.shape}, expected {(height, width)}")
        labs, cx, cy = centroids(img)
        frames_l.append(np.full(labs.size, t - first, dtype=np.int64))
        ids_l.append(labs)
        x_l.append(cx)
        y_l.append(cy)

    frames = np.concatenate(frames_l)
    ids = np.concatenate(ids_l)
    xs = np.concatenate(x_l)
    ys = np.concatenate(y_l)
    num_frames = last - first + 1

    # B and E come from the masks we actually read, so tracks.txt and
    # detections.bin can't disagree. P comes from man_track.txt, but only if
    # the parent is also present in the kept window.
    tracks = seqio.build_tracks_table(frames, ids)
    known = {int(r[0]): r for r in table}
    kept = set(int(l) for l in tracks[:, 0])
    n_unlisted = n_moved = 0
    for row in tracks:
        lab = int(row[0])
        info = known.get(lab)
        if info is None:
            n_unlisted += 1
            continue
        parent = int(info[3])
        row[3] = parent if parent in kept else 0
        # Compare with the annotation's own B/E, clipped to the window.
        b = max(int(info[1]), first) - first
        e = min(int(info[2]), last) - first
        if (b, e) != (int(row[1]), int(row[2])):
            n_moved += 1
    if n_unlisted:
        print(f"warning: {n_unlisted} labels in the masks are not in man_track.txt (P set to 0)")
    if n_moved:
        print(
            f"warning: {n_moved} tracks have B/E in man_track.txt that differ from the masks; "
            "using the masks"
        )

    dataset, seq_name, raw_dir = guess_names(args.tra_dir)
    meta = {
        "source": "ctc",
        "dataset": dataset,
        "sequence": seq_name,
        "tra_dir": os.path.abspath(args.tra_dir),
        "raw_dir": raw_dir if os.path.isdir(raw_dir) else None,
        "first_original_frame": first,
        "last_original_frame": last,
        "frame_offset": first,
        "position": "label centroid, x=col y=row, pixel centers at integers",
        "command": " ".join(shlex.quote(a) for a in (argv if argv is not None else sys.argv)),
    }
    seq = seqio.write_sequence(
        args.out,
        frames,
        ids,
        xs,
        ys,
        width=width,
        height=height,
        num_frames=num_frames,
        tracks=tracks,
        meta=meta,
    )
    n_div = len({(int(p), int(b)) for _, b, _, p in seq.tracks if p != 0})
    print(
        f"wrote {args.out}: {dataset}/{seq_name} frames {first}..{last}, "
        f"{width}x{height} px, {seq.tracks.shape[0]} tracks, {seq.num_dets} detections, "
        f"{n_div} divisions"
    )


if __name__ == "__main__":
    main()
