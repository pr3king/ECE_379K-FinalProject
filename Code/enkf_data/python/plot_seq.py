#!/usr/bin/env python3
"""
plot_seq.py: draw a sequence's ground-truth tracks to a PNG for eyeballing.

Where this fits
---------------
    producers ─> sequence dir ─> validate_seq.py ─> engine
                              └> plot_seq.py (visual sanity check)

The most useful check is a converted CTC sequence drawn over its raw image:
if the dots sit on the nuclei, the coordinate convention (x = column,
y = row) is right. If the pattern looks mirrored across the diagonal, x and
y are swapped somewhere.

Colors use the same scheme recommended for the GUI: hue = frac(id * 0.618),
so neighbouring ids get well-separated colors and a color jumping between
cells means an identity swap.

Examples
--------
  # Frame 30 with 10-frame trails over the raw CTC image (found via meta.json)
  python plot_seq.py data/hela01 --frame 30 --trail 10 --raw --out hela30.png

  # Full trajectories of a synthetic sequence
  python plot_seq.py data/syn_small --all --out syn_tracks.png

  # Any image as background
  python plot_seq.py data/isbi_vesicle_low --frame 0 --image frame000.tif --out isbi0.png

  # What the tracker sees: detector output (from detector_demo --csv) drawn
  # as unlabeled white crosses over the colored truth
  detector_demo data/syn_small --sigma 3 --csv meas.csv
  python plot_seq.py data/syn_small --frame 30 --meas meas.csv --out syn30_meas.png
"""

from __future__ import annotations

import argparse
import colorsys
import glob
import os
import sys

import numpy as np

import seqio

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
except ImportError:  # pragma: no cover
    sys.exit("error: plot_seq.py needs matplotlib (pip install matplotlib)")


def id_color(i: int):
    return colorsys.hsv_to_rgb((i * 0.6180339887) % 1.0, 0.85, 1.0)


def find_raw_image(seq):
    raw_dir = seq.meta.get("raw_dir")
    if not raw_dir:
        return None
    return raw_dir, int(seq.meta.get("frame_offset", 0))


def load_image(path):
    try:
        import tifffile

        if path.lower().endswith((".tif", ".tiff")):
            return np.squeeze(tifffile.imread(path))
    except ImportError:
        pass
    return plt.imread(path)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("seq_dir")
    p.add_argument("--out", required=True, help="output PNG")
    p.add_argument("--frame", type=int, default=0, help="frame to draw (default 0)")
    p.add_argument("--trail", type=int, default=10, help="frames of trail behind each cell")
    p.add_argument("--all", action="store_true", help="draw every track's full trajectory")
    p.add_argument(
        "--meas",
        help="CSV from detector_demo --csv; draws that frame's measurements as white crosses",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--image", help="background image file")
    g.add_argument("--raw", action="store_true", help="use the CTC raw frame from meta.json")
    args = p.parse_args(argv)

    seq = seqio.read_sequence(args.seq_dir)
    if not 0 <= args.frame < seq.num_frames:
        sys.exit(f"error: --frame must be in [0, {seq.num_frames})")
    frame_of = seq.frame_index()

    bg = None
    if args.image:
        bg = load_image(args.image)
    elif args.raw:
        found = find_raw_image(seq)
        if found is None:
            sys.exit("error: meta.json has no raw_dir (only CTC conversions record one)")
        raw_dir, offset = found
        orig = args.frame + offset
        hits = [h for pat in (f"t{orig:03d}.tif", f"t{orig:04d}.tif")
                for h in glob.glob(os.path.join(raw_dir, pat))]
        if not hits:
            sys.exit(f"error: no raw image for original frame {orig} in {raw_dir}")
        bg = load_image(hits[0])

    scale = 8.0 / max(seq.width, seq.height)
    fig, ax = plt.subplots(figsize=(max(4, seq.width * scale), max(4, seq.height * scale)), dpi=150)
    if bg is not None:
        lo, hi = np.percentile(bg, [1, 99.5])
        ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi, origin="upper")
    else:
        ax.set_facecolor("black")

    t0 = 0 if args.all else max(0, args.frame - args.trail)
    t1 = seq.num_frames - 1 if args.all else args.frame
    sel = (frame_of >= t0) & (frame_of <= t1)
    ids = seq.true_id[sel].astype(np.int64)
    fr = frame_of[sel]
    xs, ys = seq.x[sel], seq.y[sel]
    order = np.lexsort((fr, ids))
    ids, fr, xs, ys = ids[order], fr[order], xs[order], ys[order]
    joined = (ids[1:] == ids[:-1]) & (fr[1:] == fr[:-1] + 1)
    segs = np.stack(
        [np.stack([xs[:-1], ys[:-1]], 1), np.stack([xs[1:], ys[1:]], 1)], axis=1
    )[joined]
    colors = [id_color(int(i)) for i in ids[:-1][joined]]
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=0.8, alpha=0.8))

    if not args.all:
        s = seq.frame_slice(args.frame)
        ax.scatter(
            seq.x[s], seq.y[s], s=10,
            c=[id_color(int(i)) for i in seq.true_id[s]],
            edgecolors="white", linewidths=0.3,
        )

    if args.meas:
        data = np.genfromtxt(args.meas, delimiter=",", names=True)
        rows = data[data["frame"] == args.frame]
        # Unlabeled on purpose: this is all the tracker gets.
        ax.scatter(rows["x"], rows["y"], s=14, marker="x", c="white", linewidths=0.7,
                   label=f"measurements ({rows.size})")
        ax.legend(loc="upper right", fontsize=7, framealpha=0.6)

    # Pixel-center convention: pixel (c, r) covers [c-0.5, c+0.5) x [r-0.5, r+0.5).
    ax.set_xlim(-0.5, seq.width - 0.5)
    ax.set_ylim(seq.height - 0.5, -0.5)  # row 0 at the top, like the image
    ax.set_aspect("equal")
    title = "all frames" if args.all else f"frame {args.frame} (trail {args.frame - t0})"
    ax.set_title(f"{os.path.basename(os.path.normpath(args.seq_dir))}: {title}", fontsize=9)
    ax.set_xlabel("x (column, px)")
    ax.set_ylabel("y (row, px)")
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
