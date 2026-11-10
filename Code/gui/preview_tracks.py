#!/usr/bin/env python3
"""
preview_tracks.py: animate the tracker's output as a GIF (or one PNG frame).

This is a stand-in for the live GUI so you can SEE what the tracker did
before the GUI exists. It replays a run offline; the GUI will draw the same
things live, frame by frame, while the tracker runs.

What it draws per frame:
  * the microscope image (CTC data with --raw), else a black background
  * each confirmed track's recent trail and current estimate, colored by
    track uid with the GUI's golden-ratio hues; a color jumping between
    cells is an identity swap
  * optionally the detector's noisy points (white x) and the true positions
    (small grey dots), so you can compare raw input, estimate and truth

Workflow:
  build/bin/run_tracker data/syn_small --tracks-out tracks.csv --meas-out meas.csv
  python gui/preview_tracks.py data/syn_small --tracks tracks.csv --meas meas.csv \\
      --truth --out figures/syn_small_tracks.gif

  # Real cells over the real video
  build/bin/run_tracker data/hela01 --tracks-out hela_tracks.csv --accel-std 0.5
  python gui/preview_tracks.py data/hela01 --tracks hela_tracks.csv --raw \\
      --out figures/hela_tracks.gif

  # One still frame instead of an animation
  python gui/preview_tracks.py data/syn_small --tracks tracks.csv --frame 40 --out f40.png
"""

from __future__ import annotations

import argparse
import colorsys
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "enkf_data", "python"))
import seqio  # noqa: E402

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
except ImportError:  # pragma: no cover
    sys.exit("error: needs matplotlib (pip install matplotlib)")

CONFIRMED = 2


def uid_color(u):
    return colorsys.hsv_to_rgb((int(u) * 0.6180339887) % 1.0, 0.85, 1.0)


def load_raw_frame(seq, t):
    raw_dir = seq.meta.get("raw_dir")
    if not raw_dir:
        return None
    orig = t + int(seq.meta.get("frame_offset", 0))
    for pat in (f"t{orig:03d}.tif", f"t{orig:04d}.tif"):
        hits = glob.glob(os.path.join(raw_dir, pat))
        if hits:
            import tifffile

            return np.squeeze(tifffile.imread(hits[0]))
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("seq_dir")
    p.add_argument("--tracks", required=True, help="CSV from run_tracker --tracks-out")
    p.add_argument("--meas", help="CSV from run_tracker --meas-out (noisy points)")
    p.add_argument("--truth", action="store_true", help="also draw true positions")
    p.add_argument("--raw", action="store_true", help="draw the CTC microscope frames underneath")
    p.add_argument("--out", required=True, help=".gif for an animation, .png with --frame")
    p.add_argument("--frame", type=int, help="render only this frame (still image)")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, help="last frame to animate (default: all)")
    p.add_argument("--trail", type=int, default=15, help="frames of trail (default 15)")
    p.add_argument("--fps", type=float, default=8)
    p.add_argument("--all-tracks", action="store_true", help="include tentative tracks")
    args = p.parse_args(argv)

    seq = seqio.read_sequence(args.seq_dir)
    tr = np.genfromtxt(args.tracks, delimiter=",", names=True)
    if not args.all_tracks:
        tr = tr[tr["status"] == CONFIRMED]
    meas = np.genfromtxt(args.meas, delimiter=",", names=True) if args.meas else None
    frame_of = seq.frame_index()

    last = int(tr["frame"].max()) if tr.size else 0
    if args.last is not None:
        last = min(last, args.last)
    frames = [args.frame] if args.frame is not None else list(range(args.first, last + 1))
    raw_cache = {}

    scale = 7.0 / max(seq.width, seq.height)
    fig, ax = plt.subplots(figsize=(max(4, seq.width * scale), max(4, seq.height * scale)), dpi=100)

    def draw(t):
        ax.clear()
        bg = None
        if args.raw:
            if t not in raw_cache:
                raw_cache[t] = load_raw_frame(seq, t)
            bg = raw_cache[t]
        if bg is not None:
            lo, hi = np.percentile(bg, [1, 99.5])
            ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi, origin="upper")
        else:
            ax.set_facecolor("black")

        if args.truth:
            s = seq.frame_slice(t)
            ax.scatter(seq.x[s], seq.y[s], s=6, c="#888888", linewidths=0, label="truth")

        win = tr[(tr["frame"] > t - args.trail) & (tr["frame"] <= t)]
        if win.size:
            order = np.lexsort((win["frame"], win["uid"]))
            w = win[order]
            joined = (w["uid"][1:] == w["uid"][:-1]) & (w["frame"][1:] == w["frame"][:-1] + 1)
            segs = np.stack([np.stack([w["x"][:-1], w["y"][:-1]], 1),
                             np.stack([w["x"][1:], w["y"][1:]], 1)], axis=1)[joined]
            ax.add_collection(LineCollection(segs, colors=[uid_color(u) for u in w["uid"][:-1][joined]],
                                             linewidths=1.2, alpha=0.9))
        now = tr[tr["frame"] == t]
        if now.size:
            ax.scatter(now["x"], now["y"], s=16, c=[uid_color(u) for u in now["uid"]],
                       edgecolors="white", linewidths=0.4, zorder=3)
        if meas is not None:
            m = meas[meas["frame"] == t]
            ax.scatter(m["x"], m["y"], s=12, marker="x", c="white", linewidths=0.6, zorder=4)

        ax.set_xlim(-0.5, seq.width - 0.5)
        ax.set_ylim(seq.height - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        n_now = int(now.size)
        ax.set_title(f"frame {t}   confirmed tracks {n_now}", fontsize=9)
        return []

    if args.frame is not None:
        draw(args.frame)
        fig.tight_layout()
        fig.savefig(args.out)
    else:
        fig.tight_layout()
        anim = FuncAnimation(fig, draw, frames=frames, blit=False)
        anim.save(args.out, writer=PillowWriter(fps=args.fps))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
