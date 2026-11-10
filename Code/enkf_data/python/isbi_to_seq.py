#!/usr/bin/env python3
"""
isbi_to_seq.py: convert ISBI 2012 Particle Tracking Challenge ground truth
(XML) into the sequence format (FORMAT.md).

Where this fits
---------------
    generate_synthetic.py ─┐
    ctc_to_seq.py ─────────┼─> sequence dir ─> validate_seq.py ─> C++/CUDA engine
    isbi_to_seq.py ────────┘

What it reads
-------------
The challenge ground truth is one XML file per scenario/SNR/density, shaped
like this:

    <root>
      <TrackContestISBI2012 snr="7" density="low" scenario="VESICLE">
        <particle>
          <detection t="0" x="12.3" y="45.6" z="0"/>
          <detection t="1" x="12.9" y="45.1" z="0"/>
        </particle>
        <particle> ... </particle>
      </TrackContestISBI2012>
    </root>

Each <particle> becomes one track with a new id (1, 2, 3, ...). Particles
never divide, so P is always 0. This parser looks for <particle> and
<detection> elements anywhere in the tree and reads attributes
case-insensitively, but check the first file you convert with
validate_seq.py and plot_seq.py in case your copy differs.

The XML has no image size. The challenge movies are 512x512, which is the
default; override with --width/--height if yours differ. Particles near the
border can have coordinates slightly outside the image; by default they are
dropped (the frame is treated as missing for that track) and counted in
the output.

Examples
--------
  python isbi_to_seq.py --xml data/raw/isbi/VESICLE_snr_7_density_low.xml \\
      --out data/isbi_vesicle_low
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import xml.etree.ElementTree as ET

import numpy as np

import seqio


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--xml", required=True, help="ISBI ground-truth XML file")
    p.add_argument("--out", required=True, help="output sequence directory")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument(
        "--clip",
        action="store_true",
        help="clamp out-of-image positions to the border instead of dropping them",
    )
    return p.parse_args(argv)


def attr(elem, name):
    for k, v in elem.attrib.items():
        if k.lower() == name:
            return v
    return None


def main(argv=None):
    args = parse_args(argv)
    root = ET.parse(args.xml).getroot()

    contest = {}
    for elem in root.iter():
        if elem.tag.lower().startswith("trackcontest"):
            contest = {k.lower(): v for k, v in elem.attrib.items()}
            break

    frames_l, ids_l, x_l, y_l = [], [], [], []
    z_values = set()
    next_id = 1
    for particle in root.iter():
        if particle.tag.lower() != "particle":
            continue
        dets = [d for d in particle if d.tag.lower() == "detection"]
        if not dets:
            continue
        for d in dets:
            t, x, y, z = attr(d, "t"), attr(d, "x"), attr(d, "y"), attr(d, "z")
            if t is None or x is None or y is None:
                sys.exit(f"error: detection without t/x/y attributes: {d.attrib}")
            frames_l.append(int(float(t)))
            ids_l.append(next_id)
            x_l.append(float(x))
            y_l.append(float(y))
            if z is not None:
                z_values.add(float(z))
        next_id += 1

    if not frames_l:
        sys.exit(f"error: no <particle>/<detection> elements found in {args.xml}")
    if len(z_values) > 1:
        print("warning: z varies, so this looks like a 3D scenario; z is ignored")

    frames = np.array(frames_l, dtype=np.int64)
    ids = np.array(ids_l, dtype=np.int64)
    xs = np.array(x_l)
    ys = np.array(y_l)

    W, H = args.width, args.height
    outside = (xs < -0.5) | (xs >= W) | (ys < -0.5) | (ys >= H)
    n_out = int(outside.sum())
    if n_out:
        if args.clip:
            xs = np.clip(xs, -0.5, np.nextafter(W, 0))
            ys = np.clip(ys, -0.5, np.nextafter(H, 0))
            print(f"note: clamped {n_out} out-of-image detections to the border")
        else:
            keep = ~outside
            frames, ids, xs, ys = frames[keep], ids[keep], xs[keep], ys[keep]
            print(f"note: dropped {n_out} out-of-image detections (use --clip to keep them)")

    # Check one particle doesn't appear twice in a frame (would break the format).
    key = ids * (frames.max() + 1) + frames
    if np.unique(key).size != key.size:
        sys.exit("error: a particle has two detections in the same frame")

    # Renumber ids to 1..N in case dropping removed whole particles.
    uniq, ids = np.unique(ids, return_inverse=True)
    ids = ids + 1

    meta = {
        "source": "isbi",
        "xml": os.path.abspath(args.xml),
        "contest_attributes": contest,
        "dropped_out_of_image": 0 if args.clip else n_out,
        "clamped_out_of_image": n_out if args.clip else 0,
        "command": " ".join(shlex.quote(a) for a in (argv if argv is not None else sys.argv)),
    }
    seq = seqio.write_sequence(
        args.out,
        frames,
        ids,
        xs,
        ys,
        width=W,
        height=H,
        num_frames=int(frames.max()) + 1,
        meta=meta,
    )
    print(
        f"wrote {args.out}: {seq.num_frames} frames, {seq.tracks.shape[0]} tracks, "
        f"{seq.num_dets} detections"
    )


if __name__ == "__main__":
    main()
