#!/usr/bin/env python3
"""
export_frames.py: turn a CTC sequence's raw microscope frames into
frames.bin, the 8-bit video the GUI draws underneath the tracks.

Why a separate file: the raw frames are 16-bit, LZW-compressed TIFFs, which
would need libtiff in C++. Python already reads them (tifffile +
imagecodecs), so this script converts them once and the GUI reads a plain
binary file. Same pattern as the rest of the project: Python prepares data,
C++ consumes it.

Usage:
  python gui/export_frames.py data/hela01
  python gui/export_frames.py data/hela01 --raw-dir data/raw/Fluo-N2DL-HeLa/01

It finds the raw frames through meta.json (written by ctc_to_seq.py). If that
path is stale (for example, the data folder was copied from somewhere
else), it also tries data/raw/<dataset>/<sequence> next to the sequence, or
you can pass --raw-dir.

Brightness: frames are scaled to 8 bits with one contrast range for the whole
sequence (the 1st to 99.7th percentile of a sample of pixels), so brightness
doesn't flicker from frame to frame.

Output format (little-endian), read by gui/include/enkf/gui/demo.hpp:
  char magic[4] = "ENKI"; uint32 version = 1; uint32 num_frames;
  uint32 width; uint32 height; uint32 reserved; then num_frames*height*width bytes
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

try:
    import tifffile
except ImportError:  # pragma: no cover
    sys.exit("error: needs tifffile and imagecodecs (pip install tifffile imagecodecs)")


def candidate_raw_dirs(seq_dir: str, meta: dict, override: str | None):
    if override:
        yield override
    if meta.get("raw_dir"):
        yield meta["raw_dir"]
    if meta.get("dataset") and meta.get("sequence"):
        data_dir = os.path.dirname(os.path.abspath(seq_dir))
        yield os.path.join(data_dir, "raw", meta["dataset"], meta["sequence"])


def find_frame(raw_dir: str, t: int):
    for pat in (f"t{t:03d}.tif", f"t{t:04d}.tif", f"t{t:03d}.tiff", f"t{t:04d}.tiff"):
        hits = glob.glob(os.path.join(raw_dir, pat))
        if hits:
            return hits[0]
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("seq_dir", help="a converted CTC sequence, e.g. data/hela01")
    p.add_argument("--raw-dir", help="folder with the raw t000.tif ... frames")
    args = p.parse_args(argv)

    meta_path = os.path.join(args.seq_dir, "meta.json")
    if not os.path.exists(meta_path):
        sys.exit(f"error: {meta_path} not found; is this a sequence directory?")
    with open(meta_path) as f:
        meta = json.load(f)
    if meta.get("source") != "ctc" and not args.raw_dir:
        sys.exit("error: only CTC sequences have raw frames (synthetic data has no video)")

    T, W, H = int(meta["num_frames"]), int(meta["width"]), int(meta["height"])
    offset = int(meta.get("frame_offset", 0))

    raw_dir = None
    for cand in candidate_raw_dirs(args.seq_dir, meta, args.raw_dir):
        if cand and find_frame(cand, offset) is not None:
            raw_dir = cand
            break
    if raw_dir is None:
        tried = [c for c in candidate_raw_dirs(args.seq_dir, meta, args.raw_dir) if c]
        sys.exit("error: couldn't find the raw frames. Tried:\n  " + "\n  ".join(tried) +
                 "\nPass --raw-dir pointing at the folder with t000.tif, t001.tif, ...")

    frames = []
    for t in range(T):
        path = find_frame(raw_dir, t + offset)
        if path is None:
            sys.exit(f"error: missing raw frame for original frame {t + offset} in {raw_dir}")
        try:
            img = np.squeeze(tifffile.imread(path))
        except ValueError as e:
            if "imagecodecs" in str(e):
                sys.exit("error: the frames are compressed; run: python -m pip install imagecodecs")
            raise
        if img.shape != (H, W):
            sys.exit(f"error: {path} is {img.shape}, the sequence is {(H, W)}")
        frames.append(img)

    stack = np.stack(frames)
    sample = stack[:, ::4, ::4].ravel()
    lo, hi = np.percentile(sample, [1.0, 99.7])
    if hi <= lo:
        hi = lo + 1
    out8 = np.clip((stack.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)

    out_path = os.path.join(args.seq_dir, "frames.bin")
    with open(out_path, "wb") as f:
        f.write(b"ENKI")
        f.write(struct.pack("<5I", 1, T, W, H, 0))
        f.write(np.ascontiguousarray(out8).tobytes())
    print(f"wrote {out_path}: {T} frames, {W}x{H}, from {raw_dir} "
          f"({os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
