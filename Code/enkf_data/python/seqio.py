"""
seqio.py: read and write the sequence format described in FORMAT.md.

Every producer (generate_synthetic.py, ctc_to_seq.py, isbi_to_seq.py) writes
through write_sequence() so that sorting, offsets and the tracks table are
built the same way no matter where the data came from. Every Python consumer
(validate_seq.py, plot_seq.py) reads through read_sequence().

The C++ counterpart is cpp/include/enkf/seq_loader.hpp. If you change the
layout here, change it there too and bump FORMAT_VERSION.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"ENKF"
FORMAT_VERSION = 1
HEADER_DTYPE = np.dtype(
    [
        ("magic", "S4"),
        ("version", "<u4"),
        ("num_frames", "<u4"),
        ("width", "<u4"),
        ("height", "<u4"),
        ("reserved", "<u4"),
        ("num_dets", "<u8"),
    ]
)
assert HEADER_DTYPE.itemsize == 32

DETECTIONS_FILE = "detections.bin"
TRACKS_FILE = "tracks.txt"
META_FILE = "meta.json"


@dataclass
class Sequence:
    """One sequence in memory. Arrays are exactly what is on disk."""

    width: int
    height: int
    num_frames: int
    offsets: np.ndarray  # uint64, shape (T+1,)
    x: np.ndarray  # float32, shape (D,)
    y: np.ndarray  # float32, shape (D,)
    true_id: np.ndarray  # int32, shape (D,)
    tracks: np.ndarray  # int64, shape (num_tracks, 4): columns L, B, E, P
    meta: dict = field(default_factory=dict)

    @property
    def num_dets(self) -> int:
        return int(self.x.shape[0])

    def frame_slice(self, t: int) -> slice:
        return slice(int(self.offsets[t]), int(self.offsets[t + 1]))

    def frame_index(self) -> np.ndarray:
        """Frame number of every detection, shape (D,). Handy for analysis."""
        counts = np.diff(self.offsets).astype(np.int64)
        return np.repeat(np.arange(self.num_frames, dtype=np.int32), counts)


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def build_tracks_table(
    frames: np.ndarray, ids: np.ndarray, parents: dict[int, int] | None = None
) -> np.ndarray:
    """Derive the L B E P table from detections.

    B and E are the first and last frames each id appears in. `parents` maps
    a daughter label to its parent label; anything not in it gets P = 0.
    """
    if ids.size == 0:
        return np.zeros((0, 4), dtype=np.int64)
    labels, inverse = np.unique(ids, return_inverse=True)
    begin = np.full(labels.shape, np.iinfo(np.int64).max, dtype=np.int64)
    end = np.full(labels.shape, -1, dtype=np.int64)
    np.minimum.at(begin, inverse, frames.astype(np.int64))
    np.maximum.at(end, inverse, frames.astype(np.int64))
    parent = np.zeros(labels.shape, dtype=np.int64)
    if parents:
        for i, lab in enumerate(labels):
            parent[i] = parents.get(int(lab), 0)
    return np.stack([labels.astype(np.int64), begin, end, parent], axis=1)


def write_sequence(
    out_dir: str,
    frames: np.ndarray,
    ids: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    width: int,
    height: int,
    num_frames: int,
    tracks: np.ndarray | None = None,
    parents: dict[int, int] | None = None,
    meta: dict | None = None,
) -> Sequence:
    """Write a sequence directory.

    Inputs are flat, unsorted arrays with one entry per detection: the frame
    number, the ground-truth id, and the position (x = column, y = row).
    This function sorts them by (frame, id), builds the offsets array and
    writes all three files.

    Pass either `tracks` (an explicit L B E P table, e.g. copied from CTC's
    man_track.txt) or `parents` (a {daughter: parent} dict); if you pass
    neither, every track gets P = 0. When `tracks` is None, B and E are
    derived from the detections.
    """
    frames = np.asarray(frames, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if not (frames.shape == ids.shape == x.shape == y.shape):
        raise ValueError("frames, ids, x and y must have the same length")
    if frames.size and (frames.min() < 0 or frames.max() >= num_frames):
        raise ValueError("frame numbers must be in [0, num_frames)")
    if ids.size and ids.min() < 1:
        raise ValueError("ids must be >= 1 (0 is reserved for background)")
    if ids.size and ids.max() > np.iinfo(np.int32).max:
        raise ValueError("ids must fit in int32")

    order = np.lexsort((ids, frames))  # sort by frame, then id
    frames, ids, x, y = frames[order], ids[order], x[order], y[order]

    counts = np.bincount(frames, minlength=num_frames)
    offsets = np.zeros(num_frames + 1, dtype=np.uint64)
    offsets[1:] = np.cumsum(counts, dtype=np.uint64)

    if tracks is None:
        tracks = build_tracks_table(frames, ids, parents)
    tracks = np.asarray(tracks, dtype=np.int64).reshape(-1, 4)
    tracks = tracks[np.argsort(tracks[:, 0], kind="stable")]

    seq = Sequence(
        width=int(width),
        height=int(height),
        num_frames=int(num_frames),
        offsets=offsets,
        x=np.ascontiguousarray(x),
        y=np.ascontiguousarray(y),
        true_id=ids.astype(np.int32),
        tracks=tracks,
        meta=dict(meta or {}),
    )
    seq.meta.update(
        format_version=FORMAT_VERSION,
        width=seq.width,
        height=seq.height,
        num_frames=seq.num_frames,
        num_dets=seq.num_dets,
        num_tracks=int(tracks.shape[0]),
    )
    _write_files(out_dir, seq)
    return seq


def _write_files(out_dir: str, seq: Sequence) -> None:
    os.makedirs(out_dir, exist_ok=True)

    header = np.zeros(1, dtype=HEADER_DTYPE)
    header["magic"] = MAGIC
    header["version"] = FORMAT_VERSION
    header["num_frames"] = seq.num_frames
    header["width"] = seq.width
    header["height"] = seq.height
    header["reserved"] = 0
    header["num_dets"] = seq.num_dets

    path = os.path.join(out_dir, DETECTIONS_FILE)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(seq.offsets.astype("<u8").tobytes())
        f.write(seq.x.astype("<f4").tobytes())
        f.write(seq.y.astype("<f4").tobytes())
        f.write(seq.true_id.astype("<i4").tobytes())

    with open(os.path.join(out_dir, TRACKS_FILE), "w") as f:
        for lab, b, e, p in seq.tracks:
            f.write(f"{lab} {b} {e} {p}\n")

    with open(os.path.join(out_dir, META_FILE), "w") as f:
        json.dump(seq.meta, f, indent=2, sort_keys=True)
        f.write("\n")


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


class FormatError(Exception):
    pass


def read_sequence(seq_dir: str) -> Sequence:
    """Read a sequence directory. Raises FormatError on structural problems.

    This only checks what is needed to parse the file. Use validate_seq.py
    for the full set of semantic checks.
    """
    path = os.path.join(seq_dir, DETECTIONS_FILE)
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size < HEADER_DTYPE.itemsize:
        raise FormatError(f"{path}: file shorter than the 32-byte header")
    header = raw[: HEADER_DTYPE.itemsize].view(HEADER_DTYPE)[0]
    if header["magic"] != MAGIC:
        raise FormatError(f"{path}: bad magic {header['magic']!r}, expected b'ENKF'")
    if header["version"] != FORMAT_VERSION:
        raise FormatError(
            f"{path}: format version {header['version']}, this tool reads {FORMAT_VERSION}"
        )
    T = int(header["num_frames"])
    D = int(header["num_dets"])
    expected = HEADER_DTYPE.itemsize + 8 * (T + 1) + 12 * D
    if raw.size != expected:
        raise FormatError(
            f"{path}: size is {raw.size} bytes, header implies {expected} "
            f"(T={T}, D={D})"
        )

    pos = HEADER_DTYPE.itemsize

    def take(dtype: str, n: int) -> np.ndarray:
        nonlocal pos
        nbytes = np.dtype(dtype).itemsize * n
        arr = raw[pos : pos + nbytes].view(dtype).copy()
        pos += nbytes
        return arr

    offsets = take("<u8", T + 1)
    x = take("<f4", D)
    y = take("<f4", D)
    true_id = take("<i4", D)

    tracks_path = os.path.join(seq_dir, TRACKS_FILE)
    tracks = np.loadtxt(tracks_path, dtype=np.int64, ndmin=2)
    if tracks.size == 0:
        tracks = np.zeros((0, 4), dtype=np.int64)
    if tracks.shape[1] != 4:
        raise FormatError(f"{tracks_path}: expected 4 columns (L B E P)")

    meta_path = os.path.join(seq_dir, META_FILE)
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

    return Sequence(
        width=int(header["width"]),
        height=int(header["height"]),
        num_frames=T,
        offsets=offsets,
        x=x,
        y=y,
        true_id=true_id,
        tracks=tracks,
        meta=meta,
    )


# --------------------------------------------------------------------------
# Checksum (must match enkf::checksum in seq_loader.hpp)
# --------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1


def _weighted_sum(a: np.ndarray) -> int:
    a = a.astype(np.uint64)
    w = np.arange(1, a.size + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return int(np.sum(a * w, dtype=np.uint64))


def checksum(seq: Sequence) -> int:
    h = 0
    for arr in (
        seq.offsets.astype(np.uint64),
        seq.x.astype("<f4").view("<u4"),
        seq.y.astype("<f4").view("<u4"),
        seq.true_id.astype("<i4").view("<u4"),
    ):
        h = (h * 1000003 + _weighted_sum(arr)) & _MASK64
    return h
