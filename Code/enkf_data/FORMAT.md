# Sequence format, version 1

This is the contract between everything that **produces** coordinates (the
synthetic generator and the CTC and ISBI converters) and everything that
**consumes** them (the C++ CPU engine, the CUDA engine, the GUI). The engine
has exactly one loader, and every data source writes this format. If you need
to change this file, bump `version` and update `python/seqio.py` and
`cpp/include/enkf/seq_loader.hpp` in the same commit.

A *sequence* is one directory containing three files:

```
my_sequence/
  detections.bin   # ground-truth positions, binary, laid out for the GPU
  tracks.txt       # one line per track: L B E P (CTC man_track.txt format)
  meta.json        # provenance and parameters, for humans and Python
```

## Semantic rules

These rules matter more than the byte layout. Every source must follow them,
and `validate_seq.py` checks them.

1. **Ground truth only.** Files contain true positions. Measurement noise is
   injected by the engine at runtime (σ is a GUI slider). Producers never add
   measurement noise. Process noise (how the cells actually move) is fine; it
   is part of the truth.
2. **Coordinates.** `x` is the column and `y` is the row, in pixels, with the
   origin at the top left of the image. Pixel centers are at integer
   coordinates, so the valid range is `-0.5 <= x < width` and
   `-0.5 <= y < height`. Sub-pixel values are expected.
3. **Time.** Frames are numbered `0 .. num_frames-1` with no missing frame
   indices. `dt = 1` frame. Velocities are in px/frame.
4. **Identity.** `true_id` is a positive integer (0 is reserved for background,
   as in CTC label images). An id appears **at most once per frame** and only
   in frames within its `[B, E]` range from `tracks.txt`. Gaps inside `[B, E]`
   are legal (CTC allows them) and the engine must tolerate them.
5. **Divisions.** A daughter is a new track whose `P` is the parent's label.
   The parent's `E` is strictly less than the daughter's `B`.
6. **Leaving the field of view** ends a track. A cell that comes back gets a
   new id.
7. **2D only.**

## `detections.bin`

All values are little-endian. The header is 32 bytes, followed by four arrays
with no padding between them.

| Offset | Type      | Name         | Notes                                   |
|-------:|-----------|--------------|-----------------------------------------|
| 0      | char[4]   | `magic`      | ASCII `ENKF`                            |
| 4      | uint32    | `version`    | `1`                                     |
| 8      | uint32    | `num_frames` | `T`                                     |
| 12     | uint32    | `width`      | image width in pixels                   |
| 16     | uint32    | `height`     | image height in pixels                  |
| 20     | uint32    | `reserved`   | `0`; keeps `num_dets` 8-byte aligned    |
| 24     | uint64    | `num_dets`   | `D`, total detections in all frames     |

Then:

```
uint64  offsets[T + 1]   // frame t occupies indices [offsets[t], offsets[t+1])
float32 x[D]
float32 y[D]
int32   true_id[D]
```

The arrays are **structure-of-arrays** and sorted by `(frame, true_id)`. So
within a frame, ids are strictly increasing. Sorting by id makes oracle
association a binary search and makes outputs deterministic.

The total file size is `32 + 8*(T+1) + 12*D` bytes.

Why this layout:

* SoA is what AVX code (8 floats per register) and coalesced CUDA loads want.
  `x`, `y` and `true_id` can each go to the device with one `cudaMemcpy`.
* The `offsets` array lets you upload the whole sequence once at startup.
  A kernel for frame `t` reads `offsets[t]` and `offsets[t+1]` and needs
  nothing else from the host.

## `tracks.txt`

Plain text, one track per line, four space-separated integers. This is exactly
the Cell Tracking Challenge `man_track.txt` format:

```
L B E P
```

* `L`: label (= `true_id` in `detections.bin`)
* `B`: first frame the track appears in
* `E`: last frame the track appears in
* `P`: parent label, or `0` if the track has no parent in this sequence

Lines are sorted by `L`. Every `true_id` in `detections.bin` has a line here,
and every line has at least one detection.

## `meta.json`

A JSON object. The engine does not need it (the binary header has everything
the engine needs), but Python tools and humans use it to reproduce results.

Required keys:

```json
{
  "format_version": 1,
  "source": "synthetic | ctc | isbi",
  "width": 512,
  "height": 512,
  "num_frames": 100
}
```

Each producer adds its own provenance: the generator writes its full
parameter set, seed and command line; the CTC converter writes the dataset
name, the sequence number and the frame window it kept. Extra keys are
allowed and ignored by tools that don't know them.

## Checksum

Both `validate_seq.py` and the C++ `seq_info` tool print the same 64-bit
checksum, so you can confirm that both sides read identical data. Arithmetic
is modulo 2^64:

```
h = 0
for each array A in (offsets as uint64,
                     bits of x as uint32,
                     bits of y as uint32,
                     bits of true_id as uint32):
    h = h * 1000003 + sum over i of (i + 1) * A[i]
```

`bits of x` means the raw IEEE-754 bit pattern of each float, not its value,
so the checksum is exact and doesn't depend on summation order.
