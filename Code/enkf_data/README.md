# enkf_data: coordinate data for the EnKF cell-tracking engine

This directory holds the first two stages of the project:

1. **Ground truth.** Python tools turn every data source (synthetic tracks,
   Cell Tracking Challenge annotations, ISBI particle tracks) into one file
   format, which the C++/CUDA engine reads through a single header-only
   loader.
2. **The fake detector.** A C++/CUDA header turns that ground truth into what
   the tracker is allowed to see each frame: noisy, incomplete, shuffled,
   unlabeled points. The labels go to a separate struct used only for grading.

The filters (EnKF, matching) come right after stage 2 and live in your engine.

```
                         ┌──────────────────────── Python, offline ────────────────────────┐
  your parameters ──────>│ generate_synthetic.py ─┐                                        │
  CTC TRA masks ────────>│ ctc_to_seq.py ─────────┼─> sequence dir ─> validate_seq.py      │
  ISBI XML ─────────────>│ isbi_to_seq.py ────────┘        │                plot_seq.py    │
                         └─────────────────────────────────┼───────────────────────────────┘
                                                           │  detections.bin, tracks.txt, meta.json
                         ┌──────────────────────── C++ / CUDA ─────────────────────────────┐
                         │ seq_loader.hpp ─> (tile_sequence) ─> detector.hpp /             │
                         │                                      detector_gpu.cuh           │
                         │      noisy, shuffled points ─> tracker (EnKF + matching) ─┐     │
                         │      hidden truth link ──────────────────────> grading <──┘     │
                         └─────────────────────────────────────────────────────────────────┘
```

The split is deliberate. Generating and converting data happens once, isn't
timed, and is much easier in Python (TIFF masks, XML, NumPy). The engine only
ever calls `enkf::load_sequence()`, so the code you benchmark is identical no
matter which dataset is loaded.

## Contents

```
enkf_data/
  README.md                  this file
  FORMAT.md                  the format contract (read this before changing anything)
  requirements.txt
  python/
    seqio.py                 shared reader/writer; every tool goes through it
    generate_synthetic.py    synthetic ground-truth tracks
    ctc_to_seq.py            Cell Tracking Challenge TRA masks -> sequence
    isbi_to_seq.py           ISBI 2012 particle tracking XML -> sequence
    validate_seq.py          checks any sequence, prints stats and a checksum
    plot_seq.py              draws tracks to a PNG, optionally over the raw image
  cpp/
    CMakeLists.txt
    include/enkf/seq_loader.hpp     header-only loader (C++17)
    include/enkf/detector.hpp       fake detector, CPU + shared CPU/GPU code
    include/enkf/detector_gpu.cuh   fake detector, GPU (CUDA 11+)
    tools/seq_info.cpp              prints what the engine sees + the checksum
    tools/detector_demo.cpp         shows the detector's output next to the truth
    tests/test_detector.cpp         CPU detector tests
    tests/test_detector_gpu.cu      GPU vs CPU agreement test (run on a GPU node)
  tests/
    run_tests.py             end-to-end tests, no downloads needed
```

## Setup

```bash
pip install -r requirements.txt     # numpy, tifffile, matplotlib (scipy optional)
python tests/run_tests.py           # should end with "all checks passed"
```

The tests generate synthetic data, render it as a fake CTC dataset and a fake
ISBI file, convert both back, and check the positions survive. They also
compile `seq_info` with g++ and confirm C++ and Python read identical bytes.
If you can run one thing to know the pipeline works, it's this.

Build the C++ tool with CMake or directly:

```bash
cmake -S cpp -B build && cmake --build build          # -> build/seq_info
g++ -std=c++17 -O2 -I cpp/include cpp/tools/seq_info.cpp -o seq_info
```

## Quick start

```bash
cd python

# 1. Make a small synthetic sequence
python generate_synthetic.py --out ../data/syn_small --tracks 120 --frames 100

# 2. Check it (exit status 1 if anything is wrong)
python validate_seq.py ../data/syn_small

# 3. Look at it
python plot_seq.py ../data/syn_small --frame 50 --trail 20 --out syn50.png

# 4. Confirm C++ reads the same thing: the checksum lines must match
../build/seq_info ../data/syn_small
```

## The rules every source follows

The full specification is in [FORMAT.md](FORMAT.md). The parts that matter
most day to day:

- **Files hold ground truth only.** The engine adds measurement noise at
  runtime from the σ slider. Never add measurement noise in a producer, or
  synthetic data ends up noised twice while CTC data is noised once.
- **x is the column, y is the row**, in pixels, origin top left, pixel centers
  at integers. `ctc_to_seq.py` handles this explicitly; the tests catch a
  swap.
- **Units are px and frames, with dt = 1.** Velocities are px/frame.
- **Identity works like CTC.** Positive ids, at most one detection per id per
  frame, daughters get new ids with `P` set to the parent, and leaving the
  image ends a track.
- **Data is sorted by (frame, id)** and stored structure-of-arrays with a
  per-frame offsets array, ready to `cudaMemcpy` once at startup.

## Tools

Every script has a full description and examples in `--help`.

### `generate_synthetic.py`

Produces ground-truth tracks with one of three motion models. Their equations
are written out in the script's docstring and stored in `meta.json`, so the
filter team can copy them into the EnKF forecast step exactly:

| `--model` | Motion | Use it for |
|---|---|---|
| `ct` (default) | coordinated turn: velocity rotates by a slowly varying turn rate ω | the main EnKF results; this is the nonlinear model that justifies an ensemble filter |
| `cv` | constant velocity with random acceleration | the Kalman-filter oracle test (the EnKF should converge to the KF as N grows) |
| `brownian` | random walk | ISBI-style vesicle motion |

Image size defaults to `sqrt(tracks) * --spacing` on each side, so **density
stays constant as you change `--tracks`**. Keep it that way for scaling
sweeps; if the image size were fixed, density would grow with the track
count and matching failures would contaminate your timing results.

Common recipes:

```bash
# Scaling sweep for the CPU/GPU crossover plot: fixed track count, no events
for M in 100 300 1000 3000 10000 30000 100000; do
  python generate_synthetic.py --out ../data/sweep_$M --tracks $M --frames 200 \
      --boundary reflect --seed 1
done

# KF oracle test data
python generate_synthetic.py --out ../data/syn_cv --model cv --boundary reflect

# CTC-like population (births, deaths, mitosis, cells leaving the image)
python generate_synthetic.py --out ../data/syn_mitosis --tracks 150 \
    --division-rate 0.005 --birth-rate 0.3 --death-rate 0.001
```

The 100k-track, 200-frame sequence (20M detections, 240 MB) takes about 5
seconds to generate.

Process noise in the generator (`--accel-std`, `--turn-noise`) is the *true*
Q. Setting the filter's Q to these values gives a matched filter; setting it
differently is the "model mismatch" experiment from the slider list.

### `ctc_to_seq.py`

Reads `<dataset>/<seq>_GT/TRA/` (the `man_trackNNN.tif` label masks and
`man_track.txt`) and writes a sequence with each label's centroid as its
position.

```bash
# See where the divisions are before picking a window
python ctc_to_seq.py --tra-dir ../data/raw/Fluo-N2DL-HeLa/01_GT/TRA --report-divisions 10

# Convert everything, or only a calmer window (renumbered from frame 0)
python ctc_to_seq.py --tra-dir ../data/raw/Fluo-N2DL-HeLa/01_GT/TRA --out ../data/hela01
python ctc_to_seq.py --tra-dir ../data/raw/Fluo-N2DL-HeLa/01_GT/TRA --out ../data/hela01_w \
    --first 20 --last 59
```

`B` and `E` in the output come from the masks actually read, so the two
files can't disagree; `P` comes from `man_track.txt`. If a parent falls
outside the window you kept, the daughter's `P` becomes 0. Only 2D datasets
are supported; 3D ones are rejected with a clear error.

The CTC terms don't allow redistributing their data. Keep raw and converted
CTC data out of git (add `data/` to `.gitignore`) and commit a short download
script instead. The datasets are on the Cell Tracking Challenge website.

### `isbi_to_seq.py`

Reads one ISBI 2012 Particle Tracking Challenge ground-truth XML file. Each
`<particle>` becomes a track; there are no divisions. The XML has no image
size, so the default is the challenge's 512×512 (override with `--width` and
`--height`). I wrote the parser from the published format description and
tested it on a generated file, so validate and plot the first real file you
convert, ideally over a raw frame (`plot_seq.py --image`), to confirm the
coordinate convention matches.

### `validate_seq.py`

Run it on every sequence before the engine sees it. It checks structure,
ordering, image bounds, the tracks table and parent links, then prints:

- counts, including divisions and tracks with gaps
- detections per frame
- **step size** (how far a cell moves per frame) and **nearest-neighbour
  distance** (how close cells are to each other)
- the checksum

The step and nearest-neighbour numbers decide how hard association is, so
compare them between a CTC sequence and your synthetic data and tune
`--speed` and `--spacing` until they're similar. For calibration, the default
synthetic settings give a median step of about 2 px/frame and a median
nearest-neighbour distance of about 15 px.

### `plot_seq.py`

Draws one frame with trails, or every full trajectory, colored with the same
golden-ratio hue scheme planned for the GUI. With `--raw` on a CTC
conversion, it draws over the original microscope frame (found via
`meta.json`). If the dots sit on the nuclei, the coordinate convention is
right.

## Using the loader in the engine

```cmake
add_subdirectory(enkf_data/cpp enkf_data)
target_link_libraries(your_engine PRIVATE enkf::seq)
```

```cpp
#include <enkf/seq_loader.hpp>

enkf::Sequence seq = enkf::load_sequence(path);          // throws std::runtime_error
if (load_multiplier > 1) seq = enkf::tile_sequence(seq, k, k);

for (uint32_t t = 0; t < seq.num_frames; ++t) {
    enkf::FrameView f = seq.frame(t);                    // f.x, f.y, f.true_id, f.count
    // inject noise, predict, match, update ...
}
```

The header's comment block includes the CUDA upload pattern for the
GPU-resident design. A few things the engine team should know:

- **`tile_sequence(seq, kx, ky)`** is the synthetic load multiplier. It
  places shifted copies side by side, keeping density and motion statistics
  and producing a valid sequence, so the engine needs no special case for it.
- **`seq.max_frame_count()`** gives the largest number of detections in any
  frame. Use it, plus headroom for births, to size the fixed-capacity track
  arrays and the active mask on the GPU.
- **`true_id` is for grading only.** The tracker must not use it for
  matching, except in the oracle-association mode. Use it to compute
  per-track error and ID-switch counts.
- **Tracks can have gaps** (CTC allows them). Treat a missing detection like
  a dropped frame: predict without updating.
- **Noise injection is handled by the fake detector** (next section). Don't
  add noise anywhere else.

## Stage 2: the fake detector

The files hold the answer key. The tracker must never see it. Each frame,
the detector produces what a real detection program would report:

1. **Noise:** Gaussian, `sigma` px per axis. This is the σ slider.
2. **Dropout:** each detection is missed with probability `dropout`.
3. **Shuffle:** the order is randomized every frame. The files store each
   frame sorted by cell id, so without this, "point #5 is cell #5" would
   hand the tracker the identities for free.

The output comes in two structs, and your function signatures should keep
them apart:

| Struct | Contains | Who may read it |
|---|---|---|
| `Measurements` | `x`, `y` | the tracker |
| `MeasurementTruth` | for each measurement, which true detection it came from | grading code only |

```cpp
#include <enkf/detector.hpp>

enkf::DetectorConfig cfg;           // sigma, dropout, seed, shuffle
cfg.sigma = 2.0f; cfg.dropout = 0.05f; cfg.seed = 42;

enkf::CpuDetector det;              // reuses its buffers between frames
enkf::Measurements meas;
enkf::MeasurementTruth truth;
for (uint32_t t = 0; t < seq.num_frames; ++t) {
    det.run(seq, t, cfg, meas, truth);
    tracker.step(meas);                    // x, y only
    grader.score(seq, meas, truth, tracker);
}

// Grading: the true cell behind measurement j
enkf::TruthPoint tp = enkf::truth_of(seq, truth, j);   // tp.true_id, tp.x, tp.y
```

Which engine uses which detector:

- **CPU engine:** `CpuDetector`.
- **Hybrid engine:** also `CpuDetector`, because matching runs on the CPU and
  needs the measurements there. After matching, send the GPU one measurement
  slot per track, already ordered by track index, plus a valid flag. The
  update kernel then needs no searching: thread i updates track i with slot i.
- **GPU-resident engine:** `GpuDetector` from `detector_gpu.cuh`. Its outputs
  (including the measurement count) stay on the device, it never
  synchronizes with the host, and it allocates nothing per frame, so it can
  go in a CUDA Graph.

All three see the same measurements. Every random number comes from
`detector_sample()`, a pure function of (seed, frame, detection index) built
on the Philox4x32-10 generator (verified against the published Random123
test vectors). The same code compiles for the host and for CUDA kernels, so
drops and order match exactly, and positions match bit for bit except for
rare 1-ULP differences from CUDA's `log`/`sin`/`cos`. Don't build with
`-ffast-math` or `--use_fast_math`.

Two properties make the slider experiments cleaner:

- **Changing σ rescales the same noise.** Drops and order stay the same, so
  an RMSE-vs-σ curve compares like with like.
- **Raising dropout only removes more points.** It never brings back a point
  dropped at a lower setting.

**The EnKF needs its own random numbers** for its perturbed observations and
process noise. Use `enkf::philox_draw(seed, frame, index, tag)` with one of
the reserved `kStreamEnkf*` tags in `detector.hpp`, so it never reuses the
detector's numbers. Remember these are separate from the injected noise:
their size comes from the filter's assumed R and Q sliders, not from `cfg.sigma`.

**Keep detector time out of tracker timings.** The detector is scaffolding
that simulates the microscope, not part of the tracker. On one CPU thread it
takes about 8 ms per frame at 60k detections. Either time it separately, or
generate all frames' measurements before starting the timer for benchmark
sweeps. Compiling with `-fopenmp` parallelizes its sampling loop.

To see the detector's output:

```bash
g++ -std=c++17 -O2 -I cpp/include cpp/tools/detector_demo.cpp -o build/detector_demo
./build/detector_demo data/syn_small --sigma 3 --dropout 0.1 --frame 30 --csv meas.csv
python python/plot_seq.py data/syn_small --frame 30 --meas meas.csv --out what_tracker_sees.png
```

The demo prints the first few measurements in the order the tracker receives
them, next to the hidden truth each came from. The plot draws the
measurements as unlabeled white crosses over the colored truth. That picture
is the tracker's problem: work out which cross belongs to which colored
track.

On a GPU node, check the GPU detector before building on it:

```bash
nvcc -std=c++17 -O2 -arch=sm_80 -I cpp/include cpp/tests/test_detector_gpu.cu -o test_detector_gpu
./test_detector_gpu data/sweep_100000
```

## Changing the format

`FORMAT.md`, `python/seqio.py` and `cpp/include/enkf/seq_loader.hpp` describe
the same thing and must change together. Bump the version number in all
three, then run `tests/run_tests.py`; the checksum comparison will fail if
the two sides disagree.
