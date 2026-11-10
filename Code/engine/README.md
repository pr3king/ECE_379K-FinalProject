# engine/: stage 3, the tracker

The tracker turns each frame's noisy, shuffled, unlabeled points (from the
fake detector) into tracks: an id and an estimated position for every cell
it follows. This folder holds the **multithreaded CPU tracker**, the
interface every engine version shares, the grader, and a command-line runner.

```
detector ──Measurements──> Tracker::step() ──> tracker.tracks() ──> GUI (draw) / Grader (score)
```

## What's here

```
engine/
  include/enkf/engine.hpp            include this one header to get everything
  include/enkf/engine/
    config.hpp     TrackerConfig: every setting / slider in one struct
    motion.hpp     CV and CT motion models + random-number helpers   (host + device)
    filters.hpp    per-track EnKF and exact-KF math                  (host + device)
    matcher.hpp    gated, greedy, one-to-one matching with a spatial grid
    tracker.hpp    Tracker interface + the multithreaded CpuTracker
    grader.hpp     accuracy metrics (the only user of the hidden truth)
  apps/run_tracker.cpp     headless runner: accuracy + timing + CSV output
  tests/test_tracker.cpp   correctness tests
```

## Build and run

```bash
# With CMake (from the repo root)
cmake -S . -B build && cmake --build build
./build/bin/test_tracker
./build/bin/run_tracker data/syn_small

# Or directly with g++
g++ -std=c++17 -O3 -march=native -fopenmp -I enkf_data/cpp/include -I engine/include \
    engine/apps/run_tracker.cpp -o build/run_tracker
```

`run_tracker` prints something like this:

```
data/syn_small
  tracker   cpu-enkf-ct-M64, 8 thread(s)
  detector  sigma 2 px, dropout 0; filter assumes sigma 2 px
  frames    100, true cells/frame 88.4, confirmed tracks/frame 87.8

  accuracy (Euclidean position error, px)
    raw measurements     2.783
    filter, matched      1.780   (64% of raw)
    filter, all frames   2.006   (includes coasting through misses)
    ID switches          334
    coverage             97.4% of true cells followed

  time per frame (ms; tracker only, excludes detector and grading)
    predict ...   match ...   update ...   manage ...   total ...
```

How to read the accuracy lines:

- **filter, matched / raw measurements** is the headline accuracy number. 64%
  means the filter removed about a third of the measurement error.
- **ID switches** happen almost entirely where two cells pass within a few
  pixels of each other. Synthetic cells move through each other, so close
  encounters are common; switches fall quickly as σ drops (σ = 0.5 gives
  about a tenth as many).
- **Coverage** can't reach 100%, because new tracks need 3 matches before
  they count as confirmed.

Main flags (the full list is at the top of `apps/run_tracker.cpp`):

| Flag | Meaning |
|---|---|
| `--sigma`, `--dropout` | detector noise and missed detections (the input) |
| `--filter enkf\|kf`, `--model ct\|cv`, `--ensemble M` | which filter |
| `--filter-sigma` | noise the filter *assumes* (R); defaults to `--sigma` |
| `--accel-std`, `--turn-noise` | process noise the filter assumes (Q) |
| `--recover-gate G`, `--max-misses N` | recovery pass for lost tracks (0 = off), and how long tracks coast |
| `--fit-motion` | estimate Q from the sequence's annotated tracks (use with `--model cv` on real cells) |
| `--threads T` | OpenMP threads |
| `--oracle` | match by true identity (test mode) |
| `--tile K` | K×K copies of the sequence (load multiplier) |
| `--csv FILE` | append a result row for `bench/` |
| `--tracks-out`, `--meas-out` | dump tracks and measurements for `gui/preview_tracks.py` |

## How a frame is processed

| Stage | What happens | Parallelism |
|---|---|---|
| predict | each track's ensemble moves forward one frame | parallel over tracks |
| match | gated candidates from a spatial grid, greedy one-to-one assignment with confirmed tracks first, then a recovery pass (below) | candidate search parallel; sort and assignment serial |
| update | matched tracks are corrected toward their point (stochastic EnKF, perturbed observations) | parallel over tracks |
| manage | hits and misses, confirm and delete, start new tracks from unmatched points | bookkeeping serial; new-track setup parallel |

The serial part of matching is where Amdahl's law will show up in your
thread-scaling plots.

Track life cycle: an unmatched point starts a **tentative** track. Three
matches make it **confirmed**. Tentative tracks die on their first miss;
confirmed tracks coast (predict only) for up to 5 misses before deletion.
That's how dropped detections are survived.

**Recovery pass.** When a cell turns or speeds up more than the motion model
expects, its predicted position lands outside the normal gate. Without help,
the unclaimed measurement starts a new track, which then keeps getting the
cell's measurements while the original track coasts away and is deleted:
the cell "loses" its track for no visible reason. So before any unclaimed
measurement starts a new track, confirmed tracks that found nothing get a
second look with a much wider gate (`recover_gate`, default 30, vs. 9.21).
On erratic synthetic motion this cut tracks lost and restarted from 87 to 1.
The trade-off is a few more identity swaps when two cells nearly touch.

## What the tests prove

`test_tracker` passes all of these:

1. **The EnKF is correct.** With oracle matching on linear data, its mean
   converges to the exact Kalman filter as the ensemble grows: 1.35, 0.37,
   0.17, 0.08 px for M = 8, 32, 128, 512.
2. **The filter beats the raw measurements**, with both motion models and
   with real matching.
3. **The grid matcher is exact.** It gives identical assignments to a brute
   force search.
4. **Results are bit-identical for any thread count.** Every random number is
   keyed on (seed, frame, track, member), never on which thread ran it. This
   is the strongest check that the multithreading is race-free.
5. **Tracks coast through 30% dropout.**
6. **The track life cycle behaves as specified:** confirmation timing and
   deletion after misses.
7. **No ID switches** when cells never come close.
8. **The recovery pass keeps tracks** on cells that move unexpectedly (96
   lost tracks down to 2), and fitting Q fixes even much wilder motion (84
   down to 1).
9. **The motion fit recovers the true noise level** of simulated data to
   within 1%.

## Performance notes

Measured on one core of the machine these files were written on: 100k
tracks with a 64-member CT ensemble take about 0.8 s per frame. About 40%
goes to predict and 40% to update, both dominated by random-number
generation, plus about 3% for matching. Predict and update are
embarrassingly parallel, so expect them to scale close to linearly with
cores on Lonestar6. Measure that with `--threads` and `--csv`; the serial
matching step will limit the speedup at high thread counts.

## Settings for real cells

The defaults match the synthetic generator, so the filter's model equals
the data's true motion. Real cells don't follow those equations: they change
speed and direction often. With the synthetic defaults, the filter trusts its
velocity too much, its predictions drift off the cell, and tracks get lost
and restarted. The estimates can even end up worse than the raw measurements.

Use the constant-velocity model with Q fitted to the data (`fit.hpp`): it
estimates the motion noise from the sequence's annotated tracks.

```bash
./build/bin/run_tracker data/hela01 --model cv --fit-motion
```

The GUI does this automatically for CTC data. Check the "tracks started"
line: with good settings it's close to the number of cells that actually
appeared (cells entering the view, and daughters of divisions).

Comparing the defaults, fitted Q, and fitted Q without the recovery pass
(`--recover-gate 0`) on HeLa makes a good "tuning matters" figure for the
report.

## For the GPU port

These pieces are written to be reused, not rewritten:

- **`motion.hpp` and `filters.hpp`** are `ENKF_HD` (host + device). Kernels
  can call `enkf_forecast`, `enkf_position_stats`, `enkf_analysis` and
  `enkf_init` directly. The ensemble layout is a parameter (`EnsLayout`), so
  the GPU can interleave tracks for coalesced loads without changing the
  math.
- **The `Tracker` interface** is what the GUI and `run_tracker` use. A
  `GpuTracker` that implements it drops in without touching either. Add a
  `make_gpu_tracker()` next to `make_cpu_tracker()`.
- **Slot-based storage**, with a free list and an active flag per slot, is
  the CPU equivalent of the fixed-capacity arrays and active mask planned for
  the GPU.
- **Determinism carries over.** Because random numbers are keyed the same
  way, the GPU's predict and update produce the same ensemble members as the
  CPU, up to floating-point rounding. Comparing CPU and GPU track outputs is
  a strong correctness check.
- **Hybrid version:** predict and update move to the GPU and matching stays
  on the CPU. After predict, copy back each track's predicted position and
  innovation covariance (the `MatchTrack` fields), run `GatedMatcher` on the
  CPU, then send one measurement slot per track for the update.

## For the GUI

The GUI runs the same loop as `run_tracker`, adding drawing after each
`step()`. It uses these hooks:

- `tracker->tracks()` gives every active track's uid, status and estimated
  position. Color by uid, keep the last K positions per uid for trails, and
  draw confirmed tracks.
- `tracker->members(slot, xs, ys)` gives a track's ensemble members for the
  click-to-show-cloud view.
- Sliders map onto `TrackerConfig` and `DetectorConfig` fields. Detector
  settings can change on any frame. `update_live_settings()` applies R, Q,
  gate, track thresholds and thread count without losing tracks; filter
  type, model and ensemble size need a new tracker (`needs_rebuild()` tells
  you which).

The GUI (`gui/`) is built this way; see its README.
