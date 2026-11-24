# EnKF cell tracking: CPU vs. GPU

ECE 379K final project. We track cells with Ensemble Kalman Filters, first on
a multithreaded CPU, then on the GPU, and measure where and why the GPU wins.
To keep the focus on parallel programming instead of computer vision, we
start from known cell positions (synthetic, or annotated by the Cell Tracking
Challenge), simulate a noisy detector, and grade the tracker against the
truth.

## How the pieces fit together

```
 STAGE 1: ground truth          STAGE 2: fake detector       STAGE 3: tracker           STAGE 4: results
 (Python, run once)             (C++/CUDA, every frame)      (C++/CUDA, every frame)
 ─────────────────────          ───────────────────────      ───────────────────────    ────────────────
 generate_synthetic.py ─┐                                    predict (EnKF forecast)    grading: error,
 ctc_to_seq.py ─────────┼─> data/<seq>/ ─> load ─> noise,  ─> match points to tracks ─>  ID switches
 isbi_to_seq.py ────────┘                          dropout,     update (EnKF analysis)   timing sweeps
                                                   shuffle      start/end tracks          GUI demo
                                                      │                                       ▲
                                                      └──── hidden truth (grading only) ──────┘

 enkf_data/python               enkf_data/cpp                engine/                    bench/, gui/
```

The tracker only ever receives noisy, shuffled, unlabeled points. The
labels travel separately and are used only to score the tracker.

## Where things live

| Folder | What's in it | Status |
|---|---|---|
| `enkf_data/` | Stages 1 and 2: data generators and converters, the file format, the C++ loader and the fake detector. Has its own [README](enkf_data/README.md). | Done and tested |
| `engine/` | Stage 3: the tracker. CPU and hybrid CUDA filters, the shared `Tracker` interface, grading, and `run_tracker`. See the [engine README](engine/README.md). | CPU and optional CUDA build |
| `gui/` | The live demo (`enkf_gui`): plays sequences with the tracker running live, video, trails, sliders, timing. Has its own [README](gui/README.md). | Done; logic tested, window needs a first build on your machine |
| `bench/` | Filter-only benchmark, Lonestar6 Slurm job, profiling commands and experiment design. See the [benchmark README](bench/README.md). | Ready for measurements |
| `scripts/` | Project-wide helpers: `make_datasets.py` rebuilds everything in `data/`; `run_tests.py` runs every test. | Done |
| `docs/` | Proposal, planning documents, design notes, final report. | Ongoing |
| `data/` | Generated and downloaded data. **Not committed.** Rebuild with `scripts/make_datasets.py`. | Local only |
| `build/` | Compiled programs. **Not committed.** | Local only |
| `figures/` | Plots and screenshots. Commit only the ones used in the report. | Local mostly |

## Quick start (new teammate)

```bash
# 1. Python dependencies
pip install -r enkf_data/requirements.txt

# 2. Run every test (should end with "ALL TESTS PASSED")
python scripts/run_tests.py

# 3. Build the datasets into data/
python scripts/make_datasets.py
#    For real data, first download Fluo-N2DL-HeLa from the Cell Tracking
#    Challenge website and unzip it into data/raw/ (see below).

# 4. Build the C++ code
cmake -S . -B build && cmake --build build

# 5. Track something, headless
./build/bin/run_tracker data/syn_small --threads 8

# 6. The live demo (Windows/macOS build it by default; Linux: -DENKF_BUILD_GUI=ON)
./build/bin/enkf_gui data/hela01
```

## Reading order for new teammates

1. **This file** for the big picture.
2. **[enkf_data/README.md](enkf_data/README.md)**: how data is made, the file
   format, and the fake detector (noise, dropout, shuffling).
3. **[engine/README.md](engine/README.md)**: the CPU and hybrid trackers, how
   to run them, and how to read their output.
4. **[gui/README.md](gui/README.md)**: running the live demo and what each
   control does.
5. **[bench/README.md](bench/README.md)** when you work on the benchmarks.

The format contract is in [enkf_data/FORMAT.md](enkf_data/FORMAT.md). You only
need it if you change how data is stored.

For headless CPU and GPU measurements, start with `build/bin/bench_filter
--tracks 10000 --threads 8`. It generates its own moving-cell observations.
See the [benchmark guide](bench/README.md) for the A100 build and TACC sweep.

## Datasets

`scripts/make_datasets.py` builds these. Each one exists for a specific
experiment:

| Sequence | Made from | Used for |
|---|---|---|
| `syn_small` | generator, coordinated-turn motion | day-to-day development |
| `syn_cv` | generator, constant-velocity motion, cells exit at edges | checking the EnKF against an exact Kalman filter |
| `syn_mitosis` | generator with births, deaths, divisions | track start/end and mitosis handling |
| `hela01` | CTC Fluo-N2DL-HeLa, sequence 01 (92 frames) | real-cell results and the demo |
| `hela02` | CTC Fluo-N2DL-HeLa, sequence 02 (92 frames) | a second real field of view |
| `sweep_<M>` | generator, M = 100 to 100k (`--sweep`) | the CPU/GPU scaling plot |

Raw downloads go in `data/raw/`, unzipped as-is, e.g.
`data/raw/Fluo-N2DL-HeLa/01_GT/TRA/`. The CTC terms don't allow
redistributing their data, which is one reason `data/` is never committed.

## Team rules

- **One copy of each file.** Shared code lives in exactly one place. Include
  `enkf_data` headers as `#include <enkf/...>` through CMake rather than
  copying them into your folder.
- **Never commit `data/` or `build/`.** `.gitignore` already excludes them.
- **The tracker never sees labels.** Tracker functions take
  `enkf::Measurements`; only grading code takes `enkf::MeasurementTruth`.
- **Changing the data format** means changing `enkf_data/FORMAT.md`,
  `enkf_data/python/seqio.py` and `enkf_data/cpp/include/enkf/seq_loader.hpp`
  in the same commit, then running the tests.
- **Time the tracker, not the scaffolding.** Detector and file-loading time
  stay out of benchmark numbers.

## Ownership

| Area | Owner |
|---|---|
| Data pipeline (`enkf_data/`) | |
| CPU engine | |
| GPU engine | |
| GUI | |
| Benchmarks and report | |
