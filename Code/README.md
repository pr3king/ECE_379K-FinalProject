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
| `gui/` | The live demo (`enkf_gui`): plays sequences with the tracker running live, video, trails, sliders, timing. Has its own [README](gui/README.md). | CPU and optional CUDA hybrid backend |
| `bench/` | Filter-only benchmark, Lonestar6 Slurm job, profiling commands and experiment design. See the [benchmark README](bench/README.md). | Ready for measurements |
| `scripts/` | Project-wide helpers: `make_datasets.py` rebuilds everything in `data/`; `run_tests.py` runs every test. | Done |
| `docs/` | Proposal, planning documents, design notes, final report. | Ongoing |
| `data/` | Generated and downloaded data. **Not committed.** Rebuild with `scripts/make_datasets.py`. | Local only |
| `build/` | Compiled programs. **Not committed.** | Local only |
| `figures/` | Plots and screenshots. Commit only the ones used in the report. | Local mostly |

## Build and run the live demo

Run the commands from `Code/`, the directory containing `CMakeLists.txt`.
Use a C++17 compiler, Git, and CMake 3.21 or newer for the CPU preset.
CMake fetches GLFW and Dear ImGui on the first GUI configure. OpenMP
enables the CPU thread slider to use multiple threads.

On Ubuntu, including WSL, install the compiler and X11/OpenGL development
packages. WSL needs [WSL 2 with GUI support](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps) to open the window.

```bash
sudo apt install build-essential cmake git libgl-dev xorg-dev python3-venv
```

On native Windows, use Visual Studio with the **Desktop development with C++**
workload. With the Visual Studio generator, the Release executables are in
`build-demo-cpu/bin/Release/` or `build-demo-cuda/bin/Release/` and have an
`.exe` extension. For example, the CPU demo launch command in PowerShell is
`.\build-demo-cpu\bin\Release\enkf_gui.exe data/syn_small`.

### Prepare a demo sequence

Both builds use the same data. If `data/syn_small/` already contains a
prepared sequence, skip this step. Otherwise generate it with Python 3.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r enkf_data/requirements.txt
python scripts/make_datasets.py --only syn_small
```

In Windows PowerShell, create the environment with `py -3 -m venv .venv`
and use `.\.venv\Scripts\python.exe` in place of `python` in the examples.
For the microscope video, follow the [HeLa setup below](#hela-video-demo).

### CPU demo

```bash
cmake --preset cpu-native -B build-demo-cpu -DENKF_BUILD_GUI=ON
cmake --build build-demo-cpu --config Release --target enkf_gui test_demo run_tracker --parallel 4
./build-demo-cpu/bin/test_demo
./build-demo-cpu/bin/enkf_gui data/syn_small
```

Press **Play** to start tracking. The CPU preset disables the GUI by default,
so pass `-DENKF_BUILD_GUI=ON` even on Windows and macOS.

### GPU demo

Use a supported NVIDIA GPU, a driver, the CUDA Toolkit (`nvcc`), and
CMake 3.24 or newer for `CMAKE_CUDA_ARCHITECTURES=native`. Check that
`nvidia-smi` sees the GPU and `nvcc --version` works in the build shell.
On WSL 2, install the NVIDIA driver on Windows and the Linux CUDA Toolkit
inside WSL. [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/)

```bash
cmake --preset cpu-native -B build-demo-cuda -DENKF_BUILD_GUI=ON -DENKF_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-demo-cuda --config Release --target enkf_gui test_demo test_hybrid_tracker run_tracker --parallel 4
./build-demo-cuda/bin/test_hybrid_tracker
./build-demo-cuda/bin/enkf_gui data/syn_small
```

The CUDA-enabled window also starts on CPU. Choose **Performance → backend →
CUDA warp filter (hybrid)** with **Filter → filter** set to **EnKF** and the
ensemble size at **128 or fewer**. Then press **Play**. Changing the backend
pauses playback and replays to the current frame. The GPU runs the EnKF
forecast and update, and the CPU handles matching and track management.

To compare the backends live, keep the scene, ensemble size, CPU thread
count, and load multiplier the same. Use **Playback → as fast as possible**
and compare the predict, update, and total tracker times in **Stats**. Raise
the **load multiplier (N x N)** under **Performance** to compare at a larger
track count.

### HeLa video demo

Download the **Fluo-N2DL-HeLa training dataset** and extract it so the raw
frames are in `data/raw/Fluo-N2DL-HeLa/01/` and the annotations are in
`data/raw/Fluo-N2DL-HeLa/01_GT/TRA/`. [Cell Tracking Challenge datasets](https://celltrackingchallenge.net/2d-datasets/)

```bash
python scripts/make_datasets.py --only hela01
./build-demo-cpu/bin/enkf_gui data/hela01
```

Use `build-demo-cuda` in the launch command for the CUDA-enabled demo.
The dataset script exports `data/hela01/frames.bin` for the microscope
background. If `hela01` already exists but the video is missing, run
`python gui/export_frames.py data/hela01` with the raw frames available.

### Run without a window

Use `run_tracker` for a headless comparison. `--synthetic` generates the
scene in memory, so these runs need no prepared data or Python packages.

```bash
./build-demo-cpu/bin/run_tracker --synthetic 10000 --backend cpu --threads 8
./build-demo-cuda/bin/run_tracker --synthetic 10000 --backend hybrid-warp --threads 8
```

On Lonestar6 or another headless system, build `run_tracker` and `bench_filter`
with the GUI disabled. The [benchmark guide](bench/README.md) has the CPU and
A100 build commands and the TACC sweep. For the project-wide CPU test suite,
run `python scripts/run_tests.py` after installing the Python dependencies.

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
