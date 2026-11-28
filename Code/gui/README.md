# gui/: the live demo

`enkf_gui` plays a sequence and runs the tracker live, frame by frame,
drawing each cell's trail as the filter produces it, over the real
microscope video for CTC data. It uses the same tracker backends as
`run_tracker`. Use the headless benchmark for report timings.

```
gui/
  src/main.cpp              the window: controls and drawing (Dear ImGui + GLFW + OpenGL)
  include/enkf/gui/demo.hpp all the demo logic: playback, settings, trails, stats
  tests/test_demo.cpp       tests for demo.hpp (no window needed)
  export_frames.py          CTC microscope frames -> frames.bin for the GUI
  preview_tracks.py         offline GIF of a run (still handy for the report)
  CMakeLists.txt            downloads Dear ImGui and GLFW on first configure
```

## Build and run

From `Code/`, build and test the CPU-only demo in a separate directory.
The first configure downloads Dear ImGui and GLFW.

```bash
cmake --preset cpu-native -B build-demo-cpu -DENKF_BUILD_GUI=ON
cmake --build build-demo-cpu --config Release --target test_demo enkf_gui -j
./build-demo-cpu/bin/test_demo
./build-demo-cpu/bin/enkf_gui data/syn_small
```

On Windows with Visual Studio, the executable lands in `build-demo-cpu/bin/Release/`.
The GUI builds by default on Windows and macOS. On Linux, add
`-DENKF_BUILD_GUI=ON` and install the X11/OpenGL development packages first
(Ubuntu: `sudo apt install libx11-dev libxrandr-dev libxinerama-dev
libxcursor-dev libxi-dev libgl-dev`). Lonestar6 doesn't need the GUI.

On a machine with a supported NVIDIA GPU, CUDA toolkit, and CMake 3.24 or
later, you can build a second demo with the CUDA warp filter available.

```bash
cmake --preset cpu-native -B build-demo-cuda -DENKF_BUILD_GUI=ON \
    -DENKF_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-demo-cuda --config Release --target test_demo enkf_gui -j
./build-demo-cuda/bin/test_demo
./build-demo-cuda/bin/enkf_gui data/syn_small
```

The demo starts on CPU. In **Performance → backend**, choose **CUDA warp
filter (hybrid)** while using EnKF with up to 128 members. CUDA runs the
filter and the CPU matches and manages tracks. A backend change pauses
playback and replays from frame 0 to the displayed frame using the current
settings, so it may take a moment on a large scene. Press **Play** to resume.
The menu disables the CUDA choice when CUDA is unavailable or the current
filter settings are incompatible. The exact KF uses the CPU.

**Video for CTC data:** the GUI draws the microscope frames from
`frames.bin` inside the sequence folder. `make_datasets.py` creates it
automatically. For a sequence you already have (like the `hela01` you
copied over), run once:

```bash
python gui/export_frames.py data/hela01
```

If the raw frames aren't where `meta.json` says, the script also looks in
`data/raw/<dataset>/<sequence>`, or you can pass `--raw-dir`. Synthetic
sequences have no video and draw on a dark background.

## Using it

The window is the cell view on the left and controls on the right.

| Control | What it does | When it takes effect |
|---|---|---|
| Play / Step / Restart, frame slider | playback; dragging the slider replays the tracker up to that frame | immediately |
| playback fps, as fast as possible | how fast frames advance (the tracker's own time is shown separately) | immediately |
| noise sigma, dropout | the detector's injected noise and missed detections | next frame |
| assumed sigma (R), accel std / turn noise (Q), gate | what the filter assumes; uncheck "R follows noise sigma" to set R wrong on purpose | next frame, tracks kept |
| recovery gate, max misses | second chance for tracks that lost their cell (0 = off), and how long tracks coast without a measurement | next frame, tracks kept |
| Use real-cell settings | CV model with Q fitted to the open sequence's annotated tracks; applied automatically when a CTC sequence opens | rebuilds if the model changes |
| CPU threads | OpenMP thread count; watch the timing change live | next frame, tracks kept |
| backend | CPU tracker or CUDA warp filter with CPU matching | pauses and replays to the current frame |
| filter, motion model, ensemble size | which filter runs | rebuilds the tracker and replays to the current frame |
| load multiplier N | runs N×N copies of the sequence; the view shows one copy | rebuilds and replays |
| Display | video, trails (length, fade, or "keep trails" so they never disappear), measurements, truth, tentative tracks | immediately |

In the view:

- **Left-click a cell** to select its track. The track's ensemble members
  appear as a dot cloud with a 2σ ellipse. Raise the noise slider and watch
  the cloud grow.
- **Scroll** to zoom, **right-drag** to pan.
- **Keys:** Space play/pause, Right arrow step, R restart, F fit view.

What you're looking at:

- **Colored dots and trails** are the filter's estimates, one color per
  track. By default a trail shows the last "trail length" frames (optionally
  fading). Tick **keep trails (don't disappear)** to keep every track's
  whole path for the run instead. Tracks that ended stay on screen, dimmed,
  unless you untick "show ended tracks".
- **A color jumping from one cell to another**, or a path that changes color
  partway, is where the tracker swapped two cells or lost a cell and started
  a new track. These breaks are easiest to see with "keep trails" on.
- **White crosses** are the detector's noisy, unlabeled points: the only
  thing the tracker sees.
- **Grey dots** (optional, "truth") are the true positions.

The Stats panel shows the tracker's time per stage (averaged over the last
30 frames) with a history plot, how many cells and tracks are being
processed, and accuracy since the last restart (raw vs. filtered error, ID
switches, coverage).

## Demo script ideas

1. **HeLa at normal speed** with video and trails on: the tracks follow real
   nuclei.
2. **Turn up noise sigma.** The white crosses scatter, but the trails stay
   smooth. Then click a cell and show its ensemble cloud growing.
3. **Uncheck "R follows noise sigma"** and set R much too small. Tracks get
   jittery and start losing cells, which shows why tuning matters.
4. **Raise the load multiplier** and slide CPU threads from 1 to max. The
   timing plot shows the multithreaded speedup, and where it flattens out
   (matching is partly serial).
5. **On a CUDA-capable demo machine, switch the backend** at the same scene,
   load multiplier and ensemble size. Resume playback and use the stage
   timings to point out which work moved to CUDA.

## Real cells vs. synthetic settings

When a CTC sequence opens, the GUI switches to settings fitted to it: the
constant-velocity model, with the motion noise estimated from that
sequence's annotated tracks. The defaults are tuned for the synthetic
generator, and on real cells they lose tracks: a cell changes direction,
the prediction drifts, and a new track starts on a cell that never left.

The Stats panel's **tracks started / cells appeared** line measures exactly
that. Tracks started should be close to the number of cells that really
appeared (entering the view, or daughters after a division); a much larger
number means cells are being lost and picked up again. To see the
difference live, set the recovery gate to 0 and the model back to CT.

Cell divisions: the parent track usually follows one daughter (keeping its
color), and the other daughter gets a new track with a new color.

## CPU threads: why more threads can be slower

The thread slider changes the OpenMP thread count live. OpenMP keeps a pool
of threads and reuses it, so moving the slider doesn't create threads every
frame. Every frame, though, the tracker splits its work across the pool five
times (predict, match, update, new tracks, output), and each split costs
time to wake the threads and wait for all of them to finish. That cost is
roughly fixed: it doesn't shrink when there's less work.

With one HeLa sequence (about 70 cells), the actual work is a fraction of a
millisecond, so that fixed cost dominates and more threads make "total"
*go up*. Between frames the GUI also idles while it waits for the next
playback tick, so the threads go to sleep and have to be woken each frame.
"As fast as possible" playback keeps them busy and makes the timing more
representative.

To see the speedup, give the threads enough work: raise the **load
multiplier** (for example to 8, which processes 64 copies, about 4,500
cells), then move the thread slider from 1 upward. Total time should then
drop as threads are added, and level off at high counts because part of
matching is serial. Where the curve turns is a good result for the report:
the smallest problem size at which more threads pay off, the CPU-side
counterpart of the CPU/GPU crossover.

"Total" is the tracker's own time per frame (predict + match + update +
manage), which is what you're characterizing. It excludes the detector,
grading and drawing.

## Where the dataset list comes from

Nothing is hardcoded. At startup the GUI scans the `data/` folder and lists
every subfolder that contains a `detections.bin`, which is every sequence
the Python tools produced (`Demo::list_sequences()` in `demo.hpp`). Make a
new sequence while the GUI is open, click **Rescan data folder**, and it
appears in the dropdown. Sequences with a `frames.bin` play over the
microscope video; the others draw on a dark background.

The only fixed list is in `scripts/make_datasets.py`, which decides what
gets *built*. The GUI shows whatever is in `data/`, however it got there.

## What's computed live, and by whom

Everything you see is computed live, frame by frame, while the demo plays.
Only the inputs are precomputed:

| Precomputed once (files in `data/`) | Computed live every frame (in the GUI process) |
|---|---|
| true cell positions (`detections.bin`) | noisy, shuffled points from the detector (`CpuDetector`) |
| microscope video (`frames.bin`) | the tracker: predict, match, and update on the selected CPU or hybrid backend |
| | the accuracy numbers (`Grader`) and trails |

Each time a frame advances, `Demo::step()` runs the detector on that frame's
true positions, hands the noisy points to `tracker->step()`, and the
tracker returns each track's estimated position: the mean of its ensemble.
Those estimates are what gets drawn. `main.cpp` only converts them from
image pixels to screen pixels (`to_screen()`); it doesn't compute anything
about the cells itself. That's why changing a slider like noise sigma or
thread count changes the very next frame. Dragging the frame slider or
changing a rebuild setting replays the tracker from frame 0 to the chosen
frame, because each frame depends on the one before.

## How it's organized

`demo.hpp` holds everything except drawing, and is tested without a window
by `test_demo`: playback, seeking, live vs. rebuild settings, load
multiplier, trails, picking, frames.bin loading. `main.cpp` only reads that
state and draws it, so most bugs can be found and fixed without opening the
GUI.

The optional CUDA build links the GUI to the existing hybrid tracker.
Backend selection is a demo setting and uses the existing replay model
for recursive tracker state.

## preview_tracks.py

Still useful for the report, where a GIF or still image is easier to embed
than a live window:

```bash
build/bin/run_tracker data/hela01 --model cv --accel-std 0.5 --tracks-out hela.csv
python gui/preview_tracks.py data/hela01 --tracks hela.csv --raw --out figures/hela.gif
```
