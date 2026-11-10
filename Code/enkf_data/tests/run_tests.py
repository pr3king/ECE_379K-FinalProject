#!/usr/bin/env python3
"""
run_tests.py: end-to-end tests for the data pipeline. No downloads needed.

  python tests/run_tests.py            # from the enkf_data/ directory

What it does
------------
1. Generates a synthetic sequence with births, deaths, divisions and exits on
   a NON-square image (so a swapped x/y can't hide).
2. validate_seq.py must pass on it.
3. Renders it as a fake CTC dataset: one disc per cell in man_trackNNN.tif
   label images, a matching man_track.txt, and raw images. Converts that back
   with ctc_to_seq.py and checks the recovered centroids match the original
   positions. This is the test for the x=column / y=row convention.
4. Writes it as a fake ISBI XML file, converts with isbi_to_seq.py and checks
   positions and track count.
5. Builds seq_info with g++ (if available) and checks its checksum matches
   Python's for every sequence, and that tiling gives a sane result.
6. Builds and runs the fake-detector tests (test_detector.cpp) and
   detector_demo, and plots its output with plot_seq.py --meas.
   (The GPU detector test needs nvcc; run cpp/tests/test_detector_gpu.cu
   on a GPU node.)

Exit status is 0 if everything passes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = os.path.join(ROOT, "python")
sys.path.insert(0, PY)
import seqio  # noqa: E402

FAILED = []


def run(*args, check=True):
    cmd = [sys.executable, *args] if args[0].endswith(".py") else list(args)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"command failed: {' '.join(cmd)}")
    return res


def script(name):
    return os.path.join(PY, name)


def check(cond, msg):
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        FAILED.append(msg)


def py_checksum(seq_dir):
    out = run(script("validate_seq.py"), "--quiet", seq_dir).stdout
    m = re.search(r"checksum (0x[0-9a-f]{16})", out)
    return m.group(1) if m else None


def lookup(seq):
    """{(frame, id): (x, y)} for comparisons."""
    f = seq.frame_index()
    return {
        (int(t), int(i)): (float(x), float(y))
        for t, i, x, y in zip(f, seq.true_id, seq.x, seq.y)
    }


def make_fake_ctc(seq, root, radius=3):
    import tifffile

    tra = os.path.join(root, "Fake-N2DL-Test", "01_GT", "TRA")
    raw = os.path.join(root, "Fake-N2DL-Test", "01")
    os.makedirs(tra)
    os.makedirs(raw)
    rr, cc = np.mgrid[-radius - 1 : radius + 2, -radius - 1 : radius + 2]
    for t in range(seq.num_frames):
        lab = np.zeros((seq.height, seq.width), dtype=np.uint16)
        s = seq.frame_slice(t)
        for x, y, i in zip(seq.x[s], seq.y[s], seq.true_id[s]):
            cx, cy = int(round(float(x))), int(round(float(y)))
            rows, cols = rr + cy, cc + cx
            inside = (cols - x) ** 2 + (rows - y) ** 2 <= radius**2
            ok = inside & (rows >= 0) & (rows < seq.height) & (cols >= 0) & (cols < seq.width)
            lab[rows[ok], cols[ok]] = i
        tifffile.imwrite(os.path.join(tra, f"man_track{t:03d}.tif"), lab)
        tifffile.imwrite(os.path.join(raw, f"t{t:03d}.tif"), (lab > 0).astype(np.uint8) * 200)
    with open(os.path.join(tra, "man_track.txt"), "w") as f:
        for l, b, e, p in seq.tracks:
            f.write(f"{l} {b} {e} {p}\n")
    return tra


def make_fake_isbi(seq, path):
    f = seq.frame_index()
    order = np.lexsort((f, seq.true_id))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<root>",
             '<TrackContestISBI2012 SNR="7" density="low" scenario="TEST">']
    current = None
    for k in order:
        i = int(seq.true_id[k])
        if i != current:
            if current is not None:
                lines.append("</particle>")
            lines.append("<particle>")
            current = i
        lines.append(f'<detection t="{int(f[k])}" x="{float(seq.x[k]):.6f}" '
                     f'y="{float(seq.y[k]):.6f}" z="0"/>')
    lines += ["</particle>", "</TrackContestISBI2012>", "</root>"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main():
    tmp = tempfile.mkdtemp(prefix="enkf_data_test_")
    print(f"working in {tmp}")
    try:
        syn = os.path.join(tmp, "syn")
        print("\n1. synthetic generator")
        run(script("generate_synthetic.py"), "--out", syn, "--tracks", "60", "--frames", "40",
            "--width", "400", "--height", "250", "--division-rate", "0.01",
            "--birth-rate", "0.5", "--death-rate", "0.005", "--seed", "7")
        s = seqio.read_sequence(syn)
        check(s.width == 400 and s.height == 250, "image size is 400x250")
        check(any(p != 0 for p in s.tracks[:, 3]), "sequence contains divisions")
        res = run(script("validate_seq.py"), syn, check=False)
        check(res.returncode == 0, "validate_seq.py passes on synthetic data")

        # Determinism: same seed gives the same checksum.
        syn2 = os.path.join(tmp, "syn2")
        run(script("generate_synthetic.py"), "--out", syn2, "--tracks", "60", "--frames", "40",
            "--width", "400", "--height", "250", "--division-rate", "0.01",
            "--birth-rate", "0.5", "--death-rate", "0.005", "--seed", "7")
        check(py_checksum(syn) == py_checksum(syn2), "same seed reproduces the same data")

        for model in ("cv", "brownian"):
            d = os.path.join(tmp, f"syn_{model}")
            run(script("generate_synthetic.py"), "--out", d, "--model", model,
                "--boundary", "reflect", "--tracks", "50", "--frames", "30")
            s_m = seqio.read_sequence(d)
            check(run(script("validate_seq.py"), "--quiet", d, check=False).returncode == 0
                  and s_m.num_dets == 50 * 30,
                  f"--model {model} --boundary reflect keeps exactly 50 tracks and validates")

        print("\n2. CTC converter (coordinate convention)")
        tra = make_fake_ctc(s, tmp)
        ctc = os.path.join(tmp, "ctc")
        run(script("ctc_to_seq.py"), "--tra-dir", tra, "--out", ctc)
        c = seqio.read_sequence(ctc)
        check(run(script("validate_seq.py"), "--quiet", ctc, check=False).returncode == 0,
              "validate_seq.py passes on converted CTC data")
        check((c.width, c.height) == (400, 250), "converted image size is 400x250 (not swapped)")
        a, b = lookup(s), lookup(c)
        common = [k for k in a if k in b]
        check(len(common) >= 0.97 * len(a),
              f"{len(common)}/{len(a)} detections recovered (overlapping discs can hide a few)")
        margin = 4.0
        interior = [k for k in common
                    if margin <= a[k][0] < s.width - margin
                    and margin <= a[k][1] < s.height - margin]
        dx = np.array([b[k][0] - a[k][0] for k in interior])
        dy = np.array([b[k][1] - a[k][1] for k in interior])
        errs = np.hypot(dx, dy)
        # Rasterizing a radius-3 disc moves its centroid by ~0.1 px at random.
        # A convention bug instead shows up as a systematic offset (0.5 px for
        # a pixel-center mistake) or huge errors (for swapped x/y).
        check(abs(dx.mean()) < 0.02 and abs(dy.mean()) < 0.02,
              f"no systematic offset: mean dx {dx.mean():+.4f}, dy {dy.mean():+.4f} px")
        check(np.median(errs) < 0.2,
              f"median centroid error {np.median(errs):.3f} px < 0.2 (rasterization only)")
        check(np.percentile(errs, 95) < 0.5,
              f"95th percentile centroid error {np.percentile(errs, 95):.3f} px < 0.5")
        n_div_s = len({(p, bb) for _, bb, _, p in s.tracks if p})
        n_div_c = len({(p, bb) for _, bb, _, p in c.tracks if p})
        check(n_div_s == n_div_c, f"divisions preserved ({n_div_c} of {n_div_s})")

        win = os.path.join(tmp, "ctc_win")
        run(script("ctc_to_seq.py"), "--tra-dir", tra, "--out", win, "--first", "10", "--last", "29")
        w = seqio.read_sequence(win)
        check(w.num_frames == 20 and w.tracks[:, 1].min() == 0,
              "--first/--last window renumbers frames from 0")
        check(run(script("validate_seq.py"), "--quiet", win, check=False).returncode == 0,
              "windowed CTC sequence validates")
        rep = run(script("ctc_to_seq.py"), "--tra-dir", tra, "--report-divisions", "10").stdout
        check("divisions in frames" in rep, "--report-divisions prints a table")

        print("\n3. ISBI converter")
        xml = os.path.join(tmp, "fake_isbi.xml")
        make_fake_isbi(s, xml)
        isbi = os.path.join(tmp, "isbi")
        run(script("isbi_to_seq.py"), "--xml", xml, "--out", isbi, "--width", "400",
            "--height", "250")
        i_seq = seqio.read_sequence(isbi)
        check(run(script("validate_seq.py"), "--quiet", isbi, check=False).returncode == 0,
              "validate_seq.py passes on converted ISBI data")
        check(i_seq.tracks.shape[0] == s.tracks.shape[0] and i_seq.num_dets == s.num_dets,
              "ISBI conversion keeps every track and detection")
        check(np.allclose(np.sort(i_seq.x), np.sort(s.x), atol=1e-4)
              and np.allclose(np.sort(i_seq.y), np.sort(s.y), atol=1e-4),
              "ISBI positions match")

        print("\n4. validator catches broken data")
        bad = os.path.join(tmp, "bad")
        shutil.copytree(syn, bad)
        with open(os.path.join(bad, "tracks.txt")) as fh:
            lines = fh.readlines()
        with open(os.path.join(bad, "tracks.txt"), "w") as fh:
            fh.writelines(lines[1:])  # drop a track
        check(run(script("validate_seq.py"), "--quiet", bad, check=False).returncode == 1,
              "missing tracks.txt line is reported")
        with open(os.path.join(bad, "detections.bin"), "ab") as fh:
            fh.write(b"\0")
        check(run(script("validate_seq.py"), "--quiet", bad, check=False).returncode == 1,
              "wrong file size is reported")

        print("\n5. C++ loader")
        gxx = shutil.which("g++") or shutil.which("clang++")
        if not gxx:
            print("  [SKIP] no C++ compiler found")
        else:
            exe = os.path.join(tmp, "seq_info")
            run(gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-I",
                os.path.join(ROOT, "cpp", "include"),
                os.path.join(ROOT, "cpp", "tools", "seq_info.cpp"), "-o", exe)
            for d in (syn, ctc, isbi, win):
                out = run(exe, d).stdout
                m = re.search(r"checksum (0x[0-9a-f]{16})", out)
                check(m and m.group(1) == py_checksum(d),
                      f"C++ checksum matches Python for {os.path.basename(d)}")
            out = run(exe, syn, "--tile", "3", "2").stdout
            check("1200x500 px" in out and f"{s.num_dets * 6} detections" in out,
                  "tile_sequence 3x2 gives 6x the detections on a 1200x500 image")
            check(run(exe, bad, check=False).returncode == 1,
                  "C++ loader rejects a corrupted file")

            print("\n6. fake detector (C++)")
            tdet = os.path.join(tmp, "test_detector")
            run(gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-ffp-contract=off", "-I",
                os.path.join(ROOT, "cpp", "include"),
                os.path.join(ROOT, "cpp", "tests", "test_detector.cpp"), "-o", tdet)
            res = run(tdet, check=False)
            for line in res.stdout.splitlines():
                if line.strip().startswith("[FAIL]"):
                    print("    " + line.strip())
            check(res.returncode == 0, "test_detector passes (Philox, noise, dropout, shuffle)")
            demo = os.path.join(tmp, "detector_demo")
            run(gxx, "-std=c++17", "-O2", "-I", os.path.join(ROOT, "cpp", "include"),
                os.path.join(ROOT, "cpp", "tools", "detector_demo.cpp"), "-o", demo)
            csv = os.path.join(tmp, "meas.csv")
            out = run(demo, ctc, "--sigma", "2", "--dropout", "0.1", "--csv", csv).stdout
            m = re.search(r"measured noise per axis: ([0-9.]+)", out)
            check(m is not None and abs(float(m.group(1)) - 2.0) < 0.1,
                  "detector_demo on converted CTC data gives noise ~ sigma")
            rows = np.genfromtxt(csv, delimiter=",", names=True)
            check(rows.size > 0 and set(np.unique(rows["frame"]).astype(int)) <= set(range(c.num_frames)),
                  "detector_demo --csv writes frame,x,y,true_id rows")
            png = os.path.join(tmp, "meas.png")
            run(script("plot_seq.py"), ctc, "--frame", "5", "--meas", csv, "--out", png)
            check(os.path.getsize(png) > 0, "plot_seq.py --meas draws the measurements")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if FAILED:
        print(f"{len(FAILED)} check(s) FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
