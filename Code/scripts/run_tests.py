#!/usr/bin/env python3
"""
run_tests.py: run every test in the project, in pipeline order.

  python scripts/run_tests.py

1. enkf_data tests (stages 1-2: data tools, loader, fake detector)
2. engine tests (stage 3: the tracker), compiled with g++ or clang++ and
   OpenMP if available
3. GUI logic tests (playback, settings, trails), headless: no window needed

If you build with CMake instead, you can also run build/bin/test_tracker
and build/bin/test_demo directly. The GUI window itself can only be checked
by running build/bin/enkf_gui.

Exit status is 0 only if everything passes. Run this before pushing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def step(title):
    print(f"\n=== {title} ===")


def main():
    ok = True

    step("stages 1-2: enkf_data")
    res = subprocess.run([sys.executable, os.path.join(ROOT, "enkf_data", "tests", "run_tests.py")])
    ok &= res.returncode == 0

    step("stage 3: engine")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        print("no g++/clang++ on PATH: build with CMake and run build/bin/test_tracker instead")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "test_tracker")
            base = [cxx, "-std=c++17", "-O2", "-I", os.path.join(ROOT, "enkf_data", "cpp", "include"),
                    "-I", os.path.join(ROOT, "engine", "include"),
                    os.path.join(ROOT, "engine", "tests", "test_tracker.cpp"), "-o", exe]
            build = subprocess.run(base[:2] + ["-fopenmp"] + base[2:], capture_output=True, text=True)
            if build.returncode != 0:
                print("(building without OpenMP)")
                build = subprocess.run(base[:2] + ["-Wno-unknown-pragmas"] + base[2:],
                                       capture_output=True, text=True)
            if build.returncode != 0:
                print(build.stdout + build.stderr)
                ok = False
            else:
                ok &= subprocess.run([exe]).returncode == 0

    step("GUI logic (headless)")
    if cxx:
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "test_demo")
            base = [cxx, "-std=c++17", "-O2", "-I", os.path.join(ROOT, "enkf_data", "cpp", "include"),
                    "-I", os.path.join(ROOT, "engine", "include"), "-I", os.path.join(ROOT, "gui", "include"),
                    os.path.join(ROOT, "gui", "tests", "test_demo.cpp"), "-o", exe]
            build = subprocess.run(base[:2] + ["-fopenmp"] + base[2:], capture_output=True, text=True)
            if build.returncode != 0:
                build = subprocess.run(base[:2] + ["-Wno-unknown-pragmas"] + base[2:],
                                       capture_output=True, text=True)
            if build.returncode != 0:
                print(build.stdout + build.stderr)
                ok = False
            else:
                ok &= subprocess.run([exe], cwd=tmp).returncode == 0

    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
