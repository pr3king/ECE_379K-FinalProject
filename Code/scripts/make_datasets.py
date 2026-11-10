#!/usr/bin/env python3
"""
make_datasets.py: rebuild everything in data/ and validate it.

data/ is never committed, so this script is how every teammate (and the
Lonestar6 jobs) gets the same datasets. Each sequence is made by one fixed
command with a fixed seed, so everyone's copy is identical; compare the
checksum lines that validate_seq.py prints if in doubt.

Usage (from the repository root or anywhere else):

  python scripts/make_datasets.py              # standard set
  python scripts/make_datasets.py --sweep      # also sweep_100 ... sweep_100000 (~350 MB)
  python scripts/make_datasets.py --only syn_cv hela01
  python scripts/make_datasets.py --force      # rebuild even if a sequence exists
  python scripts/make_datasets.py --list       # show what would be built

To add a dataset, add an entry to SYNTHETIC (or a CTC entry to CTC) below
and note what experiment it's for.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, "enkf_data", "python")
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")

# name -> (purpose, generate_synthetic.py arguments)
SYNTHETIC = {
    "syn_small": (
        "day-to-day development (coordinated-turn motion)",
        ["--tracks", "120", "--frames", "100", "--seed", "0"],
    ),
    # Exit boundary, not reflect: a bounce off the edge is a velocity flip the
    # linear model can't explain, which would spoil the EnKF-vs-KF comparison.
    "syn_cv": (
        "EnKF vs. exact Kalman filter check (linear motion)",
        ["--model", "cv", "--tracks", "100", "--frames", "100", "--seed", "0"],
    ),
    "syn_mitosis": (
        "track start/end and division handling",
        ["--tracks", "150", "--frames", "100", "--division-rate", "0.005",
         "--birth-rate", "0.3", "--death-rate", "0.001", "--seed", "0"],
    ),
}

SWEEP_SIZES = [100, 300, 1000, 3000, 10000, 30000, 100000]


def sweep_entries():
    return {
        f"sweep_{m}": (
            f"CPU/GPU scaling plot, {m} tracks (fixed count, constant density)",
            ["--tracks", str(m), "--frames", "200", "--boundary", "reflect", "--seed", "1"],
        )
        for m in SWEEP_SIZES
    }


# name -> (purpose, TRA folder relative to data/raw, extra ctc_to_seq.py arguments)
CTC = {
    "hela01": (
        "real cells: results and the demo",
        os.path.join("Fluo-N2DL-HeLa", "01_GT", "TRA"),
        [],
    ),
    "hela02": (
        "real cells: the second HeLa sequence (a different field of view)",
        os.path.join("Fluo-N2DL-HeLa", "02_GT", "TRA"),
        [],
    ),
}


def run(args):
    res = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    return res.returncode, (res.stdout + res.stderr).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", action="store_true", help="also build the scaling-sweep sequences")
    p.add_argument("--only", nargs="+", metavar="NAME", help="build only these sequences")
    p.add_argument("--force", action="store_true", help="rebuild sequences that already exist")
    p.add_argument("--list", action="store_true", help="list the datasets and exit")
    args = p.parse_args()

    synthetic = dict(SYNTHETIC)
    if args.sweep or (args.only and any(n.startswith("sweep_") for n in args.only)):
        synthetic.update(sweep_entries())
    everything = {**{k: v[0] for k, v in synthetic.items()}, **{k: v[0] for k, v in CTC.items()}}

    if args.list:
        for name, purpose in everything.items():
            print(f"  {name:<14} {purpose}")
        return
    if args.only:
        unknown = [n for n in args.only if n not in everything]
        if unknown:
            sys.exit(f"error: unknown dataset(s) {unknown}; see --list")

    wanted = set(args.only) if args.only else set(everything)
    os.makedirs(DATA, exist_ok=True)
    built, skipped, failed = [], [], []

    def exists(name):
        return os.path.exists(os.path.join(DATA, name, "detections.bin"))

    for name, (purpose, gen_args) in synthetic.items():
        if name not in wanted:
            continue
        if exists(name) and not args.force:
            skipped.append(name)
            continue
        print(f"building {name}: {purpose}")
        code, out = run([os.path.join(PY, "generate_synthetic.py"),
                         "--out", os.path.join(DATA, name), *gen_args])
        print("  " + out.replace("\n", "\n  "))
        (built if code == 0 else failed).append(name)

    def export_video(name):
        # The GUI draws the microscope video from frames.bin (see gui/export_frames.py).
        if os.path.exists(os.path.join(DATA, name, "frames.bin")) and not args.force:
            return
        code, out = run([os.path.join(ROOT, "gui", "export_frames.py"), os.path.join(DATA, name)])
        print("  " + out.replace("\n", "\n  ") if code == 0 else
              f"  note: no video for the GUI ({out.splitlines()[-1] if out else 'export failed'})")

    for name, (purpose, tra_rel, extra) in CTC.items():
        if name not in wanted:
            continue
        if exists(name) and not args.force:
            skipped.append(name)
            export_video(name)
            continue
        tra = os.path.join(RAW, tra_rel)
        if not os.path.isdir(tra):
            print(f"missing raw data for {name}: expected {tra}")
            print("  Download the dataset from the Cell Tracking Challenge website and unzip it")
            print(f"  into {RAW}, then rerun this script.")
            failed.append(name)
            continue
        print(f"building {name}: {purpose}")
        code, out = run([os.path.join(PY, "ctc_to_seq.py"), "--tra-dir", tra,
                         "--out", os.path.join(DATA, name), *extra])
        print("  " + out.replace("\n", "\n  "))
        (built if code == 0 else failed).append(name)
        if code == 0:
            export_video(name)

    # Validate everything that exists among the wanted datasets.
    to_check = [os.path.join(DATA, n) for n in everything if n in wanted and exists(n)]
    if to_check:
        print("\nvalidating")
        code, out = run([os.path.join(PY, "validate_seq.py"), "--quiet", *to_check])
        print("  " + out.replace("\n", "\n  "))
        if code != 0:
            failed.append("validation")

    print(f"\nbuilt {len(built)}, already present {len(skipped)}, failed {len(failed)}")
    if skipped:
        print(f"  already present (use --force to rebuild): {', '.join(skipped)}")
    if failed:
        print(f"  failed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
