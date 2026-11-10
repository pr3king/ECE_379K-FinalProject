#!/usr/bin/env python3
"""
generate_synthetic.py: make synthetic ground-truth cell tracks.

Where this fits
---------------
    generate_synthetic.py ─┐
    ctc_to_seq.py ─────────┼─> sequence dir ─> validate_seq.py ─> C++/CUDA engine
    isbi_to_seq.py ────────┘                                       (seq_loader.hpp)

The output is the same format the CTC and ISBI converters write (FORMAT.md),
so the engine can't tell where data came from. Files hold TRUE positions
only. The engine adds measurement noise at runtime from the σ slider.

Motion models (dt = 1 frame, units px and px/frame)
---------------------------------------------------
All three are written so the filter team can copy them directly into the
EnKF forecast step. Write w ~ N(0, s^2) for fresh Gaussian noise each frame.

  ct  (coordinated turn, nonlinear; the default and the reason to use an EnKF)
        R(w)   = [[cos w, -sin w], [sin w, cos w]]
        v_rot  = R(omega) @ v
        p'     = p + v_rot
        v'     = v_rot + w_v            w_v ~ N(0, accel_std^2) per axis
        omega' = rho * omega + w_om     w_om ~ N(0, turn_noise^2), rho = turn_persistence

  cv  (constant velocity, linear; use it for the Kalman-filter oracle test)
        identical to ct with omega fixed at 0:
        p' = p + v
        v' = v + w_v

  brownian  (random walk, like ISBI vesicles)
        p' = p + w_p                    w_p ~ N(0, diffusion^2) per axis

Population events, applied in this order between frames t and t+1:
  1. every live cell moves (equations above)
  2. death:     each cell ends with probability --death-rate
  3. division:  each cell divides with probability --division-rate; the parent
                ends at t and two daughters start at t+1, offset by
                ±division_distance/2 along a random axis. tracks.txt records
                P = parent for both daughters, as in CTC.
  4. birth:     Poisson(--birth-rate) new cells appear at uniform positions
  5. boundary:  'exit' ends tracks that leave the image (CTC behaviour);
                'reflect' bounces them back in (keeps the track count fixed)

Examples
--------
  # Small sequence for development
  python generate_synthetic.py --out data/syn_small --tracks 100 --frames 100

  # Fixed track count for a scaling sweep (no births, deaths or exits).
  # Image size grows with sqrt(tracks) so density stays the same.
  for M in 100 1000 10000 100000; do
    python generate_synthetic.py --out data/sweep_$M --tracks $M --frames 200 \\
        --boundary reflect --seed 1
  done

  # Linear model for the KF oracle test
  python generate_synthetic.py --out data/syn_cv --model cv

  # CTC-like population with births, deaths and mitosis
  python generate_synthetic.py --out data/syn_mitosis --tracks 150 \\
      --division-rate 0.005 --birth-rate 0.3 --death-rate 0.001
"""

from __future__ import annotations

import argparse
import math
import shlex
import sys

import numpy as np

import seqio


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", required=True, help="output sequence directory")
    p.add_argument("--tracks", type=int, default=100, help="cells at frame 0 (default 100)")
    p.add_argument("--frames", type=int, default=100, help="number of frames (default 100)")
    p.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("image size")
    g.add_argument(
        "--spacing",
        type=float,
        default=30.0,
        help="average px per cell side; image side = sqrt(tracks) * spacing, "
        "so density stays fixed as --tracks changes (default 30)",
    )
    g.add_argument("--width", type=int, help="override image width (needs --height too)")
    g.add_argument("--height", type=int, help="override image height")
    g.add_argument(
        "--placement",
        choices=["jitter", "uniform"],
        default="jitter",
        help="initial layout: jittered grid (no overlaps) or uniform random",
    )

    g = p.add_argument_group("motion")
    g.add_argument("--model", choices=["ct", "cv", "brownian"], default="ct")
    g.add_argument("--speed", type=float, default=2.0, help="mean initial speed, px/frame")
    g.add_argument("--speed-spread", type=float, default=0.5, help="std of initial speed")
    g.add_argument(
        "--accel-std", type=float, default=0.05, help="velocity process noise per axis, px/frame"
    )
    g.add_argument(
        "--turn-std", type=float, default=0.05, help="std of initial turn rate, rad/frame (ct)"
    )
    g.add_argument(
        "--turn-noise", type=float, default=0.005, help="turn-rate process noise, rad/frame (ct)"
    )
    g.add_argument(
        "--turn-persistence",
        type=float,
        default=1.0,
        help="rho in omega' = rho*omega + noise; 1.0 is a random walk (ct)",
    )
    g.add_argument(
        "--diffusion", type=float, default=1.5, help="step std per axis, px/frame (brownian)"
    )

    g = p.add_argument_group("population")
    g.add_argument("--boundary", choices=["exit", "reflect"], default="exit")
    g.add_argument("--birth-rate", type=float, default=0.0, help="expected new cells per frame")
    g.add_argument("--death-rate", type=float, default=0.0, help="per-cell probability per frame")
    g.add_argument(
        "--division-rate", type=float, default=0.0, help="per-cell probability per frame"
    )
    g.add_argument("--division-distance", type=float, default=8.0, help="px between daughters")
    g.add_argument(
        "--max-cells",
        type=int,
        default=5_000_000,
        help="abort if the live population exceeds this (runaway division guard)",
    )

    args = p.parse_args(argv)
    if (args.width is None) != (args.height is None):
        p.error("--width and --height must be given together")
    if args.tracks < 0 or args.frames < 1:
        p.error("--tracks must be >= 0 and --frames >= 1")
    for name in ("death_rate", "division_rate"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            p.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    return args


class Population:
    """Live cells as parallel arrays (float64 internally, float32 on disk)."""

    def __init__(self):
        self.ids = np.zeros(0, dtype=np.int64)
        self.px = np.zeros(0)
        self.py = np.zeros(0)
        self.vx = np.zeros(0)
        self.vy = np.zeros(0)
        self.om = np.zeros(0)

    def __len__(self):
        return self.ids.size

    def keep(self, mask):
        for name in ("ids", "px", "py", "vx", "vy", "om"):
            setattr(self, name, getattr(self, name)[mask])

    def append(self, ids, px, py, vx, vy, om):
        self.ids = np.concatenate([self.ids, ids])
        self.px = np.concatenate([self.px, px])
        self.py = np.concatenate([self.py, py])
        self.vx = np.concatenate([self.vx, vx])
        self.vy = np.concatenate([self.vy, vy])
        self.om = np.concatenate([self.om, om])


def initial_motion(rng, n, args):
    if args.model == "brownian":
        z = np.zeros(n)
        return z, z.copy(), z.copy()
    speed = np.abs(rng.normal(args.speed, args.speed_spread, n))
    heading = rng.uniform(0.0, 2.0 * math.pi, n)
    vx = speed * np.cos(heading)
    vy = speed * np.sin(heading)
    om = rng.normal(0.0, args.turn_std, n) if args.model == "ct" else np.zeros(n)
    return vx, vy, om


def initial_positions(rng, n, W, H, placement):
    if n == 0:
        return np.zeros(0), np.zeros(0)
    if placement == "uniform":
        return rng.uniform(0, W, n), rng.uniform(0, H, n)
    # Jittered grid: pick n distinct grid cells, put one cell near each center.
    nx = max(1, math.ceil(math.sqrt(n * W / H)))
    ny = max(1, math.ceil(n / nx))
    slots = rng.choice(nx * ny, size=n, replace=False)
    gx, gy = slots % nx, slots // nx
    cw, ch = W / nx, H / ny
    px = (gx + 0.5 + rng.uniform(-0.3, 0.3, n)) * cw
    py = (gy + 0.5 + rng.uniform(-0.3, 0.3, n)) * ch
    return px, py


def step_motion(rng, pop, args):
    n = len(pop)
    if n == 0:
        return
    if args.model == "brownian":
        pop.px += rng.normal(0.0, args.diffusion, n)
        pop.py += rng.normal(0.0, args.diffusion, n)
        return
    if args.model == "ct":
        c, s = np.cos(pop.om), np.sin(pop.om)
        vx_rot = c * pop.vx - s * pop.vy
        vy_rot = s * pop.vx + c * pop.vy
    else:  # cv
        vx_rot, vy_rot = pop.vx, pop.vy
    pop.px = pop.px + vx_rot
    pop.py = pop.py + vy_rot
    pop.vx = vx_rot + rng.normal(0.0, args.accel_std, n)
    pop.vy = vy_rot + rng.normal(0.0, args.accel_std, n)
    if args.model == "ct":
        pop.om = args.turn_persistence * pop.om + rng.normal(0.0, args.turn_noise, n)


def reflect_axis(p, v, limit):
    """Reflect positions into [0, limit) and flip velocity where reflected."""
    low = p < 0
    p = np.where(low, -p, p)
    v = np.where(low, -v, v)
    high = p >= limit
    p = np.where(high, 2.0 * limit - p, p)
    v = np.where(high, -v, v)
    # A step larger than the image could still be outside; clamp as a last resort.
    p = np.clip(p, 0.0, np.nextafter(limit, 0.0))
    return p, v


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)

    if args.width is not None:
        W, H = args.width, args.height
    else:
        side = max(16, math.ceil(math.sqrt(max(args.tracks, 1)) * args.spacing))
        W = H = side

    pop = Population()
    n0 = args.tracks
    px, py = initial_positions(rng, n0, W, H, args.placement)
    vx, vy, om = initial_motion(rng, n0, args)
    pop.append(np.arange(1, n0 + 1, dtype=np.int64), px, py, vx, vy, om)
    next_id = n0 + 1
    parents: dict[int, int] = {}

    rec_f, rec_id, rec_x, rec_y = [], [], [], []
    stats = dict(births=0, deaths=0, divisions=0, exits=0)

    for t in range(args.frames):
        n = len(pop)
        rec_f.append(np.full(n, t, dtype=np.int32))
        rec_id.append(pop.ids.copy())
        rec_x.append(pop.px.astype(np.float32))
        rec_y.append(pop.py.astype(np.float32))
        if t == args.frames - 1:
            break

        # 1. motion
        step_motion(rng, pop, args)

        # 2. death
        if args.death_rate > 0 and len(pop):
            dead = rng.random(len(pop)) < args.death_rate
            stats["deaths"] += int(dead.sum())
            pop.keep(~dead)

        # 3. division
        if args.division_rate > 0 and len(pop):
            div = rng.random(len(pop)) < args.division_rate
            k = int(div.sum())
            if k:
                stats["divisions"] += k
                par_ids = pop.ids[div]
                ppx, ppy = pop.px[div], pop.py[div]
                pop.keep(~div)
                axis = rng.uniform(0.0, math.pi, k)
                dx = 0.5 * args.division_distance * np.cos(axis)
                dy = 0.5 * args.division_distance * np.sin(axis)
                d_ids = np.arange(next_id, next_id + 2 * k, dtype=np.int64)
                next_id += 2 * k
                for i in range(k):
                    parents[int(d_ids[2 * i])] = int(par_ids[i])
                    parents[int(d_ids[2 * i + 1])] = int(par_ids[i])
                # Daughters interleaved: (a0, b0, a1, b1, ...) to match d_ids.
                sign = np.tile([1.0, -1.0], k)
                rep = lambda a: np.repeat(a, 2)  # noqa: E731
                nvx, nvy, nom = initial_motion(rng, 2 * k, args)
                # Daughters get fresh velocities drawn like newborn cells, since
                # real daughters move apart rather than continuing in parallel.
                pop.append(
                    d_ids,
                    rep(ppx) + sign * rep(dx),
                    rep(ppy) + sign * rep(dy),
                    nvx,
                    nvy,
                    nom,
                )

        # 4. birth
        if args.birth_rate > 0:
            k = int(rng.poisson(args.birth_rate))
            if k:
                stats["births"] += k
                bx, by = rng.uniform(0, W, k), rng.uniform(0, H, k)
                bvx, bvy, bom = initial_motion(rng, k, args)
                pop.append(np.arange(next_id, next_id + k, dtype=np.int64), bx, by, bvx, bvy, bom)
                next_id += k

        # 5. boundary
        if len(pop):
            if args.boundary == "exit":
                inside = (pop.px >= 0) & (pop.px < W) & (pop.py >= 0) & (pop.py < H)
                stats["exits"] += int((~inside).sum())
                pop.keep(inside)
            else:
                pop.px, pop.vx = reflect_axis(pop.px, pop.vx, W)
                pop.py, pop.vy = reflect_axis(pop.py, pop.vy, H)

        if len(pop) > args.max_cells:
            sys.exit(
                f"error: {len(pop)} live cells at frame {t + 1} exceeds --max-cells; "
                "lower --division-rate or --birth-rate"
            )

    frames = np.concatenate(rec_f)
    ids = np.concatenate(rec_id)
    xs = np.concatenate(rec_x)
    ys = np.concatenate(rec_y)

    params = {k: v for k, v in vars(args).items() if k != "out"}
    meta = {
        "source": "synthetic",
        "generator": "generate_synthetic.py",
        "params": params,
        "command": " ".join(shlex.quote(a) for a in (argv if argv is not None else sys.argv)),
        "events": stats,
        "note": "positions are ground truth; measurement noise is added by the engine",
    }

    seq = seqio.write_sequence(
        args.out,
        frames,
        ids,
        xs,
        ys,
        width=W,
        height=H,
        num_frames=args.frames,
        parents=parents,
        meta=meta,
    )
    print(
        f"wrote {args.out}: {W}x{H} px, {seq.num_frames} frames, "
        f"{seq.tracks.shape[0]} tracks, {seq.num_dets} detections "
        f"(births {stats['births']}, deaths {stats['deaths']}, "
        f"divisions {stats['divisions']}, exits {stats['exits']})"
    )


if __name__ == "__main__":
    main()
