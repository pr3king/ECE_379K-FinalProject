# bench/: benchmarks and results

Everything needed to reproduce the numbers and plots in the report.

Planned layout:

```
bench/
  run_sweep.py        runs build/bin/run_tracker over datasets and settings, appends to results/
  lonestar6/          Slurm job scripts (CPU and A100 GPU nodes)
  results/            CSV files, one row per run (small; commit these)
  plots/              scripts that read results/ and write figures/
```

`run_tracker --csv FILE` appends one row per run with these columns, so
every plot script can read every file (GPU engines should write the same
columns):

```
engine, filter, model, dataset, tracks, frames, ensemble_size, sigma,
filter_sigma, dropout, threads, oracle, tile, predict_ms, match_ms,
update_ms, manage_ms, transfer_ms, overhead_ms, total_ms_per_frame,
rmse_px, matched_rmse_px, raw_rmse_px, id_switches, coverage, git_commit, host
```

Set `ENKF_GIT_COMMIT=$(git rev-parse --short HEAD)` before a sweep and it's
recorded in every row. A thread-scaling run looks like this:

```bash
export ENKF_GIT_COMMIT=$(git rev-parse --short HEAD)
for T in 1 2 4 8 16 32 64 128; do
  ./build/bin/run_tracker data/sweep_100000 --threads $T --frames 50 --csv bench/results/cpu_threads.csv --quiet
done
```

Before timing anything:

- Build in Release mode.
- Keep detector and loading time out of the totals.
- Run CPU and GPU benchmarks on Lonestar6 so they share the same cluster.
- Record the git commit with each result, so you know which code made it.

The two headline experiments:

1. **Scaling:** `data/sweep_*` (build with `scripts/make_datasets.py --sweep`),
   every engine version. This finds the CPU/GPU crossover.
2. **Accuracy:** sweep σ on `syn_small` and `hela01`, giving RMSE and ID
   switches against noise.
