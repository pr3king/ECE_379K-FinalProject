# figures/

Plots and screenshots. Everything here is ignored by git except this file,
so scratch plots don't pile up in the repo. When a figure goes in the report
or slides, commit it explicitly:

    git add -f figures/rmse_vs_sigma.png

Give report figures descriptive names (`crossover_cpu_gpu.png`, not
`plot3.png`) and note the command that made them in the commit message.

Two examples are included so you can see what the tools produce:

- `example_detector_output.png`: true cells (colored) and the fake
  detector's noisy, unlabeled points (white crosses). This is the tracker's input.
- `example_tracker_output.gif`: the CPU tracker's estimated trails on
  `syn_small`, one color per track.
