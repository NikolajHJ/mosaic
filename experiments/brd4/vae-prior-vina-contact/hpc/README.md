# HPC

`run.sh` selects the worker. `submit.sh` submits the sampling, contact and final plot jobs from the checkout root.

`run_highlights.sh` selects the CPU docking job or dependent V100 scoring and plotting job.

`stage_boltz_runtime.sh` installs the pinned Boltz-2 runtime and stages the official weights in authorized scratch.

`run_score_matrix.sh` selects input generation, Protenix-Tiny iPAE, Boltz-2 affinity or collection and plotting.
