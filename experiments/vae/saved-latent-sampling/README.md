# RMS distance and validity in saved VAE runs

Sample five saved records uniformly without replacement per run. Use the same
latent RMS distance from zero as the shell experiment, the L2 norm divided by
the square root of the latent width. The collector uses the five archived
aromatic direction scans, all four aspirin interpolation paths as one run,
both [shell attempts](../outside-prior/README.md) with their rows counted once,
and the two BRD4 prior Vina/contact sampling runs. The latter runs retained
molecules that passed sanitization, connectivity and docking filters.

The Stage 1 archives contain a latest latent checkpoint per arm. The collector
reports a checkpoint when it can match its state and argmax graph to a saved
RDKit readout. It records the paths of checkpoints without a match.

The [collector](scripts/README.md) reads saved outputs on allocated DTU HPC
CPU resources. See the [run record](runs/20261209T122209Z-vae-saved-rms-01/README.md) for the exact command
and output.
