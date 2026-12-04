# BRD4 VAE pocket residue weighting

Compare residue percentages 0, 25, 50, 75, and 100 at fixed LR 1.
The protocol follows the [fixed-rate sweep](../vae-stage1-pocket-lr-sweep/README.md):
100 latent updates, seed 17 standard-normal start, fixed 25 slots, epoch-45
VAE and Protenix-Tiny JQ1-pocket contacts in 3MXF chain A. JQ1 defines the
pocket and is omitted from the model input. Save raw graph readouts at every
state. Vina and confidence readouts are downstream of the optimizer.

The [configs](configs/README.md) and [launcher](hpc/README.md) are staged with
the source. See the [run record](runs/20261202T103840Z-vae-residue-sweep-01/README.md).
