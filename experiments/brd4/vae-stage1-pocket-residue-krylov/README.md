# BRD4 VAE residue weighting with safeguarded Krylov

Repeat the [residue-weight sweep](../vae-stage1-pocket-residue-sweep/README.md)
with the fixed-size [safeguarded Krylov setup](../vae-stage1-size-backtracking/README.md).
Test residue weights 0, 25, 50, 75 and 100 percent, with atom contact taking
the remaining weight. Pair the same independent standard-normal seeds
17, 29 and 41 across the five conditions.

Keep 25 slots, epoch-45 VAE, LR 1, 100 updates and the BRD4 3MXF A
JQ1-defined pocket with the ligand omitted. Use rank 16 Krylov, L2 gradient
cap 1.0, L2 step cap 0.5 and backtracking. Save every state. Use the same
saved-argmax Vina and directional pocket-frame Protenix PAE readouts.
[hpc](hpc/README.md) contains the readout wrapper. The sealed release owns
the generated YAML pairs and inherits the array launcher. See the [run
index](runs/README.md) for exact DTU HPC commands, hashes and status.
