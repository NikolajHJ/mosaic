# 20261204T113642Z-vae-seed41-matrix-01

Extend the [saved score matrix](../20261203T100206Z-vae-prior-affinity-ipae-01/README.md)
with fixed-size seed 41 state 16 from the variable-size Krylov experiment.
Use only that additional molecule from the [archive search](../20261204T112432Z-brd4-high-contact-vina-01/README.md).
Reuse its exact Vina score and retain its archived atom contact as provenance.

Evaluate both relaxed 8-angstrom contact means using the matrix's Protenix
key for seed 17. Score hard-graph pocket-to-ligand iPAE with 20 diffusion
steps and seed 1717. Run the same offline single-sequence Boltz-2 2.2.1
protocol as the matrix, with one 100-step structure sample, three 100-step
affinity samples, three structure recycles and seed 1717. The affinity field
is the predicted log10(IC50 relative to 1 micromolar). Preserve the previous
matrix and write a fresh PNG, CSV and one-candidate score record.

Run from the DTU HPC checkout root using the sealed sources and staged
Boltz runtime. Dependencies and input hashes are under `results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/`.

```bash
bsub -q 'gpul40s gpua100' -J mosaic-seed41-matrix -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' -W 0:10 -o 'results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/lsf.%J.out' -e 'results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/lsf.%J.err' bash 'results/releases/20261204T113642Z-vae-seed41-matrix-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_archived_score.sh'
```

Preparation generated only the single-molecule input and checked source
syntax. No experiment ran during preparation.

## Submission

Job 30583016 was accepted at 2026-12-04T11:38:59Z.

## Completion and handoff

The L40S submission was canceled pending. A100 replacement 30583090 completed
at 11:52:51 UTC on 4 December 2026. Its matrix has the 1,000 prior samples,
the JQ1 control and two optimized ligands. The added state scored -3.611
kcal/mol with Vina, 0.407924 and 0.180869 atom and residue contact, 16.059982
angstrom pocket-to-ligand iPAE, and 0.584521 Boltz affinity log10(IC50 relative
to 1 micromolar). The matrix, complete CSV and one-candidate JSON were copied
to the local workspace. The 9,000-sample extension was submitted afterward.
