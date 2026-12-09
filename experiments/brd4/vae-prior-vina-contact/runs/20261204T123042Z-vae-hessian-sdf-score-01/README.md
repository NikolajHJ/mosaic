# 20261204T123042Z-vae-hessian-sdf-score-01

Score the user-provided 2D SDF for Hessian seed 17 update 11 with the
BRD4 3MXF JQ1-pocket comparison. Use the SDF hard graph for Protenix
contacts, since the attachment supplies no relaxed decoder probabilities.
Use the matched Vina, 20-step Protenix iPAE and Boltz-2 protocols. Read
the structure from the file and compute fresh scores. Missing scores leave
the highlight absent from panels that need them.

From the HPC checkout root, use the existing interactive CPU allocation for
docking and an interactive A100 allocation for prediction and collection.

```bash
bash 'results/releases/20261204T123042Z-vae-hessian-sdf-score-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_hessian_sdf.sh' dock
bsub -Is -q gpua100i -W 0:15 -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' -J mosaic-hessian-sdf bash 'results/releases/20261204T123042Z-vae-hessian-sdf-score-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_hessian_sdf.sh' predict
```

Record hashes, scores and the amended PNG under `results/brd4/vae-prior-vina-contact/20261204T123042Z-vae-hessian-sdf-score-01/`. The previous
1,000-sample matrix remains the comparison input. No models ran in preparation.

## Interactive start

CPU docking started at 2026-12-04T14:13:56Z in 736692.hnode41.

The explicit wall-time request was rejected before submission. The replacement uses the interactive queue default.

```bash
bsub -Is -q gpua100i -J mosaic-hessian-sdf -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' /bin/bash -l
```

## GPU submission

Interactive job 30584917 accepted on gpua100i at 2026-12-04T14:16:39Z. Fresh Vina docking scored -3.588 kcal/mol.

## Outcome and handoff

Observed complete at 2026-12-04T15:03:54Z. Vina, both contacts, iPAE and FP32 Boltz affinity are available. The final matrix contains 1,004 molecules, with the supplied ligand marked green. Copied the PNG and scores locally.
