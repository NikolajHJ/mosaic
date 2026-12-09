# 20261204T112432Z-brd4-high-contact-vina-01

Search saved BRD4 JQ1-pocket Protenix-Tiny optimization states for logged
atom-contact probability strictly above 0.40 and confirm which argmax graphs
produce a Vina score. Read the size-sweep archive from the
[VAE-size experiment](../../../vae-stage1-variable-size/README.md) and the
local archived 31-atom multistart cases from 21 October 2026.

Use the saved state molecule without repair. Reapply the Stage 1 RDKit check
to available graphs, including compact variable-size trajectories. Record
missing state graphs for interrupted attempts. Collapse repeated identical
categories for the older archive and duplicate canonical SMILES for docking,
keeping the highest contact score per identity. Only one connected sanitized,
radical-free graph enters docking. Preserve exact run, arm and state references.
The reported contact probability describes the original relaxed state.

Use the existing BRD4 3MXF A/JQ1 pocket receptor and box. Use Vina 1.2.7,
ETKDGv3 seed 17, docking seed 17 and exhaustiveness 4. Execute inside the
user's allocated DTU HPC interactive CPU session from the checkout root.

```bash
env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/results/releases/20261203T123138Z-vae-size-krylov-v100-02-source/src:$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source" .venv/bin/python -u 'experiments/brd4/vae-prior-vina-contact/scripts/dock_high_contact_archive.py' 'results/brd4/vae-prior-vina-contact/20261204T112432Z-brd4-high-contact-vina-01' 'results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/vina-pocket' 'results/brd4/vae-prior-vina-contact/20261204T112432Z-brd4-high-contact-vina-01/size-stage-sources.txt'
```

The digests and evidence are in `results/brd4/vae-prior-vina-contact/20261204T112432Z-brd4-high-contact-vina-01/`. The output is a CSV of
successfully docked molecules plus an audit of rejections and unavailable
states. No numerical experiment ran during preparation.

## Start

Started at 2026-12-04T11:27:51Z on n-62-30-1 in interactive CPU allocation 736596.hnode41.

## Outcome and handoff

Observed complete at 2026-12-04T11:31:54Z with exit code zero in interactive allocation 736596.hnode41.

The older JQ1 multistart case 03 state 4518 had contact probability
0.443070829 and Vina -8.985 kcal/mol. VAE-size Krylov fixed-seed-41 state
16 had contact probability 0.407922864 and Vina -3.611 kcal/mol.
Both were successfully redocked. Twenty-nine audited graph entries were
invalid. Sixty-two high-contact trace states in interrupted runs lacked
a corresponding graph. The score CSV, candidate audit, and poses were
copied to the local workspace.
