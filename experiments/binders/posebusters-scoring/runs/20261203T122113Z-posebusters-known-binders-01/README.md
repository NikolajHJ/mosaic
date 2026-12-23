# 20261203T122113Z-posebusters-known-binders-01

Protocol and file ownership are in the [experiment README](../../README.md).
The input panel is the fixed shortlist from the author-published 308-entry
PoseBusters subset. The archive is verified against the publisher's MD5 and
all run inputs and the released driver are hashed in `source-and-inputs.sha256`.
The 100 rows must resolve to a ligand SDF and protein PDB in the archive.

Use the existing project environment and the previous Boltz 2.2.1 CUDA runtime.
This launch belongs to the authorized DTU HPC account and its scratch directory.
The following command is run from that account's Mosaic checkout root.

```bash
bsub -q gpua100 -J mosaic-posebusters-100 -n 8 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 4:00 -o 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.%J.out' -e 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.%J.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261203T122113Z-posebusters-known-binders-01-source/experiments/binders/posebusters-scoring/scripts/score_panel.py' --panel 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.tsv' --archive 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/posebusters.zip' --output 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01' --cache 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix' --boltz-runtime '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01'
```

Outputs are under `results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01`. The per-pair artifacts,
`scores.tsv`, `scores-and-contacts.jsonl`, and `summary.json` are written there.
No experiment ran during preparation.

## Submission

DTU HPC accepted job 30568387 at 12:26:32 UTC on 3 December 2026. One A100 job
holds all scoring stages. The first scheduler snapshot showed it pending.

Job 30568387 was canceled while pending. See the [replacement](../20261203T123341Z-posebusters-known-binders-02/README.md).
