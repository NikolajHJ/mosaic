# 20261203T135647Z-posebusters-known-binders-04

Requested a 15-minute interactive A100 attempt after checking that batch job
30568579 was still pending and had no output. Use the same sealed source,
scientific protocol and output path as the [initial run](../20261203T122113Z-posebusters-known-binders-01/README.md).
Keep the batch request unless an interactive allocation starts. Suspend the
pending batch while the interactive worker is active, then resume it if scores
are incomplete. The worker reuses completed per-pair receipts.
No experiment ran during preparation.

```bash
bsub -Is -q gpua100i -J mosaic-posebusters-interactive -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' /bin/bash -l
```

Inside the allocation:

```bash
cd '/zhome/10/4/206201/Bachelor/mosaic'
set -o pipefail
env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261203T122113Z-posebusters-known-binders-01-source/experiments/binders/posebusters-scoring/scripts/score_panel.py' --panel 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.tsv' --archive 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/posebusters.zip' --output 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01' --cache 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix' --boltz-runtime '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01' 2>&1 | tee -a 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/interactive-15m.log'
```

Interactive job 30570847 was accepted with the 15-minute default limit.
