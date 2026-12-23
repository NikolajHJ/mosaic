# 20261203T123341Z-posebusters-known-binders-02

Replaces the pending [A100 submission](../20261203T122113Z-posebusters-known-binders-01/README.md), which was
canceled after host slot and processor affinity limits prevented scheduling.
DTU HPC accepted replacement job 30568579 on 3 December 2026.
The one L40S allocation reserves four CPUs for the four preparation workers.
It uses the original verified source, inputs and output directory.
No experiment ran during replacement preparation.

At the last check, DTU HPC still reported the job pending due to host slot
limits. No score output was available.

```bash
bsub -q gpul40s -J mosaic-posebusters-100 -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 4:00 -o 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.%J.out' -e 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.%J.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261203T122113Z-posebusters-known-binders-01-source/experiments/binders/posebusters-scoring/scripts/score_panel.py' --panel 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.tsv' --archive 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/posebusters.zip' --output 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01' --cache 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix' --boltz-runtime '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01'
```
