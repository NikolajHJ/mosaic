# 20261203T135320Z-posebusters-known-binders-03

Interactive A100 scheduling attempt for the [original experiment](../../README.md).
The L40S batch allocation 30568579 was still waiting for a GPU and had no
scoring outputs. Preserve the same input archive, sealed driver, software,
scientific protocol and output directory. Reserve one GPU and four CPU cores
in the documented LSF interactive queue. Cancel the batch job only after the
interactive allocation is active and only if the batch still has no start.
No experiment ran during interactive preparation.

From the DTU project root request the interactive allocation:

```bash
bsub -Is -q gpua100i -J mosaic-posebusters-interactive -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 4:00 /bin/bash -l
```

From inside the allocation after verifying the batch is canceled, run:

```bash
cd '/zhome/10/4/206201/Bachelor/mosaic'
set -o pipefail
env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261203T122113Z-posebusters-known-binders-01-source/experiments/binders/posebusters-scoring/scripts/score_panel.py' --panel 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.tsv' --archive 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/posebusters.zip' --output 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01' --cache 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix' --boltz-runtime '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01' 2>&1 | tee -a 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/interactive-scoring.log'
```

The first request was rejected before submission because the interactive queue
does not accept an explicit wall time. Submitted the following instead:

```bash
bsub -Is -q gpua100i -J mosaic-posebusters-interactive -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' /bin/bash -l
```

## Outcome

At 2026-12-03T13:55:28Z interactive job 30570655 had exited after cancellation while pending. LSF rejected the four-hour wall time and supplied a 15-minute default on the accepted request. This is too short for the full workload. The batch job 30568579 remains pending for a GPU. No scoring ran during this attempt.
