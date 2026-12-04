# 20261203T123341Z-posebusters-known-binders-02

Scheduling replacement for [the initial submission](../20261203T122113Z-posebusters-known-binders-01/README.md).
The first allocation was held for host slot and processor affinity limits.
Use four CPU cores for the four preparation workers and one L40S GPU.
The stage order, released driver, input hashes, scientific protocol, and
output directory are identical to the original attempt.
Preparation ran no experiment.

```bash
bsub -q gpul40s -J mosaic-posebusters-100 -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 4:00 -o 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.%J.out' -e 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.%J.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261203T122113Z-posebusters-known-binders-01-source/experiments/binders/posebusters-scoring/scripts/score_panel.py' --panel 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/panel.tsv' --archive 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01/posebusters.zip' --output 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01' --cache 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix' --boltz-runtime '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01'
```

Accepted at 2026-12-03T12:34:05Z. L40S job 30568579 replaces the canceled pending A100 request.

## Status at handoff

At 2026-12-03T12:37:18Z job 30568579 was pending because host job slot limits were reached. No scores were available. See scheduler-latest.txt in the output directory.

## Observed outcome

Job 30568579 started at 22:49:11 Copenhagen time on 3 December 2026 and
hit its four-hour LSF limit at 02:49:47 on 4 December 2026. Job stdout
records TERM_RUNLIMIT. All 100 preparation receipts exist. There are 55
Vina scores and 40 pairs with both contact probabilities and Protenix PAE.
The job stopped before Boltz and before collection. Per-pair outputs remain
in the original run directory. No scoring rerun was launched during this check.
