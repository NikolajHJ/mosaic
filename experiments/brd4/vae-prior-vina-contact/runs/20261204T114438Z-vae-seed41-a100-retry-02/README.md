# 20261204T114438Z-vae-seed41-a100-retry-02

The original seed-41 job 30583016 waited on L40S and was canceled before it
started. This A100 retry keeps the candidate, scoring settings, runtime,
sealed worker and outputs from the [original attempt](../20261204T113642Z-vae-seed41-matrix-01/README.md).

```bash
bsub -q gpua100 -J mosaic-seed41-matrix-a100 -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' -W 0:10 -o 'results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/a100-retry/lsf.%J.out' -e 'results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/a100-retry/lsf.%J.err' bash 'results/releases/20261204T113642Z-vae-seed41-matrix-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_archived_score.sh'
```

Submission and runtime receipts are in `results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/a100-retry/`. No experiment ran
during this queue change.

Accepted at 2026-12-04T11:44:59Z as job 30583090.

## Observed start

Job 30583090 started at 11:45:01 UTC on 4 December 2026 on n-62-18-10.

## Completion

Job 30583090 finished successfully at 11:52:51 UTC. The final image and CSV are in the main attempt output directory.
