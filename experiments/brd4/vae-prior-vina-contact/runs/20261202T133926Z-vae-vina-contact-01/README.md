# 20261202T133926Z-vae-vina-contact-01

Prepared for Codex on 2 December 2026. See the [experiment](../../README.md)
for the protocol. Runs from the DTU HPC checkout root with the existing
Python 3.12.15 environment and the previous readout's pinned docking packages.
The source is copied from the sealed BRD4 residue sweep. Source and prepared
Vina inputs are bound in `results/brd4/vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01/source-and-inputs.sha256`. No experiment
executed during preparation.

From the HPC checkout root, submit with:

```bash
bash results/releases/20261202T133926Z-vae-vina-contact-01-source/experiments/brd4/vae-prior-vina-contact/hpc/submit.sh
```

The launcher records the actual bsub commands in the output directory.
Sampling has 50 CPU shards of 20 retained draws each, at most 32 concurrent.
The five V100 workers each score ten shards after sampling completes.
The dependent plotting job produces a three-panel PNG and PDF, score CSV and
JSON summary under `results/brd4/vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01/`. The draw cap per shard is 50,000.

## Submission

CPU sampling array 30548142 and V100 contact array 30548143 were accepted.
The hpcint queue refused the first plot submission. Plot job 30548144 was
accepted in hpc with the same contact dependency and job command. The first
sampling snapshot had 32 running and 18 pending. Scheduler records and exact
commands are in the output directory including plot-retry-submission.txt.
 
## Completion and handoff

The 50 sampling jobs, five contact jobs and plot job completed successfully.
The plot job ran from 16:03:57 to 16:04:10 Copenhagen time on 2 December 2026.
The output directory contains the per-job times in scheduler-terminal.txt and
1,000 paired scores for 1,000 distinct canonical SMILES in the score table.
The three-panel PNG was copied to the local workspace on 3 December 2026.
Its checksum matches plot.sha256. No experiment was rerun for the handoff.
