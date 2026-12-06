# Repair replay and projection comparison

Submitted on 2026-12-05 from Mosaic's `codex/vae-training` branch.
DTU output is under `~/mosaic-experiments/replay-factorial-20261205a`.
Source SHA-256 is `d03f729fe79d1394d2dd7ce5a8aef196dd02bd6086713c476c6abb26f882e205`.

| Job | Joint repair objective | Approximate projection weight |
|---|---|---:|
| 30598810 | Original sparse margin | 0.375 |
| 30598811 | Original sparse margin | 0.09375 |
| 30598812 | Replay and local protection | 0.375 |
| 30598813 | Replay and local protection | 0.09375 |

Each [continuation](single_decoder.py) restores the same update-650422
control checkpoint, AdamW state, training cursor and RNG streams. The
encoder is frozen. Teacher/occupancy losses, motif objectives, optimizer,
dropout schedule and the 240 real/240 prior training batch are matched.
Each arm runs 1,500 updates on a 32 GiB V100 with an eight-hour limit.

## Replay

The [replay objective](../../src/latentmol/guidance/repair_replay.py)
replaces the original 16-prior sparse repair margin. It uses the first
64 new training priors with dropout off for selection and replay.
Three training-only FIFO queues each hold at most 64 latents and their
verified edit sites. Take up to four per failure type plus four valid
draws. Retire examples after eight visits or three consecutive valid
visits. Revalidate stored edits against the current full graph, refresh
incompatible repairs, and accept other valid products. The bank lives
in memory for this uninterrupted comparison.

Repair weight is 0.1 divided by 12 possible repair rows. Protection
weight is 0.05 divided by 16 possible rows. Missing examples contribute
zero, keeping singleton gradients bounded. Check up to eight neighboring
pairs where the winning label leads the runner-up by less than 0.5.
Probe the runner-up on the verified target and enforce a 0.5 margin
only if the substitution fails the native graph checks. On fresh valid
rows, consider pairs throughout the graph. The test estimates the
combined effect of replay, coverage, normalization and protection.

## Evaluation

Inspect the fixed 8,192-point panel at 0, 256, 512, 1,000 and 1,500.
Use seed 26120571 for 50,000 new Gaussian latents and 2,048 matched
validation molecules. Score the parent once and each final model on
those same inputs. Every draw gets one raw argmax, with no repair or
fallback. The endpoint and panel were fixed before submission.

After all four jobs succeed, [report job](replay_factorial_report.py)
30598814 writes `comparison.json` with Wilson intervals, matched gains
and regressions, the interaction of the two factors, failure types,
motif yield by size, diversity and reconstruction. Confidence intervals
describe latent sampling conditional on one training seed. Any selected
winner needs independent confirmation across seeds.

## Disk-space recovery, 6 December

Three training jobs finished. Full-weight control 30598810 stopped with
ENOSPC after its 1,000-update checkpoint (absolute update 651422).
The last progress entry was at 651500. Job **30612134** resumes from
the authenticated checkpoint for 500 updates, including unsaved updates
after the checkpoint. [Recovery](resume_replay_control.py) restores the
original teacher, motif bank, schedule, cursor, optimizer and random
streams. Only this control is eligible because it has no in-memory
repair replay queue. The original output is retained.

The new outputs and scheduler receipts are in
`/work3/s234818/mosaic/replay-recovery-20261206a`.
The release SHA-256 is
`2a38cfe6187e60bcc56e41a7787a20e2a6a80c6fbe6906dc373ce16980555f07`.
Report **30612136** waits for successful recovery and joins its endpoint
to the original baseline and three completed arms. It writes the comparison
in the original home study directory. DTU disallowed editing the dependency
of 30598814, so the permanently blocked report was canceled after verifying
the replacement. Both new jobs were pending at submission.
