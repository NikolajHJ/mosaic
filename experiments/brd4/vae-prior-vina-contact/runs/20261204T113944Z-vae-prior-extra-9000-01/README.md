# 20261204T113944Z-vae-prior-extra-9000-01

Extend the BRD4 JQ1-pocket comparison to 10,000 random VAE samples. Keep
the original 1,000 accepted draws and the [seed-41 matrix](../20261204T113642Z-vae-seed41-matrix-01/README.md)
controls. Add 9,000 accepted draws from the same standard-normal prior,
epoch-45 DBMol decoder and 25 occupied slots. Draw seeds reuse the documented
formula in the original sampler with non-overlapping shard IDs 51 through 500,
20 accepted draws per shard. Repeat molecular identities may occur across
independent draws. Replace invalid, disconnected or undockable argmax outputs
using the original Vina acceptance and scoring settings.

For each accepted draw, compute the two relaxed 8-angstrom contact means with
Protenix seed 17. Score the hard graph with Protenix pocket-to-ligand iPAE
using 20 diffusion steps and seed 1717. Boltz-2 2.2.1 scores the same canonical
SMILES with the previous single-sequence settings, one 100-step structure
sample and three 100-step affinity samples. The final matrix contains the
five existing metrics with diagonal histograms. Keep the prior highlights.

Raw sampled arrays and predictions are under authorized scratch
`/work3/s235058/mosaic/20261204T113944Z-vae-prior-extra-9000-01`. The per-shard paths retain partial evidence and permit
resuming the same seed stream. Scheduler receipts, input hashes, the final
CSV and PNG are under `results/brd4/vae-prior-vina-contact/20261204T113944Z-vae-prior-extra-9000-01`. The CPU and GPU array elements are
matched by shard index. The final collector requires every shard and
checks the 9,000 added draw identities.

From the DTU HPC checkout root, after the seed-41 matrix exists:

```bash
bash 'results/releases/20261204T113944Z-vae-prior-extra-9000-01-source/experiments/brd4/vae-prior-vina-contact/hpc/submit_prior_extension.sh'
```

The submitter writes the exact bsub argv and scheduler responses. GPU groups
use the A100 and L40S queues with a limit of eight concurrent jobs per array.
This source preparation only checked syntax and saved identities.

## Submission

Accepted at 2026-12-04T11:53:20Z after the seed-41 matrix was verified. Job IDs and exact commands are under results/brd4/vae-prior-vina-contact/20261204T113944Z-vae-prior-extra-9000-01.

dock_a=30583205
predict_a=30583206
dock_b=30583207
predict_b=30583208
matrix=30583209

## Observed start

First A and B docking elements started at 11:53:22 and 11:53:54 UTC on 4 December 2026. Prediction jobs are gated by their matching docking shards and collector 30583209 is gated by both prediction arrays.

## Outcome

Verified at 2026-12-07T11:16:34Z. All 9,000 new samples had Vina and Protenix scores. Five Boltz conformer failures left 8,995 new affinity scores, and the original collector was pending with an invalid dependency. The [saved-only overlay](../20261207T111404Z-vae-10000-overlay-01/README.md) includes all available points.
