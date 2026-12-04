# Does blending improve the score of valid decoded molecules?

DTU accepted four independent jobs on 4 December 2026. Each requests one exclusive 32 GB V100. The scheduler limits below exclude queue time.

| Case | Job | Limit |
|---|---|---|
| Fixed-latent screen | 30580942 | 30 min |
| Seed 17 | 30580943 | 135 min |
| Seed 18 | 30580944 | 135 min |
| Seed 29 | 30580945 | 135 min |

## Readouts

Compare the best valid argmax contact loss within each method and seed. Lower is better. Check the best valid SMILES first seen after update 30, the number of distinct valid molecules and endpoint validity. The best score can belong to the shared prefix. An invalid graph can receive a contact score but cannot count as a valid discovery. These scores measure model predictions.

The screen replays 33 saved rank-16 latents (updates 0 through 100 every 10 steps on the three seeds) and six cooled endpoints (SGD and Newton on prior draws 2101–2103). It compares hard fractions 0, 0.5, 0.8 and 0.95 with pure argmax and temperature 0.35. It checks label identity and records the warm replay discrepancy. The six cooled endpoints are invalid. Report them separately.

## Optimization

Use the archived valid starting points, frozen VAE update 633116, all 256 latent coordinates, 25 occupied slots and the original fixed Protenix BRD4 context. There is no chemical repair or validity gate. Compare SGD (LR 60) and damped block Krylov Newton (rank 16, batch 4, LR 328.47411). Both use a maximum latent norm of 0.5, an adaptive radius and up to eight backtracking halvings. Count 100 attempted updates per arm and record accepted moves separately.

Within each method the control and treatment share the first 30 updates, including the adaptive radius. The control stays soft. The treatment linearly increases the one-hot weight from zero at 30 to 0.8 at 100 for atoms, charges and bonds. Temperature stays at 1. Sharing the prefix gives 340 physical iterations per seed.

For hard weight a, use (1−a) times the soft probabilities plus a times their detached one-hot labels. Hold the labels at the center fixed for the 32 gradient probes (central difference spacing ±0.0025). Multiply the gradient and projected curvature by 1/(1−a) before damping to compensate for the explicit soft weight. The scorer's sensitivity can still change. Backtracking recomputes the candidate's own labels and requires improvement over the center at the **same** weight. The local curvature cannot predict jumps when labels switch.

Track both mixed and original soft losses against the hard loss at every update. Increasing the hard weight can narrow the mixed gap mechanically. The fixed-latent screen measures that effect. Three selected valid starts limit generalization to arbitrary prior draws.

## Files

DTU outputs go under `/work3/s234818/mosaic/runs/20261204-vae-hardmix-01`. Read `screen/replay.json` and `seed-*/comparison.json`. Each best update indexes the saved latent in `founder.json` or the arm's `step-NNNN.json`.

The source bundle, manifest and receipts with exact scheduler arguments are in `~/dbmol-control/protenix-vae-hardmix-20261204a` on DTU and `~/mosaic-artifacts/protenix-vae-hardmix-20261204a` locally. Manifest SHA-256 is `61f138f976501b7deb9809ff251b2fed4ac77991bcfd48ba88bc44decab8be2e`. Each launch checks storage for a 64 MiB output allowance and 3.5 GiB reserve. Check existing jobs and outputs before retrying.
