# Repeat the independent-step comparison at three new starts

Seed 17's original Hessian run ended at relaxed BRD4 contact loss −0.48891 after 188 iterations. Its final canonical molecule first appeared at iteration 19 and persisted from iteration 41, when relaxed loss was −0.46196. Relaxed loss reached −0.47409 at iteration 75. The replication uses the original run's first 75 iterations as its reference.

DTU CPU job 30447833 reproduced the saved seed-17 latent and decoded labels exactly. It then applied the same standard-normal sampler, initial top-25 occupancy policy and frozen checkpoint 633116 to seeds in increasing order from 18. It selected the first three distinct RDKit-valid canonical molecules, at seeds 18, 23 and 29. The screen used no contact scores. Both optimizers in each pair share the same latent and occupied slots.

| Seed | GPU job | Planned updates per optimizer |
| ---: | --- | ---: |
| 18 | 30447841[1] | 75 |
| 23 | 30447841[2] | 75 |
| 29 | 30447841[3] | 75 |

These jobs use the original [independent-step protocol](trajectory500.md). SGD uses LR 4.64159. Newton solves use a fresh full Hessian with 512 probes at offsets of ±0.0025 per iteration and the original spectral damping rule. Both arms independently backtrack, with a radius starting at 0.5 and the original predicted descent, validity and measured loss acceptance gates. The objective, temperature, chemistry schedule, noise setting and native BRD4 scoring context are those of the reference run. The runner preserves the original hard-graph readout and completion panel.

Each pair reserves one exclusive L40S for up to seven hours. At the reference construction time of 225 seconds, 75 Hessians take about 4.7 hours before setup, line-search trials and final scores. For each initialization, compare relaxed loss by steps 41 and 75, change from its own founder, and whether it reaches the reference Hessian losses by those budgets. Compare against the paired SGD trace from the same founder. Record canonical identity changes independently of relaxed loss.

DTU accepted the array at 10:47 CET on November 28, 2026. All three elements were queued at the first check. The sealed launch is `run500.sh … multistart` under `~/dbmol-control/protenix-vae-hessian-multistart-20261128a/` with the selected latent blocks and matched hashes in `founders/`. Step records are under `/work3/s234818/mosaic/runs/20261128-vae-hessian-multistart-01/initial-{1,2,3}/`. The launch receipt and the prescoring founder manifest are copied to `~/mosaic-artifacts/protenix-vae-hessian-multistart-20261128a/`. [Interactive comparison](http://127.0.0.1:8797/#replication)
