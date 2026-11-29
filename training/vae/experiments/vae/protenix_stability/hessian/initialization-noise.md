# Short LR 60 initialization perturbation test

Do nearby latents return toward the clean trajectory more readily under damped Newton or under SGD? The reference is the [completed seed-17 LR 60 pair](backtracked-rate60.md), with checkpoint 633116 and the frozen relaxed BRD4 contact scorer. The test adds noise once to the initial latent. Both optimizers in each pair receive the identical resulting FP32 latent and the clean founder's fixed 25-slot mask.

CPU job `30467621` sampled unit-normalized Gaussian directions with RNG seed 29017. The first two draws were valid at both tested L2 radii, 0.025 and 0.10. No contact score was used during preparation. All four perturbed latents retained the clean founder's decoded structure. Each pair runs six updates with the original rates, 0.5 maximum radius and eight backtracking halvings. The clean control contributes its first six saved updates. The new GPU budget is 24 full Hessians, or 12,288 finite-difference probes, plus center and backtracking scores.

| Direction | Initial L2 radii | DTU job elements | GPU profile | Wall limit per pair |
| --- | --- | --- | --- | ---: |
| Draw 1 | 0.025 and 0.10 | `30467622[1]`, `30467622[2]` | `l40s-48gb-v1` | 45 min |
| Draw 2 | 0.025 and 0.10 | `30467623[3]`, `30467623[4]` | `v100-32gb-v1` | 55 min |

For each method, compare perturbed and clean latents at the same update. The ratio of their L2 separation to the injected L2 reports contraction below one and amplification above one. The paired relaxed-loss gap and decoded-structure agreement show whether latent separation translates into a different outcome. The protocol measures short-horizon sensitivity around one founder. Each direction uses one GPU family for both radii, and the V100 direction is compared with the original L40S clean run.

The launcher runs `run_fixed.sh` in `backtracked-multistart` mode with a six-update rate plan. The sealed code, prepared founder blocks and receipts are under `~/dbmol-control/protenix-vae-initial-noise-20261129a/`. A local copy is under `~/mosaic-artifacts/protenix-vae-initial-noise-20261129a/`. The GPU traces are written to `/work3/s234818/mosaic/runs/20261129-vae-initial-noise-01/initial-{1,2,3,4}/`. CPU job `30467624` runs [initialization_noise.py](initialization_noise.py) after the GPU jobs end and writes `noise-comparison.json` at the run root.
