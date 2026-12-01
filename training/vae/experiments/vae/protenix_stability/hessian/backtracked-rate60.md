# Clipping and backtracking at SGD learning rate 60

DTU job 30447510 compares 100 update attempts per arm from the same seed-17 founder and frozen checkpoint 633116 as the uncapped SGD 60 pair, job 30423636[8]. It uses the same relaxed BRD4 contact scorer, 25 occupied slots, finite-difference offsets of ±0.0025 and calibrated rates of 60 for SGD and 328.47411083182004 for damped Newton. The 256 × 256 Hessian is rebuilt each iteration using 512 gradient probes.

Each optimizer scales its direction by its learning rate before clipping the resulting latent L2 displacement. Both start with a radius of 0.5. Each arm independently tries the full clipped step, then halves down to 1/256. Acceptance requires a measured relaxed loss decrease greater than 10⁻⁷. Hard graph validity and predicted loss are recorded. The radius doubles on acceptance, up to 0.5, and quarters when the entire ladder fails, down to 10⁻⁶. A failed ladder retains the current latent and counts as an iteration. The Hessian solve retains the damping rule from the uncapped pair.

The comparison uses one exclusive L40S for up to nine hours, including setup and trial scores. The maximum budget is 53,202 native calls including founder setup. The archived 225-second construction benchmark implies about 6.3 hours for 100 Hessians. Results can be compared by relaxed-loss change, stalled updates, realized displacement, backtracking scales and uphill trials.

On November 28, 2026 at 09:59 CET, the job was queued. The sealed job uses `run_fixed.sh` with `backtracked` and the [rate plan](backtracked-rate-plan.json) in `~/dbmol-control/protenix-vae-backtrack60-20261128a/`. The trajectory writes to `/work3/s234818/mosaic/runs/20261128-vae-backtrack60-01/`. The local launch files and submission receipt are in `~/mosaic-artifacts/protenix-vae-backtrack60-20261128a/`. [Interactive run view](http://127.0.0.1:8797/?run=backtrack60#trajectory)

## Three independent starts

The seed-17 pair finished all 100 iterations at relaxed contact loss −0.50368 for the Hessian and −0.23861 for SGD. To test repeatability, these new pairs use the byte-identical saved founders from the [75-update comparison](multistart75.md). Every pair runs the exact LR 60 rate plan for 100 iterations per arm. The Hessian and SGD share the seed's latent and occupied slots. Each job budgets up to 53,202 native scorer calls including founder setup.

| Seed | DTU job | GPU profile | Wall limit |
| ---: | --- | --- | ---: |
| 18 | `30466025[1]` | `l40s-48gb-v1` | 9 h |
| 23 | `30466026[2]` | `v100-32gb-v1` | 12 h |
| 29 | `30466027[3]` | `a40-48gb-v1` | 12 h |

DTU accepted all three jobs at 09:59 CET on November 29, 2026. The three profiles use one GPU in exclusive-process mode per pair and the same scalar native scorer. Device differences can affect numerical replay. The sealed launcher uses `run_fixed.sh` with `backtracked-multistart` in `~/dbmol-control/protenix-vae-backtrack60-multistart-20261129a/`. Its snapshot and submission receipts are copied to `~/mosaic-artifacts/protenix-vae-backtrack60-multistart-20261129a/`. The three trajectories write to `/work3/s234818/mosaic/runs/20261129-vae-backtrack60-multistart-01/initial-{1,2,3}/` in seed order.

On December 1, seed 23 exited after saving 13 updates in both arms. The Hessian and SGD relaxed losses at update 13 were −0.26694 and −0.22916. The exit log did not identify a cause. Job `30501911[2]` resumes at update 14 using the same sealed launcher, validated trajectory prefix, and V100 PCIe 32 GB profile. [Retry budget and receipts](compute-time.md#december-1-retries)
