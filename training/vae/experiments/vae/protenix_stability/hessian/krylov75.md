# Rank-8 Krylov runs from the three matched starts

The three DTU jobs run 75 iterations per arm on the same saved latents and occupied slots as the [full-Hessian array](multistart75.md). Each job also runs the original independent SGD control at LR 4.64159. Both arms use the same original relaxed BRD4 objective, frozen model and pocket, starting radius of 0.5, and accepted-step, backtracking and hard-decode checks.

| Seed | Full Hessian | Rank-8 Krylov | Krylov GPU |
| ---: | --- | --- | --- |
| 18 | 30447841[1] | 30459703[1] | V100 |
| 23 | 30447841[2] | 30460986[2] | A100 |
| 29 | 30447841[3] | 30460987[3] | A40 |

The Krylov arm starts its basis at the negative gradient and uses central directional differences at ±0.0025 latent L2. Each direction costs two native gradient evaluations, giving up to 16 probes per update and 1,200 per run. The dense reference uses 512 per update and 38,400 per run. The solver applies the original eigenvalue shift and trust-radius rule to the projected symmetric matrix, then uses that projected curvature for the predicted-loss gate. A zero gradient produces a zero move. If the basis stops expanding, the solver uses the rank it reached. Each accepted direction and the native probe evidence are saved.

Each pair requests one exclusive GPU for up to one hour, including setup and fresh completion scoring. The full-Hessian comparison uses L40S. Report hardware and native batch width alongside wall time and logical scorer-call counts. Seed 23 uses the width-two A100 path from the [gradient benchmark](parallel-benchmark.md). It sends each graph in two identical batch lanes and returns one lane to the optimizer. The logical probe budget remains 16 per update with two native batch lanes per probe. Compare relaxed loss at equal update counts. The first directions can be compared by cosine at the common founder after both jobs save update 1.

DTU rejected an in-place queue switch. The initial L40S array 30459659 was canceled before any element started and replaced by V100 array 30459703 at 20:42 CET. At 23:16 CET, the still-pending seeds 23 and 29 moved to A100 and A40. A10's eligible host was under an advance reservation, while both running A40 jobs had wall-time limits near 00:21 CET. All three jobs were pending at the post-submission check.

V100 and A40 use the sealed `krylov8` runner under `~/dbmol-control/protenix-vae-hessian-krylov8-20261128a/`. A100 uses `krylov8-batched` in the separate `protenix-vae-hessian-krylov8-a100-20261128a` control directory with byte-identical founder files. All results go to `/work3/s234818/mosaic/runs/20261128-vae-hessian-krylov8-01/initial-{1,2,3}/`. The latest receipts are in the identically named directories under `~/mosaic-artifacts/`. The [interactive comparison](http://127.0.0.1:8797/#replication) uses the new IDs on refresh.

## First results on November 29

| Seed | GPU | Updates | Krylov relaxed loss | SGD relaxed loss | Median build | Job wall time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 23 | A100 | 75/75 | −0.24452 | −0.23984 | 8.83 s | 25 min 59 s |
| 29 | A40 | 75/75 | −0.40076 | −0.34685 | 9.41 s | 26 min 18 s |

Both jobs completed successfully with 16 logical gradient probes per update. Seed 23 accepted 10 Krylov moves, with its last move at iteration 17. Seed 29 accepted 42, with its last move at iteration 50. The first directional loss-derivative discrepancy was 0.37% on A100 and 2.89% on A40. Median discrepancies across all updates were about 80% on both, including repeated centers on stalled steps. The relaxed losses are direct native endpoint scores and the late derivative discrepancies limit claims about curvature accuracy.

At 01:32 CET the same-seed full-Hessian references for seeds 23 and 29 were queued, as was the V100 Krylov run for seed 18.
