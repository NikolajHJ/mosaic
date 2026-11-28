# Rank-8 Krylov runs from the three matched starts

DTU V100 array 30459703 runs 75 iterations per arm on the same saved latents and occupied slots as the [full-Hessian array](multistart75.md). The seed mapping is identical in both arrays. Each element also runs the original independent SGD control at LR 4.64159. Both arms use the same original relaxed BRD4 objective, frozen model and pocket, starting radius of 0.5, and accepted-step, backtracking and hard-decode checks.

| Seed | Full Hessian | Rank-8 Krylov |
| ---: | --- | --- |
| 18 | 30447841[1] | 30459703[1] |
| 23 | 30447841[2] | 30459703[2] |
| 29 | 30447841[3] | 30459703[3] |

The Krylov arm starts its basis at the negative gradient and uses central directional differences at ±0.0025 latent L2. Each direction costs two native gradient evaluations, giving up to 16 probes per update and 1,200 per run. The dense reference uses 512 per update and 38,400 per run. The solver applies the original eigenvalue shift and trust-radius rule to the projected symmetric matrix, then uses that projected curvature for the predicted-loss gate. A zero gradient produces a zero move. If the basis stops expanding, the solver uses the rank it reached. Each accepted direction and the native probe evidence are saved.

Each pair requests one exclusive V100 for up to one hour, including setup and fresh completion scoring. The full-Hessian comparison uses L40S. Report hardware alongside wall time and use native scorer-call counts as the hardware-independent cost measure. Compare relaxed loss at equal update counts. The first directions can be compared by cosine at the common founder after both jobs save update 1. Subsequent loss trajectories can diverge as the optimizers visit different states. The earlier [Krylov benchmark](parallel-benchmark.md) supplied the rank choice.

DTU rejected an in-place queue switch. The initial L40S array 30459659 was canceled while all three elements were pending and before they wrote any run output. DTU accepted the replacement V100 array at 20:42 CET on November 28 with the same sealed command, settings and inputs. The launch uses `run500.sh … krylov8` under `~/dbmol-control/protenix-vae-hessian-krylov8-20261128a/`. DTU writes results to `/work3/s234818/mosaic/runs/20261128-vae-hessian-krylov8-01/initial-{1,2,3}/`. Both submission receipts and the hash-verified founder files are copied to `~/mosaic-artifacts/protenix-vae-hessian-krylov8-20261128a/`. The interactive comparison includes the new IDs on refresh.
