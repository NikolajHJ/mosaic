# Parallel Hessian probes and cheaper directions

The scalar native bridge waits for one probability-gradient response at a time. A benchmark-only worker adds batches of 2 and 4 independent probes under one JAX vectorized evaluation. The comparison retains the frozen seed-17 decoder, checkpoint 633116, the same 25 occupied slots, Protenix pocket and relaxed BRD4 contact loss. The decoder and its pullbacks are evaluated individually in Python. This isolates batching in the native scorer.

The GPU benchmark times the 512 serial founder probes and repeats the full construction at each batch width on the same GPU. It reports first-batch time separately, plus steady construction time, matrix disagreement and direction cosine. Parallel batching retains all 512 scorer evaluations. The independent CPU screen tests how many matrix-vector products are needed to reproduce the direction, and the GPU run tests whether fresh finite differences and actual endpoint scores preserve the result.

For the approximation, start a Krylov subspace at the negative gradient, add one orthogonalized direction per curvature product, then solve a symmetrized damped Newton system restricted to that subspace. Ranks 4, 8 and 16 take 8, 16 and 32 fresh gradient calls respectively, compared with 512 for the full matrix. This approximates the direction in 256 dimensions without restricting the latent to a fixed coordinate subset. The native panel tests saved centers before updates 1, 8 and 80 and scores proposed step lengths 0.01, 0.05 and 0.125 once for each method.

| DTU job | Scope | Allocation |
| --- | --- | --- |
| 30433571 | Archived-matrix screen | 1 CPU slot for up to 5 min |
| 30433570 | Native gradient batching and fresh direction panel | 1 exclusive A100 for up to 45 min |

Both jobs run `run_benchmark.sh` with the sealed overlay in `~/dbmol-control/protenix-vae-hessian-benchmark-20261127a/`. Results are in `/work3/s234818/mosaic/runs/20261127-vae-hessian-benchmark-01/` with receipts and collected results in `~/mosaic-artifacts/protenix-vae-hessian-benchmark-20261127a/` on the workstation. The GPU budget is at most 1,687 native evaluations, including the warmups. The A100 queue had eligible hosts with idle GPUs and permits the memory requested for batching.

The CPU job screened every fourth committed Hessian center through update 185, for 47 centers. The rank-8 approximation had median cosine 0.999996 and minimum 0.9190 against the full damped direction. Rank 4 had median 0.9570 and minimum 0.5573. SGD had median 0.4306. Reusing the previous sampled Hessian had median 0.7299 across 46 centers, with a minimum of −0.2157. This uses products of saved symmetric matrices. The matrix-based results measure direction agreement on previously visited states.
