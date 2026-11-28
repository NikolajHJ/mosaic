# Parallel Hessian probes and cheaper directions

The scalar native bridge waits for one probability-gradient response at a time. A benchmark-only worker adds batches of 2 and 4 independent probes under one JAX vectorized evaluation. The comparison retains the frozen seed-17 decoder, checkpoint 633116, the same 25 occupied slots, Protenix pocket and relaxed BRD4 contact loss. The decoder and its pullbacks are evaluated individually in Python. This isolates batching in the native scorer.

The GPU benchmark times the 512 serial founder probes and repeats the full construction at each batch width on the same GPU. It reports first-batch time separately, plus steady construction time, matrix disagreement and direction cosine. Parallel batching retains all 512 scorer evaluations. The independent CPU screen tests how many matrix-vector products are needed to reproduce the direction, and the GPU run tests whether fresh finite differences and actual endpoint scores preserve the result.

For the approximation, start a Krylov subspace at the negative gradient, add one orthogonalized direction per curvature product, then solve a symmetrized damped Newton system restricted to that subspace. Ranks 4, 8 and 16 take 8, 16 and 32 fresh gradient calls respectively, compared with 512 for the full matrix. This approximates the direction in 256 dimensions without restricting the latent to a fixed coordinate subset. The native panel tests saved centers before updates 1, 8 and 80 and scores proposed step lengths 0.01, 0.05 and 0.125 once for each method.

| DTU job | Scope | Allocation |
| --- | --- | --- |
| 30433571 | Archived-matrix screen | 1 CPU slot for up to 5 min |
| 30433570 | Native gradient batching and fresh direction panel | 1 exclusive A100 for up to 45 min |

Both jobs run `run_benchmark.sh` with the sealed overlay in `~/dbmol-control/protenix-vae-hessian-benchmark-20261127a/`. Results are in `/work3/s234818/mosaic/runs/20261127-vae-hessian-benchmark-01/` with receipts and collected results in `~/mosaic-artifacts/protenix-vae-hessian-benchmark-20261127a/` on the workstation. The GPU budget is at most 1,687 native evaluations, including the warmups. The A100 was selected to allow memory headroom for simultaneous probes.

The CPU job screened every fourth committed Hessian center through update 185, for 47 centers. The rank-8 approximation had median cosine 0.999996 and minimum 0.9190 against the full damped direction. Rank 4 had median 0.9570 and minimum 0.5573. SGD had median 0.4306. Reusing the previous sampled Hessian had median 0.7299 across 46 centers, with a minimum of −0.2157. This uses products of saved symmetric matrices. The matrix-based results measure direction agreement on previously visited states.

## A100 result on November 28

Job 30433570 completed at 00:11 CET on one A100 80GB PCIe. The worker shut down gracefully after 665 seconds. Serial took 203.70 seconds for 512 probes. Batch sizes 2 and 4 took 157.42 and 152.27 seconds, or 1.29× and 1.34× the serial throughput. Their first batches took 24.67 and 29.17 seconds respectively, including compilation. These are measured wall times from one allocation and workloads with different gradient accuracy.

The scalar A100 gradients showed a numerical discrepancy. At the founder, averaging the probed derivative of each perturbed coordinate and comparing to the corresponding central loss difference gave 50.76% relative vector error for the scalar A100 path, versus 0.27% for either batch width and 0.25% for the archived L40S path. The two batched Hessians differed by 0.037% in relative Frobenius norm and both differed from the archived L40S matrix by 0.795%, with damped-direction cosine 0.999998 under the same archived gradient. The scalar A100 Hessian's Frobenius norm was 297.71, compared with 12.58 in the archived and batched results. The scalar discrepancy's source remains unresolved. The four active uncapped jobs' first Hessians agreed with the archived founder matrix to within 0.795%.

The live rank-8 check used the affected scalar A100 path. Its timings were 6.38–6.89 seconds for 16 probes, its direction cosines against the saved-Hessian reference were 0.110, 0.641 and 0.420, and it lowered relaxed loss on two of nine equal-length endpoint trials. These observations do not settle whether the approximation preserves the full-Hessian benefit when both paths use accurate gradients. The local evidence folder contains the original native JSON records and `native/archive-comparison.json`.
