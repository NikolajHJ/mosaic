# Protenix and Nesso‑1 on a shared latent

Can rank-16 Newton improve a combined BRD4 objective more than SGD after 100 attempted updates? Seeds 18 and 29 reuse the saved valid starting molecules from the single-model studies. Both frozen scorers receive the same relaxed 25-slot molecule decoded from checkpoint 633116. Protenix supplies contact loss and Nesso‑1 supplies fixed-crop affinity loss. Lower values are better.

At each seed's founder, measure both native gradients with respect to the full 256-dimensional latent. For raw losses `P` and `N`, let `p` and `n` be their founder gradient norms. Both arms minimize the following loss.

```text
J = wP P + wN N
wP = 1 / 3.5
wN = (2.5 / 3.5) × p / n
```

The weighted Nesso‑1 gradient starts at 2.5 times the weighted Protenix gradient in norm. Their magnitudes sum to the original Protenix norm. The norm of their vector sum depends on their alignment. The weights are fitted once per founder and shared across both methods, all curvature probes and all trial scores. SGD uses LR 60, giving effective raw-gradient multipliers of `60 × wP` and `60 × wN`. Rank-16 Newton uses LR 328.47411 with the curvature of this same weighted objective.

Both arms start independently at the founder. Each gets 100 attempted updates, a maximum latent displacement of 0.5 and up to eight backtracking halvings. A fully rejected trial ladder retains the latent and consumes one attempt. Newton rebuilds the rank-16 block Krylov approximation at every update using 32 serial latent gradient probes at offsets of ±0.0025. Each probe calls both native models in sequence. Both clients use the same dedicated GPU through site-managed MPS. The SGD arm runs first.

| Seed | DTU job | GPU | Updates |
| --- | --- | --- | --- |
| 18 | `30568405[1]` | L40S 48 GB | 100 SGD and 100 rank-16 Newton |
| 29 | `30568408[3]` | A100 80 GB | 100 SGD and 100 rank-16 Newton |

The primary comparison is SGD minus Newton joint loss at attempt 100 within each seed. Both raw component losses are saved at every selected state. Each center records the two raw gradient norms, their weighted ratio, Nesso‑1's share of the sum of magnitudes, and the cosine between the component gradients. A separate endpoint evaluation measures the ratio after update 100. The report plots joint loss and shows the component losses and ratio at the selected update. [Live report](http://127.0.0.1:8798/#jointPairs)

The launcher is `run_timed_benchmark.sh ROOT OUTPUT MANIFEST joint joint paired 1`. The output root is `/work3/s234818/mosaic/runs/20261203-vae-joint25-01/`. Each seed has one shared `paired/contract.json` and separate `sgd/steps.jsonl` and `rank16/steps.jsonl` files. Local sources and receipts are in `~/mosaic-artifacts/protenix-vae-joint25-20261203a/`. The DTU control directory is `~/dbmol-control/protenix-vae-joint25-20261203a/`.
