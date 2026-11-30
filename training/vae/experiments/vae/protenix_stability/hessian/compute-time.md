# Loss versus compute time on BRD4

The 20-minute comparison starts all three methods from the same seed-17 latent and frozen VAE checkpoint 633116. Rank-16 Krylov and full damped Newton use four independent gradient probes per native batch. SGD uses the negative gradient. All three use loss-only backtracking and a maximum latent L2 displacement of 0.5. Warmup and model loading precede the timer and are recorded separately. A trial or incomplete curvature build at the deadline cannot become a committed point. The plots retain the latest completed loss through the cutoff.

| Scorer | DTU array | Index 1 | Index 2 | Index 3 |
| --- | --- | --- | --- | --- |
| Protenix-Tiny | `30488871` | Rank 16 batch 4 | Full Hessian batch 4 | SGD |
| Nesso‑1 | `30489002` | Rank 16 batch 4 | Full Hessian batch 4 | SGD |

Both arrays request one exclusive A100 per element with a 40-minute allocation covering setup, the 20-minute benchmark and teardown. The plot uses optimizer wall time. Protenix reports relaxed contact loss and Nesso reports raw fixed-crop predicted affinity loss, each on its own axis. [Compute-time report](http://127.0.0.1:8797/#compute-time)

## Nesso‑1 at 100 updates

The archived Nesso–Protenix blend used first-order latent gradients. The new study applies each optimizer independently to Nesso’s differentiable affinity score, starting from saved seeds 17, 18 and 29. Every element uses clipping and backtracking for 100 attempted updates. Curvature probes use true batches of two. Rank 16 keeps its four-direction blocks and splits each block's probes into pairs. The native scorer freezes the founder-derived reference features and affinity crop.

For each seed measure Nesso’s latent gradient norm at its founder. Use the saved Protenix LR60 first-center norm from the byte-identical founder as the reference. If `s = ||g_Protenix|| / ||g_Nesso||`, multiply the optimization objective by `s` and retain the reference SGD and Newton learning rates of 60 and 328.47411083182004 in normalized units. This gives SGD an effective raw-score learning rate of `60 × s`. The Hessian and its gradient scale together, so the curvature floor is applied in the normalized units. The plot and saved step scores use the original Nesso scale.

| Method | DTU array | GPU | Limit | Prerequisite |
| --- | --- | --- | --- | --- |
| Rank 16 batch 2 | `30489003[1–3]` | L40S | 3 h | Successful rank-16 timed pilot |
| Full Hessian batch 2 | `30489004[1–3]` | A100 | 18 h | Successful full-Hessian timed pilot |
| SGD | `30489005[1–3]` | A100 | 50 min | Successful SGD timed pilot |

Array indices 1, 2 and 3 correspond to seeds 17, 18 and 29. A100 and L40S runs record the hardware in their contracts. The timed comparisons use A100 for all methods. The longer runs were distributed across queues and compare equal update budgets.

The sealed launcher is `run_timed_benchmark.sh`. The DTU output root is `/work3/s234818/mosaic/runs/20261130-vae-timed20-01/`. Local source, submission receipts and storage admission are in `~/mosaic-artifacts/protenix-vae-timed20-{protenix,nesso}-20261130a/`. Each method writes its replayed founder, setup time, calibration, committed scores and shutdown receipt.
