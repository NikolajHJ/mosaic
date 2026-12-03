# BRD4 optimizer comparisons by attempted update

The seed-17 benchmark now uses 100 attempted updates per method. The founder is update 0. A rejected trial ladder retains the previous latent and consumes one update. The report compares losses at the selected update and defaults to the latest shared update among methods with saved steps. A missing score appears as a dash. [Live comparison](http://127.0.0.1:8798/#optimizer-updates)

| Scorer | Method | Archived updates | Source for the 100-update comparison |
| --- | --- | ---: | --- |
| Protenix | Rank 16, batch 4 | 89 | Fresh V100 run `30555523[1]` |
| Protenix | Full damped Newton, batch 4 | 6 | Fresh A100 run `30555524[2]` |
| Protenix | SGD | 538 | First 100 saved updates |
| Protenix | L-BFGS | 580 | First 100 saved updates |
| Protenix | Rank 16 with reuse | 145 | First 100 saved updates |
| Nesso‑1 | Rank 16, serial | 37 | Fresh L40S run `30555525[1]` |
| Nesso‑1 | SGD | 275 | First 100 saved updates |

The three shorter archives contain scores and decoded molecules at each update. Only the founder has a saved latent, so each new run starts there. The scorer, founder, learning rates, probe width, clipping and backtracking match the corresponding archive. The Protenix rank-16 rerun moves from A100 to V100. Its numerical trajectory may differ. The report displays the archived prefix until the replacement reaches at least the same number of updates, then displays the new trajectory in full. At update 37 the archived Nesso‑1 rank-16 run had relaxed affinity loss 0.34991 and SGD had 0.45453.

The new output root is `/work3/s234818/mosaic/runs/20261202-vae-update100-01`. The control directory is `~/dbmol-control/protenix-vae-update100-20261202a` and the local snapshot and receipts are in `~/mosaic-artifacts/protenix-vae-update100-20261202a`.

## Nesso‑1 paired seed replication

The seed-17 comparison finished at 0.34905 for rank-16 Newton and 0.45415 for SGD after 100 attempts. The follow-up tests the same optimizers on the saved initializations for seeds 18, 23 and 29. These were the first three distinct valid decodes in the original Protenix founder panel. The seeds were fixed before testing their Nesso‑1 Newton outcomes.

| Seed | Rank-16 Newton | SGD |
| --- | --- | --- |
| 17 | Completed on L40S, serial probes | Completed on A100, 0.45415 |
| 18 | `30564477[1]`, A100 80 GB, two probes per batch | Completed on A100, 0.49110 |
| 23 | `30564478[2]`, L40S, serial probes | `30564479[2]`, L40S |
| 29 | `30564480[3]`, A100 80 GB, two probes per batch | Completed on A100, 0.20026 |

Each pair uses the identical saved 256-dimensional latent, frozen VAE checkpoint and founder-derived Nesso‑1 crop. The SGD and Newton rates in scaled loss units are 60 and 328.47411. The founder-gradient calibration follows the seed-17 protocol. Both arms clip the proposed latent L2 displacement to a maximum of 0.5 and try up to eight halvings. A rejected ladder keeps the latent and counts once toward the 100 attempts. The primary comparison is SGD minus Newton raw relaxed affinity loss at update 100 for each seed. The report also shows losses at the latest shared update while runs are in progress. [Paired seed report](http://127.0.0.1:8798/#nessoPairs)

Each Newton update rebuilds the same rank-16 approximation. Probe batching changes how the 32 native gradient evaluations are scheduled. Width two previously exhausted memory on all three 48 GB L40S attempts. The new width-two jobs request 80 GB A100s and record the founder loss and gradient checks against scalar scoring. If a batched gradient exhausts CUDA memory, the job records the error, retains the partial attempt, and starts a fresh 100-update scalar run from the same founder in `serial-retry/`. Earlier V100 trials exhausted memory on a single gradient.

The command is `run_timed_benchmark.sh ROOT OUTPUT MANIFEST nesso replication METHOD WIDTH` with indices 1, 2 and 3 for seeds 18, 23 and 29. The receipts and source snapshot are under `~/dbmol-control/protenix-vae-nesso-seeds100-20261203a/` and locally under `~/mosaic-artifacts/protenix-vae-nesso-seeds100-20261203a/`. The DTU output root is `/work3/s234818/mosaic/runs/20261203-vae-nesso-seeds100-01/`. The two existing SGD controls came from `20261130-vae-timed20-01/nesso100/` and completed all 100 attempts with matching founder, checkpoint, rates and clipping radius.

## Original 20-minute protocol

The original comparison started all three methods from the same seed-17 latent and frozen VAE checkpoint 633116. Rank-16 Krylov and full damped Newton used four gradient probes per native batch. SGD used the negative gradient. All three used loss-only backtracking and a maximum latent L2 displacement of 0.5. The timer started after warmup and model loading. The worker saved completed updates.

| Scorer | DTU array | Index 1 | Index 2 | Index 3 |
| --- | --- | --- | --- | --- |
| Protenix-Tiny | `30488871` | Rank 16 batch 4 | Full Hessian batch 4 | SGD |
| Nesso‑1 | `30489002` | Rank 16 batch 4 | Full Hessian batch 4 | SGD |

Both original arrays requested one exclusive A100 per element with a 40-minute allocation covering setup, the 20-minute benchmark and teardown. Protenix reports relaxed contact loss and Nesso‑1 reports raw fixed-crop predicted affinity loss.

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

## L-BFGS and curvature reuse on Protenix

DTU array `30490184[1–2]` adds two seed-17 arms to the 20-minute A100 comparison. The sealed scorer, founder, checkpoint, step cap of 0.5 and loss-only backtracking match the existing fresh rank-16 and SGD controls in `30488871[1,3]`. Both new arms reserve 40 minutes per element for startup, timed optimization and teardown.

Index 1 uses L-BFGS with ten positive-curvature history pairs and scale 60 until a usable pair is available. It updates the approximation from the displacement and gradient change between accepted states. The search starts from the full proposed L-BFGS step before clipping and backtracking.

Index 2 uses rank-16 batch-4 curvature rebuilt every five updates or immediately after a fully rejected ladder. The projected Newton solve uses the current gradient and the same damping and rate as fresh rank 16. The gradient component outside the cached basis uses the SGD learning rate of 60. Each saved record includes rebuild age, probe calls, clipping and accepted backtracking scale.

The new output root is `/work3/s234818/mosaic/runs/20261130-vae-timed20-alternatives-01/`. The sealed source, capacity receipt and submission receipt are in `~/mosaic-artifacts/protenix-vae-timed20-alternatives-20261130a/`. At submission both new arms were pending. The matched fresh rank-16 control finished 89 updates at relaxed contact loss −0.60905, with the final update saved at 1195.4 seconds. The matched SGD control was still pending.

## Nesso‑1 with serial gradient probes

The original Nesso‑1 rank-16 and full Hessian batch-4 arms ran out of CUDA memory on a 40 GB A100 during warmup, before saving an update. The original seed-17 SGD control finished at raw affinity loss 0.45319 from 0.49911, with 275 attempted updates. Its gradient calibration multiplier was 0.37798.

DTU array `30495084[1–2]` retries rank 16 and full Hessian from the same Nesso‑1 seed-17 founder, using the existing scalar native gradient path for each probe. The scorer, loss scaling, clipping, backtracking and 20-minute optimizer budget match the original timed pilot. A rank-16 build needs 32 serial probes and a dense build needs 512. The median SGD center took 1.098 seconds over 275 updates, giving probe-only estimates of 0.59 and 9.37 minutes per build. Both elements request an exclusive A100 and a 40-minute allocation. Both were pending at submission. The original 100-update batch-2 studies retain their original job dependencies.

The retry output root is `/work3/s234818/mosaic/runs/20261130-vae-timed20-nesso-serial-01/`. Its sealed source and receipts are in `~/mosaic-artifacts/protenix-vae-timed20-nesso-serial-20261130a/`.

## December 1 retries

The original serial Nesso pilots, rank-16 reuse arm and three longer SGD jobs exited on `n-62-18-8` with a temporary execution home before saving output. The new timed A100 jobs and the SGD jobs use eligible 40 GB PCIe hosts. The long dense array can also use eligible 80 GB A100 hosts and excludes the failed host.

| Study | DTU retry | Startup |
| --- | --- | --- |
| Clipped Protenix seed 23 | `30501911[2]` | Resume at update 14 on a 32 GB V100 PCIe |
| Protenix rank-16 reuse | `30501913[2]` | 20 minutes on an A100 |
| Nesso‑1 serial rank 16 and full Hessian | `30501915[1–2]` | 20 minutes each on an A100 |
| Nesso‑1 SGD, three seeds | `30501916[1–3]` | 100 updates each on an A100 |
| Nesso‑1 rank-16 batch 2, three seeds | `30501943[1–3]` | After the serial rank-16 pilot saves an update and shuts down cleanly |
| Nesso‑1 full Hessian batch 2, three seeds | `30501944[1–3]` | After the serial full-Hessian pilot saves an update and shuts down cleanly |

Work3 admission measured 4.72 GiB free under the 100 GiB quota. The estimated remaining writes are budgeted at 320 MiB across all 13 jobs, with 128 MiB for seed 23 and 16 MiB for each compact trajectory. Each launcher requires 3.5 GiB plus its own budget to be free at startup. Reservations, source hashes and scheduler receipts are in `~/mosaic-artifacts/protenix-vae-retries-20261201a/`. All retry outputs use their existing paths.

On December 2, the three Nesso‑1 SGD arms were tried on 32 GB V100s. All three exhausted GPU memory on their first scalar gradient and saved zero updates. The A100 replacements are `30532850[1,3]` and `30532825[2]`. The three unstarted Nesso‑1 batch-2 rank-16 arms returned to L40S as `30532826[1–3]`, with their serial-pilot dependency. The four moved-job receipts retain the V100 attempts and their replacements. The timed arms retain matched A100 hardware, and the 100-update full Hessian stays on A100 due to the demonstrated scalar memory use and the V100 queue's 24-hour limit.

The exploratory follow-up prioritizes shorter queues. Protenix rank-16 reuse moved to V100 as `30533021[2]` using the same 20-minute timer. Its result has a different GPU from the prior A100 controls. Nesso‑1 uses rank-16 for the remaining curvature trials. The 20-minute serial rank-16 pilot `30533032[1]` and the dependent batch-2 array `30533033[1–3]` use the standard exclusive L40S profile. The remaining full-Hessian pilot and three full-Hessian trajectories were retired before starting. The three Nesso‑1 SGD comparisons remain queued on A100. Rank 16 reduces the probe count from 512 to 32. The batch-2 peak memory still needs an allocated run observation.
