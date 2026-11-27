# Calibrated proportional learning rates on BRD4

DTU arrays `30423040[1–5]` and `30423153[6–7]` test seven pairs of constant learning rates for 200 iterations on the seed-17 founder with frozen VAE checkpoint 633116 and frozen Protenix-Tiny. Both methods minimize relaxed BRD4 contact loss on the original 25 occupied slots. The five fixed-length jobs exited before completing an iteration. The two longer backtracked runs continue independently of this sweep.

## Direction-norm calibration

We used the saved pre-update Hessian centers from iterations 1–100 of the independent study and 1–45 of the coupled study, validated the source matrix hashes, and removed duplicate FP32 latents within each study. This left 100 and 42 observations respectively. Both directions were evaluated at each identical center. Each trajectory contributes half the weight when matching arithmetic mean step lengths. The shared founder appears in each trajectory. These trajectories visited points selected by backtracking and may cover a different region from an unchecked trajectory.

| Source trajectory | Direction | Mean norm | 10th percentile | Median | 90th percentile |
| --- | --- | ---: | ---: | ---: | ---: |
| Independent | Negative gradient | 0.75086 | 0.05190 | 0.10371 | 2.96387 |
| Independent | Damped Newton | 0.10006 | 0.00489 | 0.00697 | 0.16654 |
| Coupled | Negative gradient | 0.31639 | 0.27563 | 0.29204 | 0.35565 |
| Coupled | Damped Newton | 0.09489 | 0.03714 | 0.04187 | 0.09958 |

Each Newton solve uses the symmetric dense finite-difference Hessian and the smallest diagonal shift that places its least eigenvalue at or above the larger of 0.5 and 0.001 times its spectral radius. The absolute floor approximates the curvature remaining after damping in the earlier founder trust-region solve. With the trust radius removed, using only the earlier relative floor gave a founder step norm of about 26.16 at unit LR. The 0.5 floor gives about 0.5002. This regularizes the matrix while allowing the update length to depend on the full current gradient and Hessian.

The trajectory-balanced means were 0.533624 for the gradient and 0.097473 for damped Newton. Multiplying each SGD rate by their ratio of 5.4745685 gives equal predicted arithmetic mean lengths on this calibration set. The median ratio of gradient norm to Newton norm at individual centers was 12.52 in the independent run and 6.97 in the coupled run. At the founder alone the gradient norm was 0.3571 and the Newton norm was 0.5002. The matched means apply to the reference distribution. Early moves and realized averages after the arms diverge can differ substantially. [Full-precision calibration](rate-plan.json) · [Calibration code](calibrate_rates.py)

| Array index | SGD LR | Hessian LR | Calibration mean L2 for either arm |
| ---: | ---: | ---: | ---: |
| 1 | 0.01 | 0.054746 | 0.00534 |
| 2 | 0.0774264 | 0.423876 | 0.04132 |
| 3 | 0.599484 | 3.281916 | 0.31990 |
| 4 | 4.64159 | 25.410702 | 2.47686 |
| 5 | 12.9155 | 70.706790 | 6.89202 |
| 6 | 50 | 273.728426 | 26.68119 |
| 7 | 100 | 547.456851 | 53.36237 |

The first five SGD rates are levels from the historical sweep. The extension adds SGD 50 and 100 using its own launch manifest with the same calibrated multiplier. Each gradient update multiplies the current negative gradient by its SGD rate. Each Hessian update multiplies the current damped Newton direction by its Hessian rate. Both arms commit finite endpoints including uphill moves. The experiment disables direction normalization, step clipping, backtracking, hard validity gates, and detached chemistry repair. The runner measures actual FP32 displacement and scores relaxed contact loss at each endpoint. Zero gradients naturally give zero displacement. The full 256 × 256 matrix is rebuilt with 512 native gradient probes per update at offsets ±0.0025. Each pair iteration uses 516 native calls.

The replaced array was `30422511[1–5]`. Both longer jobs use variable step sizes. Job `30414167` backtracks the arms independently. Job `30416735` uses a shared length per iteration and jointly backtracks when either arm fails. The new array requests one exclusive V100 per pair for up to 22 hours. The [report](http://127.0.0.1:8796/#rate-sweep) shows each arm’s mean realized distance, spike count (relaxed loss increases greater than 0.01), largest rise, mean absolute loss change and current relaxed loss.

## Evidence

On November 27, 2026, DTU accepted a separate 500-update pair as `30423636[8]` on one exclusive L40S with a 42-hour wall limit. It tests whether the SGD and damped-Newton trajectories remain stable over a longer horizon at SGD LR 60 and Hessian LR 328.47411083182004. It uses the same founder and calibration as the seven 200-update pairs. The runner commits each finite proposal, including uphill relaxed loss, with one endpoint score per arm and no clipping or backtracking. At the saved founder the calibrated norms imply first step lengths of about 21.43 and 164.30 respectively. The 500 paired updates budget 258,000 native calls plus two for founder setup. The V100 queue's 24-hour limit falls below the earlier L40S estimate of about 31 hours for 500 Hessian builds. The confirmed submission state was pending.

The sealed launch used `run_fixed.sh` in proportional mode with rate-plan index 8 and `updates=500`. The local plan and receipt are in `C:/Users/nikol/mosaic-artifacts/protenix-vae-proplr60-20261127a/`. The DTU source is in `~/dbmol-control/protenix-vae-proplr60-20261127a/` and step records are in `/work3/s234818/mosaic/runs/20261127-vae-proplr60-01/level-8/pairs/`. The [interactive report](http://127.0.0.1:8796/#rate-sweep) collects this pair with the other seven.

- DTU run outputs in `/work3/s234818/mosaic/runs/20261127-vae-proplr-01/level-{1..5}/`. One atomic pair record and one matrix file are written per iteration.
- DTU source, capacity and launch receipt in `~/dbmol-control/protenix-vae-proplr-20261127a/`.
- The two high-rate outputs are in `/work3/s234818/mosaic/runs/20261127-vae-proplr-high-01/level-{6,7}/`. Their sealed launch files and receipt are in `~/dbmol-control/protenix-vae-proplr-high-20261127a/` on DTU and `C:/Users/nikol/mosaic-artifacts/protenix-vae-proplr-high-20261127a/` locally.
- Local launch receipt, calibrated rates, per-center norm distributions, verified compact matrix inputs and source overlay in `C:/Users/nikol/mosaic-artifacts/protenix-vae-proplr-20261127a/`. To replay the calibration, set `PYTHONPATH=training/vae` and run `python -m experiments.vae.protenix_stability.hessian.calibrate_rates INPUT_ZIP OUTPUT_DIR` against the archived inputs.
