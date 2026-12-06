# One full-Hessian latent update on BRD4

**Use Protenix Base (`protenix_base_default_v1.0.0`) for new small-molecule benchmarks and results used in the final report.** Reserve Tiny for fast iteration, smoke tests and explicitly labeled historical replays. Keep existing runs and their original manifests unchanged. Report the scorer version and compare methods within the same model. See the [Base gap study](base-gap.md).

The [BRD4 optimizer pilots](research/README.md) compare rank-16 Newton, guarded SGD and three more directions. Start with the relaxed–argmax gap. The [offline report](research/methods.md#reopen-the-report) includes discrete selection, confidence-based cooling, local stability, diversity and measured assay controls.

The [ten-seed Base study](base10.md) repeats the Newton arm for the first ten Tiny cohort starts.

The [matched seed study](cohort.md) prepares 50–100 three-method comparisons and an interactive distribution report. Preparation does not submit jobs.

The [Vina pilot](vina-balance.md) balances Protenix and a differentiable docking predictor, then redocks the valid molecules.

The [argmax blending experiment](argmax-blend.md) compares hardening with the original soft input under rank-16 Newton and SGD.

How long does one dense curvature estimate take, and does its proposed update lower the frozen Protenix-Tiny objective?

The [500-iteration follow-up](trajectory500.md) compares a fresh full Hessian at every iteration with backtracked gradient descent from the same founder.

The [200-iteration equal-length comparison](equal200.md) matches realized latent step sizes and measures same-center direction cosines and contact changes.

The [batched rank-16 comparison](krylov16-batched.md) uses the same seed-17 founder and 100-update clipped LR60 settings as the full-Hessian reference.

The [decoder cooling pilot](cooling.md) measures the input mismatch and gradient sensitivity on three rank-16 paths and compares annealed Newton and SGD against fixed-temperature controls.

The [delayed cooling comparison](prior-cooling.md) starts Newton and SGD at three unscreened random latents and forks each method into fixed and cooled arms after update 30.

The seed-17 benchmark compares optimizer losses at equal attempted updates on Protenix and Nesso‑1. A separate Nesso‑1 study uses three starts. [Protocol and job receipts](compute-time.md)

The joint-objective study compares rank-16 Newton and SGD on two seeds with Nesso‑1 contributing 2.5 times the Protenix gradient norm at initialization. [Weights and paired run records](joint-objective.md)

The [seven-level learning-rate sweep](proportional-rates.md) calibrates the learning rates on saved direction norms and lets the realized step lengths vary. The earlier [fixed-length array](fixed-lengths.md) was canceled with zero completed updates.

## JQ1 ligand recovery pilot

Encode the known ligand for the BRD4 pocket with the frozen VAE and check whether decoding the unperturbed latent reconstructs the ligand. Sample nearby latents at several L2 distances, then run the Hessian-based optimizer and SGD from the same perturbed starts. Track how often the decoded ligand reappears, whether the latent moves toward or away from the encoded ligand, and how relaxed contact loss changes. A lower loss alongside a different decoded molecule would show that ligand recovery and score improvement can differ.

The cocrystal is 3MXF. The deposited JQ1 component has formal charge +1 and fails the graph codec's round-trip check. The neutral JQ1 parent round-trips through the graph codec with stereo removed, as required by the VAE. The frozen checkpoint's decoder produced a kekulization error at the unperturbed encoder mean and at all four sampled starts in the local preflight. The GPU runner retains invalid decoded starts and optimizes relaxed contact loss. Exact recovery checks connectivity, bond types and formal charges. The runner also records fingerprint similarity for valid decoded molecules, distance to the encoder mean, and the relaxed loss. [3MXF structure](https://www.rcsb.org/structure/3MXF) · [Deposited ligand](https://www.rcsb.org/ligand/JQ1)

DTU job `30482219` requests one exclusive L40S for 90 minutes. It compares clipped and backtracked rank-16 block Krylov and SGD at the LR60 settings, using checkpoint 633116 and the same BRD4 pocket and scorer weights. This run prepares a geometry-off context for 31 occupied slots. The five starts are the unperturbed mean and two fixed Gaussian directions at latent L2 radii 0.25 and 1.0. At 25 updates per optimizer and start, the study budgets 125 rank-16 builds and up to 4,000 curvature probes. [Pilot configuration](ligand-recovery.json)

The sealed command is `run_ligand_recovery.sh ROOT OUTPUT MANIFEST l40s-48gb-v1`. The DTU run root is `/work3/s234818/mosaic/runs/20261130-vae-jq1-recovery-01/study/`. Source and receipts are under `~/mosaic-artifacts/protenix-vae-jq1-recovery-20261130a/`. The report collects progress from the immutable step records. [Interactive report](http://127.0.0.1:8797/#initialization-pilots)

## Measured result on November 27, 2026

DTU job 30405025 accepted one update at L2 displacement **0.125**. Relaxed contact loss fell from **−0.18913646 to −0.21869461**. The saved founder had loss −0.18913639 in the original sweep. Both the frozen VAE digest and native model/context checks survived the run. Native shutdown was graceful.

| Trial scale | Latent L2 | Predicted change from center | Measured change from center | Decision |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.500 | −0.626935 | +0.016318 | Reject |
| 1/2 | 0.250 | −0.189420 | +0.008363 | Reject |
| 1/4 | 0.125 | −0.063698 | −0.029558 | Accept |

All three trial graphs passed the validity check. The selected displacement realized 46.4% of the predicted decrease. The first-order prediction for that displacement was −0.032686 and was closer to the observed change. For context, the recorded capped SGD update from this founder in job 30404839 (seed 17, fixed arm, calls 1–2) raised loss by 0.032240 at L2 0.5. Its acceptance policy differs.

| Wall-clock component | Seconds |
| --- | ---: |
| Python imports, input checks, VAE and scorer setup | 16.957 |
| Center score and gradient, including first JIT compile | 21.647 |
| Full Hessian construction, 512 probes | 225.215 |
| CPU eigensolve, damping and diagnostics | 0.020 |
| Three trial scores and acceptance | 1.679 |
| **Optimizer update including center** | **248.560** |
| Two distinct one-hot hard readouts | 0.338 |
| **Worker end to end, including staging, teardown and output** | **271.463** |

The update consumed **516 native calls** (1 center, 512 probes, 3 trials). Including hard readouts, the job consumed **518**. LSF reported 273 seconds running and 713 seconds from submission to completion, including 440 seconds queued. The allocated GPU was an exclusive NVIDIA L40S with 46,068 MiB on `n-62-13-18`, with four host cores for the Torch decoder and CPU work. The native runtime logged one CPU affinity warning during setup.

**Curvature.** The raw Frobenius ratio `||H−Hᵀ||/||H||` was 0.1950. The symmetrized matrix had eigenvalues from −3.9923 to +9.5462. Of 144 negative eigenvalues, 28 were below −0.00955. The diagonal shift of 4.4925 gave a condition number of 28.07 and a direction with cosine 0.7322 to the negative gradient. Across the 256 axes, centered scalar-loss slopes differed from the center gradient by 0.242% in relative L2. That first-derivative check does not measure Hessian accuracy. The raw asymmetry and two uphill trials limit the predictive use of this single-scale quadratic approximation.

**Hard readout.** The accepted molecule changed one atom label and one undirected bond, with zero charge-label edits. Both canonical SMILES were valid. Each appeared in the previously completed freshly featurized panel, allowing direct reuse of its fixed geometry-seed 1201 results from job 30392368. Lower is better within each column.

| State | Canonical SMILES | New fixed-slot one-hot loss | Archived fresh native FILE loss |
| --- | --- | ---: | ---: |
| Center | `FC1CNCCCCCCCCC2CC3ON3N3CC4N1C24C31CO1` | −0.181850 | 2.670531 |
| Accepted | `FCCNCCCCCCCCC1CC2ON2N2CC3NC13C21CC1` | −0.199722 | 2.627116 |

The fresh column uses negative mean log pocket-contact probability under independent featurization. No additional fresh call was needed. These scores measure model-predicted contact for one founder and one update. Binding affinity and performance on other starts are unmeasured.

**Evidence.** DTU outputs are in `~/dbmol-control/protenix-vae-full-hessian-20261127a/run/`. Local copies are in `C:/Users/nikol/mosaic-artifacts/protenix-vae-full-hessian-20261127a/`. The `summary.json` records the model, objective, trials and timings. The `update.npz` contains the raw/symmetric Hessians, probe losses and gradients, eigenvalues, center, full proposal of norm 0.5 (`direction`), and accepted endpoint. SHA-256 digests are `cfb1b635e7f304a661272aef00f66bc8a4d0ed0f398c9bf7574590775f9e5bef` and `c7947875d149cca7118602d3d7689485ccd58f37f02f9139e2c74cb34821f571`, respectively. The copied `archived-fresh.json` is the prior panel's `hard-scoring/fresh/summary.json`. Offline reconstruction reproduced all matrix entries from the saved probes and reproduced the accepted step and quadratic prediction.

## Objective and update

The starting point is step 0 of the seed-17 sweep, saved in arm 07's first raw block. It is the common founder across learning rates, selected independently of its Hessian. The VAE from checkpoint 633116 decodes all 256 FP32 coordinates. Protenix-Tiny scores the relaxed graph at its original 25 occupied slots, with 19 pocket residues, model key 17, temperature 1 and zero noise. The stability configuration gives the repair loss weight 1. The founder is already valid, so its fixed repair bundle contributes zero throughout the update. The runner verifies the saved atom, charge and bond labels.

The archived PyTorch–JAX bridge supplies first derivatives. For each coordinate, the runner takes the difference between two complete latent gradients at offsets ±0.0025 and divides by the represented FP32 coordinate separation. The probes run sequentially on one GPU. This is a single-scale finite-difference estimate of every entry. The experiment saves the raw matrix, the symmetrized matrix, and all 512 probe gradients and losses for inspection.

The solve uses the symmetrized matrix in FP64. It adds a scalar diagonal shift to put the smallest eigenvalue above a floor of 0.001 times the spectral radius (absolute minimum 1e-12). If needed, bisection increases the shift until the step has L2 norm at most 0.5. Trial scales start at 1 and halve down to 1/256. Acceptance requires a valid hard graph, predicted descent under the unshifted quadratic model, and a measured total loss decrease greater than 1e-7. At most one step can be accepted. Each distinct endpoint hard graph also gets a one-hot score in the same slot and pocket context.

## Run

The November 26 stability runtime contains the exact decoder, objective, worker and replay helpers used here. Its SHA-256 is `3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc`. The launcher extracts that capsule into the new run directory, verifies the inputs and overlays just the two experiment modules. The frozen checkpoint, saved latent and native context remain external assets. The L40S profile requests four CPU cores, 4 GiB per core, a single exclusive-process GPU with MPS disabled, and 25 minutes.

On DTU, stage `curvature.py`, `one_update.py` and `run.sh` into a new empty directory on the filesystem used by the archived study. The following commands assume the staged directory is the current working directory and `MOSAIC_SOURCE` points to the exploratory Mosaic checkout with the shared capacity helper.

```bash
set -eu
root=$(pwd -P)
python3 -B "$MOSAIC_SOURCE/scripts/hpc/storage_accounting.py" \
    --output-root "$root" --cap-mib 64 --file-cap 1800 > storage.json
sha256sum curvature.py one_update.py run.sh > sources.sha256
manifest_sha=$(sha256sum sources.sha256 | cut -d' ' -f1)
bsub -J vae-full-hessian -q gpul40s -W 00:25 -n 4 \
    -R 'span[hosts=1] rusage[mem=4096]' \
    -gpu 'num=1:mode=exclusive_process:j_exclusive=yes:mps=no' \
    -env 'all,~CUDA_VISIBLE_DEVICES,~CUDA_MPS_PIPE_DIRECTORY,~CUDA_MPS_LOG_DIRECTORY,~CUDA_MPS_ACTIVE_THREAD_PERCENTAGE' \
    -oo "$root/worker.%J.out" -eo "$root/worker.%J.err" \
    /bin/bash "$root/run.sh" "$root" "$manifest_sha"
```

The maximum budget is 1 center + 512 probes + 9 trials + 2 distinct hard graphs, or 524 native calls. Input validation, hard decoding and eigensolving take no additional native calls. The archive's native worker blocks until the loss and VJP reach the CPU. Wall-clock measurements therefore include the native work and process boundary. The first center includes JIT compilation. The worker also records a wall clock around the full setup and Python command.

## Interactive trajectory report

The [report builder](../../../../../../visualizations/scripts/latent_progress/report.py) compares the [200 matched iterations](equal200.md) and [500 independent iterations](trajectory500.md) on relaxed contact loss. From the Mosaic root, run `py visualizations/scripts/latent_progress/report.py refresh`. It retrieves the new committed step records through the DTU connector and checks the recorded displacements and scorer counts. Each comparison ends at the latest iteration recorded for both arms.

The default output is `~/mosaic-artifacts/latent-optimization-report/`. Open `index.html` directly or double-click `Open live report.cmd` for a local viewer with a **Refresh from DTU** button. `Refresh report.cmd` also rebuilds the files directly. Use the builder's `offline` action to regenerate all outputs from the cached records. The `DTU_HPC` environment variable can point to an alternate installation of the documented connector. Plot exports use Matplotlib.

The **Run** selector at the top links the selected run’s relaxed-loss plot and decoded molecules. Both sliders can inspect the founder at iteration zero. **Structure changes only** includes a step whenever either arm’s decoded graph changes. The report draws each recorded SMILES once with RDKit and includes the drawings in its portable HTML bundle. For uncapped pairs the builder decodes each new saved FP32 latent on CPU with checkpoint 633116, the archived graph policy, and the founder’s fixed occupancy mask. It checks those inputs against the run contract and caches the decoded states locally. Failed chemistry checks display the raw graph and the recorded replay failure reason. Relaxed losses come from the original step records.

The Export section provides the LaTeX figure and caption, a self-contained HTML report bundle for embedding, a results paragraph, step and trial CSVs, same-center measurements, and a timestamped source receipt. Snapshot-specific links keep the downloads aligned with the open page. The latest LaTeX and HTML bundles also have stable filenames in the output folder.

The step-variation section projects uncapped updates from the [per-center norms](calibration-norms.csv) using each pair’s actual learning rates. These columns come from the archived `calibration-centers.json` produced by [the calibration script](calibrate_rates.py) (source SHA-256 `04cd8763bff7c953f52fd184e1c7307089f38a69f4514c88138f55963948f1f0`). The combined view gives each source study half the weight and includes the variation between study means. The rate-sweep table collects the running population CV of actual latent displacements for each arm and selected iteration range. The per-step CSV includes that CV once the arm records two steps with a positive mean.

The **Hessian benchmark** section includes the archived-matrix screen, the A100 build times with the [gradient cross-check](archive-comparison.json), and a selectable view of the fresh trials by saved center and equal step length. The downloadable JSON accompanies both the live report and the portable bundle. [Benchmark protocol and results](parallel-benchmark.md)
