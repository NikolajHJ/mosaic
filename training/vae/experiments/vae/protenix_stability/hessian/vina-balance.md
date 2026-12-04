# Does a differentiable docking predictor improve both scores?

DTU accepted a seed-18 pilot on 4 December 2026. Job `30581067` requests one exclusive 32 GB V100 for up to three hours. CPU job `30581068` requests four cores for up to two hours and depends on successful optimization. Both check for a 3.5 GiB Work3 reserve before starting.

## Comparison

Start all four arms from the same valid, unoptimized seed-18 latent. Compare rank-16 damped Newton (batch 4, LR 328.47411) and SGD (LR 60), each with Protenix alone and with the joint objective. Keep the 256-dimensional VAE (checkpoint 633116), 25 occupied slots, BRD4 pocket, temperature 1, adaptive displacement cap of 0.5 and up to eight backtracking halvings. Run 100 attempts per arm. No chemical repair, validity gate, cooling or blending.

For each of the first ten attempts, independently set the Protenix weight to 0.5 and the proxy weight to 0.5 times the ratio of the Protenix and proxy gradient norms in latent space. Hold both coefficients constant across Newton's probes and all trials. From attempt 11 onward use one shared coefficient pair, replacing the instantaneous ratio with the ratio of arithmetic mean norms from the two joint arms' first ten centers each. Controls do not influence calibration. The sum of weighted norms during adaptation equals the original Protenix norm. The norm of the vector sum depends on alignment. Only the weighted objective must decrease for acceptance. Compare the two raw terms separately, especially across the first ten attempts when the objective changes.

## Surrogate and independent readout

The label panel has 203 distinct valid SMILES from the original BRD4 Vina screen. Reserve all 22 identities observed on seed 18, including any shared with other seeds. Each remaining identity contributes one saved soft graph and its one-hot graph with the same label. Replay checks the SMILES. Any exclusions appear in the validation record. Fit a Gaussian kernel ridge regressor on smooth permutation-invariant graph counts, degrees and walk statistics. Learn feature scales and kernel width from training data only. Fix ridge at 0.2. Evaluate soft and hard predictions against the training-median baseline by mean absolute error and Spearman correlation. This pocket-specific model has no pose input. Closely related molecules can span the split.

The CPU job redocks each distinct valid SMILES, including the founder and both control arms, in the original 3MXF/JQ1 receptor and box. Use seed 42, exhaustiveness 1 and three modes. Record DTU tool versions and previous labels to expose differences from the original Windows screen. Invalid structures and docking failures have no Vina value. Check whether the same valid molecule beats the founder on both hard Protenix and actual Vina, whether it was absent from the label panel, and how the joint arm compares with its control. A low-exhaustiveness screen on one seed is exploratory. Repeat docking with more search effort and independent seeds before drawing conclusions.

## Reproduction

[Live pilot](http://127.0.0.1:8798/?run=dock-18-joint). The standard loss graphs show raw Protenix. The Vina graph uses fresh docking only. Selected-update diagnostics show both proxy predictions, the weight, weighted norm ratio and gradient cosine.

DTU outputs are under `/work3/s234818/mosaic/runs/20261204-vae-vina-balance-01/seed-18/`. Inspect `validation.json`, `locked.json`, the four step histories and `docking.json`. The sealed bundle and exact scheduler commands are in `~/dbmol-control/protenix-vina-balance-20261204a` on DTU and `~/mosaic-artifacts/protenix-vina-balance-20261204a` locally. Manifest SHA-256 is `039bd8593f04aac0e4bc6dd7d53d01f24dbc4f3cf9884d22bb19e8e72d1723ed`. The bundle includes the archived docking evaluator, receptor, label panel and founder blocks.
