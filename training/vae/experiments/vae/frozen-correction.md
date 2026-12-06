# Weight averaging and learned bond correction

On 6 December job 30598870 completed. The selected 50/50 blend
produced 48,312 valid graphs versus 47,802 for the control on 50,000
fresh points. It fixed 1,318 failures and introduced 808. Valid
aromatic products declined from 959 to 723. Job 30598871 exited with
code 1 at startup without results. After cleanup the same head
experiment was resubmitted as **30612048** under `correction-r1/`.
The completed blend was not rerun.

Submitted 5 December 2026 on the Mosaic training branch. Both jobs were pending at submission. No production checkpoint is modified.

| DTU job | Test | Allocation |
|---|---|---|
| 30598870 | Decoder weight averaging | 3 h |
| 30598871 | Frozen control plus bond attention | 5 h, waits for successful completion of 30598870 |

Each uses one 32 GiB V100 and four CPU cores. [Submitter](submit_frozen_correction.py) reuses the bridge study's GPU ownership and startup checks. [Experiment](frozen_correction.py) verifies update 650422 against the [pinned parent hashes](submit_bridge_confirmation.py). The release extends the previous replay study's archive with the new module, launcher, submitter, head and tests. SHA-256 is `f4affc6f91ad5f73f989da6245d9e1edf431d120db5926f326d0f40362fa8f00`.

## Selection and confirmation

The screening panel has 8,192 standard Gaussian draws (seed 26120581). Select by valid count, then valid aromatic count, then exact reconstruction, then earliest candidate. The control and pure wide64 decoder are references. Choose among 12.5%, 25%, 50% and 75% wide64 decoder weights. Keep the control encoder and require identical fixed decoder buffers. Recreate the selected model with `blend` and the recorded fraction.

The second job always starts from the original control. Compare head checkpoints at 500, 1,500 and 3,000 updates. Each job records its choice before evaluating its selected challenger on 50,000 shared fresh draws (seed 26120582) and 2,048 PubChem validation molecules. Even a challenger that loses to the baseline is reported. The confirmation panel never selects a blend or checkpoint.

One forward pass and one raw argmax per draw. Native validation includes sanitization, connectivity and radical checks. No inference repair, selection among decoders or retries. Counts are paired by latent coordinate. A fix means invalid to valid, a regression means valid to invalid. Failures are classified by the first reported reason. Aromatic yield counts valid products with at least one aromatic ring over all attempts. Also report amide yield, distinct molecules, scaffolds, sizes and reconstruction. Wilson and paired intervals reflect sampling at fixed model weights. One training seed cannot establish reproducibility.

## Training

[BondCorrection](../../src/latentmol/models/bond_attention_correction.py) is a zero-initialized symmetric residual readout with four heads of atom attention biased by edge features. It uses two softmax scales, incident bond counts and paths through the weighted graph. It leaves atom identities and charges unchanged. Load the chosen head state into BondCorrection and append to the control decoder with torch.nn.Sequential.

Draw 96,000 independent training latents (seed 26120583). Cache all verified bond-only repair targets and the first 16,384 valid examples in host memory. Unresolved failures are counted and excluded from training. Coverage is the observed success of bounded search, not a proof of bond-only feasibility. Each step samples eight repaired and 24 valid examples with replacement. Target the weakest margin among the edited bonds of a repair. Preserve unchanged labels with half their original winning margin capped at 0.25. Only the head receives AdamW updates (learning rate 0.001, decay 0.0001, gradient norm cap 1). This tests the combined effect of attention and training strategy.

## Results and checks

Work3 root is `/work3/s234818/mosaic/frozen-correction-20261205a`. Read each arm's `summary.json`, `selection.json` and per-panel `draws.json`. The correction arm also saves `coverage.json` and three head checkpoints. Local source copy is under `~/mosaic-artifacts/frozen-correction-20261205a`.

[CPU regression tests](../../tests/training/test_frozen_correction.py) passed after allowing margin slack on unchanged bonds. They check initial identity, descent on a synthetic repair, symmetry, permutation equivariance, input gradients, blending and paired counts. GPU execution remains to be verified.
