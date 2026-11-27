# Does a newly computed full Hessian stabilize a 500-step trajectory?

Start both arms at the same verified seed-17 founder and optimize the same 256-dimensional latent under frozen checkpoint 633116, Protenix-Tiny, BRD4 pocket, occupied slots and objective as the [one-update benchmark](README.md). DTU job 30414167 was submitted to `gpul40s` on November 27, 2026 at 09:42 CET. The pilot's 225.215 seconds per construction implies about 31.3 GPU-hours for the 500 Hessians alone. LSF reserves one exclusive L40S and four CPU cores for up to 42 hours.

## Methods

- **Full Hessian.** At every iteration, including an iteration following a rejection, evaluate the center and 512 fresh central-difference probes (±0.0025 per latent coordinate). Symmetrize the 256×256 matrix, eigenvalue-shift it and solve for a descending direction within the current trust radius. This repeats the pilot's construction and solve.
- **Backtracked gradient control.** From the same founder, run 500 iterations of negative-gradient descent at LR 4.64159 with the same maximum radius. This arm shares the rescoring policy and is cheap relative to constructing the matrix. The two arms develop their own centers and radii.
- **Acceptance.** Start each arm at radius 0.5. Try the full direction then halves down to 1/256. Require predicted descent, a valid hard molecule and a measured total-loss decrease greater than 1e-7. Use the unshifted quadratic prediction for the Hessian and the linear prediction for the gradient control. Either arm shrinks its next radius fourfold after exhausting the ladder (floor 1e-6) and doubles it after acceptance (cap 0.5). A rejected iteration retains its center and counts as a stall. Report the number of actual moves separately from the 500 scheduled optimizer iterations.
- **Molecules.** Record the relaxed and one-hot hard contact losses, canonical SMILES and changes to occupied labels. Score each newly changed slot-labelled hard endpoint in place. At completion independently re-featurize the founder, final and best hard-contact molecules from each arm with native FILE scoring under geometry seed 1201. Deduplicate by molecular identity.

The two-arm budget includes 256,000 Hessian probes, 1,000 center evaluations, at most 9,000 trial evaluations, at most 1,000 hard readouts for changed endpoints and two founder calls per job process. The final independent hard panel contains up to five distinct molecules. The saved 500-step fixed SGD arm (sweep arm 07) provides a further reference with the same founder and LR and a different original radius cap of 10.

## Stability readouts

Job 30414167 started on one L40S at 09:49:15 CET. The first newly constructed 256×256 matrix and accepted FP32 latent matched the saved pilot arrays element for element. Construction took 225.205 s. The Hessian arm accepted its third trial and lowered relaxed loss by 0.029558. The gradient control accepted its second trial and lowered relaxed loss by 0.011828. One-hot hard contact moved from −0.181850 to −0.199722 for the Hessian and to −0.177738 for the control. This is a first-iteration comparison.

The acceptance rule enforces improvement relative to each scored center. To compare methods, count uphill or invalid first proposals, rejected trials, stalls, accepted moves and distinct hard molecules. Measure the 95th percentile of absolute first-proposal loss changes and the largest uphill change. Compare net relaxed and hard loss changes and final fresh scores. Each arm receives 500 iteration attempts, with very different scoring costs. These data will describe one starting molecule.

The runner commits each step with an atomic JSON write and saves every raw matrix, probe gradient, probe loss, direction and endpoint before committing its Hessian step. A reconciled successor can resume after the last completed step of each arm. The launcher uses an exclusive writer lock. See [trajectory implementation](trajectory.py), [LSF worker](run500.sh) and [comparison reader](summarize_trajectory.py).

## Evidence locations

- Launch, checksums and worker log at `~/dbmol-control/protenix-vae-hessian500-20261127a/`.
- Step records in `/work3/s234818/mosaic/runs/20261127-vae-hessian500-01/{hessian,gradient}/` and raw matrices, hardware and fresh outputs under `segments/<job>/`.
- Local collected evidence at `C:/Users/nikol/mosaic-artifacts/protenix-vae-hessian500-20261127a/`.

To summarize a collected matched prefix, run the following command with the collected trajectory root and the archived SGD arm directory.

```sh
python summarize_trajectory.py "$TRAJECTORY" --saved-sgd-arm "$SAVED_SWEEP/arm-07"
```
