# Equal-length Hessian and gradient steps on BRD4

DTU job **30416735** runs 200 paired optimizer iterations from the same seed-17 founder as [the original trajectory](trajectory500.md). It uses one exclusive Tesla V100 PCIe 32 GB on `n-62-20-13`, with a 22-hour allocation. The original 500-iteration job uses a separate L40S. Both methods in the new comparison use the same V100, frozen checkpoint 633116, scorer, BRD4 pocket, temperature, occupied slots and objective.

## Paired trajectory

At every iteration compute a fresh 256×256 central-difference Hessian from 512 latent-gradient probes at the Hessian arm's current center. Keep the previous estimator, eigensolve, damping and initial trust radius 0.5. At the other arm's center compute the capped negative gradient (base LR 4.64159). Start the common trial length at the smaller of the two proposed norms. Normalize each direction to that length, score both represented FP32 endpoints, and halve the distance for both if either endpoint fails. The shared ladder has nine lengths through 1/256 of its starting value.

Acceptance uses the same measured loss decrease greater than 1e-7 and valid hard-graph requirement for both methods. Model predictions are recorded. The two actual L2 displacements must agree to within 0.5% of the smaller one, and each must be within 0.5% of its requested length. The pair commits together in one atomic record. If the whole ladder fails, both arms stay put and the shared next radius shrinks fourfold (floor 1e-6). Acceptance doubles it up to 0.5. This matches both per-iteration displacement and cumulative path length and can slow the stronger arm when its partner rejects a useful step. Each trial retains both individual outcomes.

The run has 200 scheduled iterations, 102,400 Hessian probes, 400 center evaluations, up to 3,600 trial evaluations and up to 400 changed-endpoint one-hot hard evaluations. The independent, freshly featurized final panel includes the founder, each endpoint and each arm's best fixed-slot hard molecule. Compare the relaxed and hard outcomes at equal path length, the number of joint stalls, and which arm limited the shared step. The runner writes one unscaled direction and raw matrix per iteration and resumes only from complete pairs. [Paired experiment](paired.py) · [Length checks](paired_search.py) · [Saved-distance audit](summarize_pairs.py)

## One-off same-center direction comparisons

### First matched update

At trial length 0.5 both arms went uphill. At 0.25 the gradient arm improved, while the Hessian arm went uphill, so the pair backtracked. Both accepted at 0.125. The actual FP32 displacement norms were 0.1250000154 and 0.1249999936 for Hessian and gradient, respectively. Their gap relative to the smaller norm was 1.74×10⁻⁷. The gradient direction lowered relaxed loss by 0.033316 and the Hessian direction by 0.029559. Both yielded the same canonical molecule and one-hot hard score (−0.199722). The first paired iteration took 279.44 s, including 274.13 s for Hessian construction. This result covers only the first of the 200 scheduled iterations.

### Saved direction panel

We selected iterations 1, 5, 10, 20 and 30 by index from the original Hessian trajectory. Each comparison starts both directions at the **same saved pre-update latent**. We verified the archived matrix digests, reproduced the shifted Newton direction, and compared it with the negative of the native gradient at that center. A CPU decoder pass measured changes in the active atom element distributions, expected formal charges and the full symmetric matrix of bond presence. The combined cosine concatenates those three changing native-input blocks in their original units. Constant entries and zero element channels contribute zero. Bond presence includes both orientations. Charge changes at length 0.01 had norms below 3×10⁻⁶ throughout this panel.

Native V100 follow-up scored the center and the two directions at each of two equal latent L2 lengths, 0.001 and 0.01, for 25 calls. All five center losses reproduced the older L40S scores within 4.5×10⁻⁷, and the smallest cosine between replayed and saved center gradients exceeded 0.9999995. The table uses feature changes measured alongside the native rescore at length 0.01. A negative change in relaxed contact loss is favorable.

| Original iteration | Latent cosine | Element cosine | Charge cosine | Bond-presence cosine | Combined feature cosine | Hessian loss change | Gradient loss change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.732 | 0.994 | 0.786 | 0.606 | 0.940 | −0.002873 | −0.003490 |
| 5 | 0.303 | 0.975 | 0.954 | 0.921 | 0.926 | −0.001418 | +0.000560 |
| 10 | 0.327 | 0.738 | −0.567 | 0.641 | 0.638 | +0.002371 | −0.016291 |
| 20 | 0.266 | 0.965 | 0.967 | 0.994 | 0.991 | −0.002187 | +0.011924 |
| 30 | 0.343 | 0.362 | 0.760 | −0.548 | −0.259 | −0.000947 | +0.017277 |

At 0.001 the gradient direction gave the larger improvement at four of five centers. At 0.01 the Hessian direction gave the larger improvement at three of five. At step 20 the combined feature changes were nearly parallel, yet their norms were 0.185 and 0.434 for Hessian and gradient respectively. The nonlinear decoder can therefore produce different feature step sizes even after the latent distances match. These are five selected states along one Hessian trajectory. They measure local, relaxed loss response. The 200 paired iterations address cumulative optimization and hard-molecule outcomes. [Panel with source digests](cosine-panel.json) · [Scoring and cosine implementation](direction_panel.py)

## Evidence

Launch files and the receipt are in `~/dbmol-control/protenix-vae-equalstep200-20261127a/`. Result files are in `/work3/s234818/mosaic/runs/20261127-vae-equalstep200-01/`, with `same-center.json`, `pairs/step-*.json` and `segments/30416735/` for the matrices and final fresh evaluation. Local copies are under `C:/Users/nikol/mosaic-artifacts/protenix-vae-equalstep200-20261127a/`. The launcher uses the original source capsules plus checksummed overlays; its fourth argument is the prior trajectory's immutable segment containing the five input matrices.
