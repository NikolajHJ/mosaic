# Rank-16 Newton with a frozen hard-molecule blend

This study asks whether moving the input of the scoring model closer to the current decoded molecule improves the usefulness of rank-16 Newton proposals. The intervention uses only a relaxed representation, its hard decoder, and a differentiable scorer. The same procedure can use a replacement VAE that provides those interfaces.

## Matched pilot

Use the frozen Protenix Base BRD4 context, identical 25-slot founders and the archived 256-dimensional VAE. Compare 10 update attempts per arm on seeds 17, 18 and 29. Both methods build a 16-dimensional block Krylov subspace, difference native gradients at ±0.0025, solve the symmetrized damped system, and apply the existing 328.47 multiplier. The step cap is 0.5. Trial scales are 1 through 1/256. Both arms accept the best lower-scoring valid hard graph. If the hard graph is unchanged, a relaxed improvement can move the latent. Reuse the proposal after rejection at an unchanged center. No additional raw gradient clipping is used.

The control estimates derivatives on the ordinary relaxed input. The intervention feeds `0.5 × relaxed(z) + 0.5 × hard(z_center)` to the scorer. Freeze the hard molecule for the center derivative and every probe in that Hessian build. Multiply the derivatives by two, equivalent to dividing the local scalar objective by 0.5, so the damping floor does not change just because interpolation halves the decoder Jacobian. Compare the same native loss on trial argmax graphs. Record both unblended relaxed and hard scores throughout. The derivative is the true derivative of the local blended objective.

Both arms run on the same GPU for each seed. The seed 18 control ran first. The anchor arm was scheduled first on the other seeds. For each fixed final selection, re-encode and rescore founder and selected molecule across 12 atom assignments generated from a fresh seed. Held-out here means held-out slot assignments. All scores use the same pocket and same model, and measure predicted contact.

[Runner](../rank16_anchor.py) · [Readout logic](../rank16_anchor_readout.py) · [Metrics](rank16-anchor.json)

### Results

| Start | Original Newton hard gain | Blended Newton hard gain | Original fresh gain | Blended fresh gain | Original mean warm gap | Blended mean warm gap |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 0.03146 | 0.03384 | 0.01758 | 0.02360 | 0.01812 | 0.02775 |
| 18 | 0.06445 | 0.06571 | 0.03272 | 0.03669 | 0.00877 | 0.00330 |
| 29 | 0.01023 | 0.02246 | 0.01332 | 0.02203 | 0.01100 | 0.01234 |
| Mean | 0.03538 | 0.04067 | 0.02121 | 0.02744 | 0.01263 | 0.01446 |

Hard and fresh gains are reductions from the founder. The gap column averages the absolute difference between the original unblended relaxed score and the hard score over the ten post-attempt states. All 60 post-attempt states were valid by the shared acceptance rule. Across paired permutations of the selected graphs, the blend won 10/12, 9/12 and 10/12. Those comparisons share the same scorer and founder.

The average discrepancy between the **input actually scored at the gradient center** and the hard score fell from 0.01166 to 0.00595. The underlying, unblended gap increased. The expanded hard gain is what motivates a repeat. The blend used 21 Hessian builds versus 26 because rejected steps reuse their proposal. This saved calls on seeds 17 and 18 and used more on seed 29. Both arms had material scalar-slope mismatch at some centers. The medians for the blend were 0.79, 0.006 and 1.48 relative to gradient norm on seeds 17, 18 and 29. The local numerical model still needs the hard checks.

### Follow-up on additional starts

Choose the first two slots after the 30 used for the offline analysis, slots 31 and 32. Reuse the saved latents and score the initial graphs with Base. Keep the two Newton arms and their budgets fixed. Reconstruct the frozen graph identity before scoring. The slots were chosen after the initial three-seed result, using index only.

| Cohort slot | Seed | Status | Attempts, original / blend | Original fresh gain | Blend fresh gain |
|---|---:|---|---:|---:|---:|
| 31 | 17681 | Partial | 9 / 0 | — | — |
| 32 | 17937 | Complete | 10 / 10 | -0.00345 | -0.00010 |

The independent units are starts. The 12 atom assignments for each fixed selection measure sensitivity to slot placement.

### Equal-length direction check

Use the latest valid state at or before attempt 6 of each of the earlier Base Newton trajectories. All three sixth attempts were valid. Rebuild the rank-16 model for hard weights 0, 0.5 and 0.8. Normalize each proposed direction to lengths 0.5, 0.25, 0.125, 0.0625 and 0.03125. The hard anchor stays fixed. All comparisons use the same centers and lengths, with no trajectory feedback.

| Start | Best hard gain at weight 0 | At weight 0.5 | At weight 0.8 |
|---|---:|---:|---:|
| 17 | 0 | 0 | 0.01870 |
| 18 | 0 | 0.00923 | 0.00923 |
| 29 | 0.00175 | 0.01448 | 0 |

A zero means no tested valid step improved on the current molecule. In 14 matched trials where both directions produced valid graphs, the 0.5 blend beat the ordinary direction 6 times, lost 2 and tied 6. The 0.8 blend went 5/2/7. The cosines between 0.5 and ordinary curvature proposals were 0.49, −0.36 and 0.02. On seed 29, the 0.8 blend nearly eliminated the center gap but every tested step kept the same graph. These are three centers, with five correlated trial lengths per center. Direction selection still needs a check on valid hard outcomes.

## Discrete rescoring budget from 30 archived Newton trajectories

Take the first 30 slots of the ongoing 60-attempt Protenix Tiny cohort. Retrospectively filter to valid states and group by canonical SMILES. Choose the most favorable relaxed occurrence of each molecule before looking at hard scores. Then rescore only the top k and compare with the best valid hard score over the same saved path. Include the founder as a candidate. This budget covers retrospective score queries on saved states.

| Maximum hard rescores | Mean rescores | Best visited hard molecule recovered | Mean hard penalty from restricting selection | Mean hard gain over founder |
|---|---:|---:|---:|---:|
| 1 | 1.00 | 10/30 | 0.0210 | 0.0657 |
| 3 | 2.83 | 24/30 | 0.0067 | 0.0800 |
| 5 | 4.30 | 27/30 | 0.0035 | 0.0832 |
| 10 | 6.57 | 29/30 | 0.0015 | 0.0852 |
| All visited valid states | — | 30/30 | 0 | 0.0867 |

The worst remaining regret was 0.0514 with a five-molecule budget. Compared with one candidate, five reduced mean regret by 0.0175, with a descriptive paired bootstrap interval of 0.0098 to 0.0271. The resampling unit was the start. The shortcut is useful without a guarantee. A portable implementation should retain the hard-scored incumbent throughout. At the end, spend the shortlist budget only on distinct, valid candidates.

There were 1,706 accepted updates. In 730, the valid decoded molecule stayed the same. In 192, both endpoints were valid and the molecule changed. The hard score improved at 113 of these transitions and worsened at 78. The remaining transition was a tie. In 784 accepted updates at least one endpoint was invalid. These transitions describe the observed Tiny runs and are correlated within each start.

As a separate check, replay 15 valid saved Tiny Newton states at hard weights 0, 0.5, 0.8 and 0.95. Their mean absolute gap fell from 0.03375 to 0.01058, 0.00298 and 0.00064. All four settings ordered all 19 informative within-start comparisons correctly. We exclude hard-score differences ≤1e−5. This coarse snapshot had no ranking errors for blending to fix. The replay uses each candidate's own argmax, unlike the new Newton weight held fixed through a build.

## What should transfer to a replacement VAE

- **Define the score on valid hard objects.** Use the relaxed model to navigate and to estimate curvature. Retain the best hard candidate independently of the current latent state. The hard verifier can include chemical validity, prespecified plausibility criteria, and checks under fresh scorer inputs.
- **Test ranking as well as absolute error.** On candidate sets, track valid hard gain, selection regret, and the fraction of hard-improving moves. A small gap at one center does not say whether a surrogate ranks neighboring decoded molecules correctly. If a surrogate matches every hard score in a fixed candidate set to within ε, its selected winner is at most 2ε worse in hard score than the best candidate. The bound requires accuracy across the whole candidate set.
- **Keep the local objective fixed through curvature probes.** A frozen hard anchor is one option. Another is a differentiable local model fit to scores of several decoded neighbors. Scoring a sample of neighboring molecules could provide targets and uncertainty estimates for the local model. Score a few hard samples with the same perturbations across comparisons, and test whether a fitted local model predicts held-out hard improvements. This can follow approaches that combine discrete samples and continuous relaxations for gradient estimates. [Discrete gradients with a continuous relaxation](https://arxiv.org/abs/1703.07370) · [Differentiable molecular optimization](https://arxiv.org/abs/2109.10469)
- **Separate search from export.** Warm relaxed states can preserve mobility during search. Use the actual hard graph for export and validation. A calibrated terminal soft representation is optional when downstream systems need probabilities.

## Compute and reproduction

Initial matched jobs 30616671, 30616672 and 30616805 ran once each. The two unused seed-29 submissions 30616673 and 30616755 were replaced while pending. The equal-length check ran as 30616894. Later replication jobs were submitted after the initial study and selected by slot index, without tuning the method.

The replication snapshot was taken after the main session. Job 30617028 for slot 31 was running on an exclusive A100. Job 30617175 for slot 32 finished on an exclusive A10. Its previous A100 submission 30617029 was replaced before scoring. On slot 32, the blend beat the ordinary Newton direction by 0.00336 on fresh assignments. Both final selections had slightly worse mean hard scores than their founder on those assignments.

The three primary allocations and the direction check used 2,389 GPU-seconds. Including the completed slot 32 adds 1,058 seconds for 0.958 GPU-hours across the five finished jobs, including setup and shutdown.

The fixed-rank analysis uses the same Protenix Base and VAE checkpoint across the new trajectories, with a different scorer size in the clearly labeled archived Tiny replays. The objective here is contact. Validation on other decoders and against measured activity is a separate benchmark.

The dated run uses the verified DTU assets from the parent [BRD4 study](methods.md). Stage the sealed control package `/work3/s234818/mosaic/brd4-optimizer-research-20261206a/rank16anchor` and use its recorded launch command. Each seed has a separate receipt. Outputs are under `/work3/s234818/mosaic/runs/brd4-optimizer-research-20261206a/rank16-anchor-{17,18,29}`. The readout script takes the local artifact root and output JSON path. It reads the corresponding `results/` directories and the first 30 cohort triplets in `history/`. Keep the old fixed-state screen as `tiny-blend-replay.json` in the same artifact root.

Equal-length package hash `4e1d86cd491fd4086d92ec47b5bc5f29a5d62aac66e1bef4aedfdc7ffb70e6aa`. Replication package hash `5c0f37a93e4b0155dee75973fa745b7834cd4610eb42269a041cb05a092df54d`. The corresponding control directories are `rank16screen` and `rank16replicate` beside `rank16anchor`.

Initial trajectory package hash `2eaf6cf1adc49626c106d47313ff120632f43aca8a929f1132161039a1e0365a`. Use the scheduler receipt for resource arguments and confirm which seeds finished before interpreting aggregates.
