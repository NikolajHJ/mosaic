# A BRD4 optimization benchmark should reward repeatable gains on different molecules

Pilot session · 6 December 2026 · [How to open the interactive report](methods.md#reopen-the-report) · [Data](readout.json) · [Compute](jobs.json)

**Recommendation.** Aim for a high probability of finding a useful new compound from each reasonable start. Nearby starts should produce comparably good compounds. Across distant starts, keep several distinct, equally credible solutions. A repeatable score, a repeatable graph and a repeatable molecular pose are three different outcomes. Nothing here establishes affinity of a generated compound or a global optimum.

A follow-up isolates rank-16 Newton and tests frozen hard-molecule blending. [Matched Newton pilot and discrete ranking results](rank16-anchor.md).

## First priority · Make the relaxed gain survive argmax

Define the signed gap as **valid hard loss minus relaxed loss at the same latent**. Positive means that the soft prediction is optimistic. A small absolute gap is useful only alongside a good hard score. A hard mixture can have zero gap by construction. A frozen, poor molecule can also have zero gap.

In the first 12 historical Tiny Newton paths, ranking the valid states by relaxed loss selected a different graph from ranking by hard loss in **9/12** runs. The mean hard-score penalty was **0.0227**, reaching 0.0798 in the worst run. In guarded SGD it was 0.0058. Saving the best valid hard state is the first change to make.

### During search

Keep the relaxed decoder for derivatives. Scan the nine trial lengths, skip invalid graphs, cache distinct hard scores and choose the trial with the largest hard improvement. If no graph improves, allow relaxed descent only within the same labeled graph. We tested relaxed SGD and rank-16 directions, a hard forward with a straight-through gradient, and an adaptive blend. The 15 attempts start at the same three Base founders.

| Search rule | Valid attempts | Mean absolute gap ↓ | Optimistic error ↓¹ | Best hard gain ↑ | Fresh hard gain ↑² | Seconds/start |
|---|---:|---:|---:|---:|---:|---:|
| Guarded SGD, relaxed acceptance | 34/45 | 0.01281 | 0.01281 | 0.03477 | 0.02494 | 41 |
| Argmax-first SGD | 45/45 | **0.00405** | 0.00173 | **0.03857** | **0.03138** | 35 |
| Guarded Newton, relaxed acceptance | 39/45 | 0.01267 | 0.01257 | 0.02520 | 0.01630 | 474 |
| Argmax-first Newton | 45/45 | 0.01759 | 0.00057 | 0.03599 | 0.01909 | 371 |
| Hard forward, straight-through SGD | 45/45 | 0.00910 | 0.00041 | 0.03251 | 0.02638 | 44 |
| Adaptive blend SGD | 45/45 | 0.00657 | 0.00118 | 0.03023 | 0.02344 | 43 |

¹ Mean of the positive part of the signed gap. All gap columns use the unblended T = 1 decoder at valid attempts, averaged within each start and then equally across starts. Invalid attempts remain in the validity denominator. Rejections can repeat a state.

² Gain over the founder with the winner fixed, on 12 fresh canonical slot assignments. Data are paired by start. Times exclude setup and terminal fitting. The policies differ in caching, trial selection, validity gating and score-call budgets.

**Argmax-first SGD is the first challenger to benchmark.** Absolute gap was 68% smaller. Fresh-order gain improved on two of the three starts. Argmax-first Newton increased absolute mismatch, but reduced optimistic error by about 95%. Its signed mean was −0.01646. Many new hard molecules scored *better* than their soft predictions. Both directions preserved all 45 committed states by construction. The output-quality comparison matters more than monotonicity.

**The adaptive blend worked as a control on the forward signal.** Its actual gradient-center input was within 0.00413 of the hard loss on every attempt, with mean absolute discrepancy 0.00189. It needed no hard admixture on 29/45 centers, weight 0.5 on 14 and 0.8 on two. It did not beat argmax-first SGD on the fresh discrete score. Its warm gap was still 0.00657. The method claims no true derivative through argmax.

### After selection

Fit only the latent to the chosen discrete labels. Keep the most confident matching iterate, with displacement bounded by 2. This improves representation fidelity. The hard graph and its original score are **identical** before and after. No binding gain is implied by a lower gap.

| Mean absolute gap at fixed graph | Six relaxed-search winners | Six largest valid positive gaps in prior Base runs |
|---|---:|---:|
| Original, T = 1 | 0.009249 | 0.024557 |
| Cool only, T = 0.25 | 0.001065 | 0.012513 |
| Fit labels, T = 1 | 0.001054 | 0.010802 |
| Fit and cool, T = 0.25 | **0.000004** | 0.005694 |
| Fit and choose T by confidence, strict budget | 0.000013 | **0.000101** |

The six winners encode five unique graphs. Fitting raised label retention after small perturbations from 85/96 to 96/96. Fixed cooling alone changed no argmax boundaries. Fitting plus cooling reduced expected element mismatches from 0.818 to 0.00022 and bond-presence error from 2.022 to 0.00023. Median gradient norm shrank from 0.0522 to 0.0000057. One stress case still had a 0.0291 gap after fixed cooling, and one straight-through winner remained 0.0327 away.

**A molecule-specific temperature handled the outliers.** We chose the highest temperature for which the summed probability of alternatives across 350 atom, charge and bond labels was at most 0.005. In 24 selections (21 different compounds), including the stress cases, the largest absolute Base gap was **0.000533 without fitting** and **0.000453 with fitting**. The median temperature rose from 0.0146 to 0.338 after fitting. With no fit, one case needed T ≈ 0.0000034 and the largest gradient norm was 18.7. Finite-precision arithmetic gave a maximum actual mass of 0.005021 before fitting and 0.005000003 afterward. There is no general bound on contact loss from this threshold. [Temperature rule](../confidence_temperature.py) · [Experimental protocol](methods.md#the-relaxedargmax-gap)

Do not cool the entire optimization to a vanishing gradient. Keep a warm search state and a separate discrete incumbent. Use label fitting or adaptive cooling for a faithful export or a controlled restart. Always rescore the actual argmax with fresh slot assignments and a geometry-sensitive check. If confidence fitting fails, keep the exact validated graph and report the residual.

## Other pilot results

### Does Newton buy better steps?

Three Protenix Base founders, 15 update attempts per method. Means across seeds 17, 18 and 29. Lower losses are better. An unchanged valid founder remains eligible. The methods use the same relaxed objective. Neither validity nor docking decides which steps are accepted.

| Direction | End relaxed ↓ | Best valid hard ↓ | Fresh gain ↑¹ | Valid ends | Seconds/start² |
|---|---:|---:|---:|---:|---:|
| Guarded SGD | −0.1826 | −0.1488 | 0.0249 | 2/3 | 41 |
| Damped rank-16 Newton | −0.1554 | −0.1393 | 0.0163 | 2/3 | 474 |
| Rank-16 trust region | −0.1320 | −0.1262 | 0.0120 | 2/3 | 344 |
| L-BFGS direction | −0.1563 | −0.1424 | 0.0200 | 2/3 | 47 |
| Decoder metric | −0.1414 | −0.1316 | 0.0123 | 3/3 | 67 |

¹ Select by original hard loss. Freeze the graph and compare it with the founder on 12 fresh slot assignments. Same model and pocket.

² L40S, excludes shared setup and later rescoring. Trust-region time includes a diagnostic gradient comparison.

SGD led on mean relaxed loss and on valid hard quality both before and after fresh rescoring. Damped Newton won against SGD on seed 18, lost on 17 and tied on best valid hard loss for 29. Its median direction cosine with the negative gradient was 0.54, 0.56 and 0.36 on these starts. Here Newton really changed the direction. L-BFGS was competitive with Newton at a tenth of its cost. The decoder metric produced valid ends on all three starts. These are small pilots at fixed historical rates.

The adaptive trust region won 37 of 45 **one-step** comparisons against an equal-length gradient proposal from the same center. Its median advantage was only 0.00029. It still lost to guarded SGD on final relaxed loss in all three trajectories. At the first step on seed 17 the quadratic predicted a 0.507 reduction and the loss actually rose by 0.021. The radius fell as low as 0.00049. Finding a better *direction at a given length* and choosing useful *step lengths over a run* are separate problems.

At nine fixed Newton centers the gradient replayed exactly. The median relative error of a central loss slope along steepest descent was 0.4% at radius 0.000125, 7.1% at the Hessian probe radius 0.0025, and 94.3% at the maximum step of 0.5. Only 3/9 full-length gradient steps were downhill. Numerical repeatability does not guarantee an accurate quadratic over the proposed step.

The first 12 completed slots of the ongoing [Tiny study](../cohort.md), 60 attempts each, tell a different story. Relative to guarded SGD, Newton gained another **0.052** on final relaxed loss (paired 95% bootstrap interval 0.022 to 0.083, 10/12 wins). Its advantage for the **best valid argmax** was **0.030** (−0.001 to 0.065, 5 wins, 5 losses, 2 ties). Valid ends were 9/12 Newton, 7/12 guarded SGD and 0/12 plain SGD. Plain SGD uses the same LR 60 and was not tuned independently.

Tiny Newton visited 7.5 distinct valid graphs per start versus 4.1 for guarded SGD and took about 4.5× as long. Its best-of-run score enjoys more opportunities to win. Tiny and Base here differ in seed set, run length, accelerator and raw gradient cap. This does **not** isolate a model-size effect. The [ten-start Base study](../base10.md) tests matched model sizes for Newton only. Paired Base SGD is the missing comparison.

### Should different initializations converge?

All exact replays matched the original latent paths (maximum relaxed difference 3 × 10⁻⁸). At distance 0.10, four of six nearby starts retained the original graph. After six updates, **neither method produced the same valid molecule as its clean run in any of the six comparisons**. Each pair compares the perturbed path with its method's clean path, so an invalid clean endpoint can affect both signs.

| Median after six attempts | Guarded SGD | Damped rank-16 Newton |
|---|---:|---:|
| Latent separation, from 0.10 | 0.846 | 0.938 |
| Absolute relaxed-loss difference | 0.0237 | 0.0119 |
| Absolute difference in best valid hard loss | 0.0057 | 0.0242 |
| Both endpoints valid | 3/6 | 6/6 |
| Same initial graph only, relaxed difference | 0.0174 | 0.0215 |

These are three directions with both signs, across three founders. Newton preserved validity better in this pilot. The apparent advantage in relaxed-score stability reverses when considering only the four starts that initially had the same graph. There is no evidence here that Newton broadly reduces initialization sensitivity or escapes more local minima.

**Decoding and optimization have different sensitivities.** At perturbation radius 0.10, 80/96 founder decodes retained their graph, as did 265/320 around deduplicated best valid Base points. No optimization was performed in this test. The six-step experiment above adds trajectory effects.

**Same graph does not certify a minimum.** From the JQ1 encoder mean to a corrected latent, 18 of 21 sampled points, spanning 5.08 latent units, decoded to the same connectivity. At radius 0.50 the first exact point retained JQ1 in 17/32 perturbations. The fitted point retained it in 32/32. Both enantiomers have identical VAE labels and corrected latents. The [earlier recovery experiment](../ligand_recovery.py) began with an invalid reconstruction. A single wrong bond explains the unperturbed start. Supervised latent fitting repaired it by update 10. This gives us a [positive control](jq1-anchors.npz). It does not demonstrate target-blind recovery.

**Keep diversity at selection time.** In the 12-start Tiny subset, each guarded method returned 12 distinct best valid graphs. Mean pairwise fingerprint distance was 0.868 initially and 0.890–0.891 after optimization. Most diversity was already present. From Newton's 60 distinct valid improvements, the five top scores represented two starts (mean loss −0.402, distance 0.684). Keeping the best and taking farthest neighbors from the top 20 represented five starts (−0.345, distance 0.893). This costs no model calls. Set a quality floor before doing this so novelty cannot compensate for poor quality. This is a simple portfolio rule inspired by [quality-diversity search](https://arxiv.org/abs/1504.04909).

### Can the VAE reach representative chemistry?

The posterior mean recovered the connectivity of **53/57 measured** and **7/47 generated** compounds. Fitting the latent to known labels for 40 steps raised this to 56/57 and 41/47. One measured compound was rejected by the representation. The generated sample comes from three starts and correlated graph edits. The observed difference can reflect unusual chemistry and the effect of canonical re-encoding on atom slots.

All 47 generated graphs had unspecified stereocenters (median 6) and only 10 had an aromatic ring. All 57 measured compounds had an aromatic ring. Median fingerprint similarity to the closest compound in the external BRD4 series was 0.173 for the generated graphs versus 0.385 and 0.552 for the measured series. This shows a distribution shift. It does not make aromatics a requirement or novel chemistry intrinsically bad.

All 29 AlphaLisa compounds reconstructed with exact slot labels. We optimized from three: the most, middle and least potent. Only the strongest start changed connectivity after six Newton steps (ring N → S). The new graph improved raw contact by 0.0069 and fresh-order contact by 0.0114, with all 12 assignment differences favorable. But the direction cosine with SGD was at least 0.9995. **SGD at LR 656.95 reproduced the same graph and the same hard gain.** Ordinary LR 60 SGD changed none. In this case the key difference was step scale. The analogue's binding and stereochemistry remain unknown.

## Which scoring models earn a role?

Within-assay Spearman correlations are oriented so positive values indicate better potency ranking. We compared a BD1 counter-screen in a BD2-selective series with a narrower 25-atom BD1 series. The former has only nine distinct labels. The dashboard shows descriptive bootstrap intervals. Related compounds, possible training overlap and the absence of balanced nonbinders prevent a general verdict on a model.

| Readout | TR-FRET, 28 compounds | AlphaLisa, 29 compounds |
|---|---:|---:|
| Protenix Base contact, six atom orders | Only one fits the mask | +0.15 |
| Nesso-1 affinity scalar | −0.38 | +0.07 |
| Nesso-1 binder classifier | −0.50 | +0.43 |
| Boltz-2 affinity scalar | −0.15 | Not scored |
| Boltz-2 binder classifier | −0.10 | Not scored |
| Equal mean of two ranks¹ | −0.33 | +0.20 |
| Five-neighbor ligand-only baseline | +0.37 | +0.14 |
| Same baseline, exclude close analogues | +0.37 | −0.01 |

¹ Nesso affinity with Boltz affinity for TR-FRET and with six-order Base contact for AlphaLisa. This post hoc control gives little support for simply averaging them. [Assays and inclusion rules](methods.md#local-sensitivity-chemistry-and-assay-controls)

**Protenix Base** remains the standard for optimizing contact and comparing optimizers. Tiny remains useful for fast iteration. Contact ignores bond order and stereo in this interface. Six new atom assignments cut the original winner's gain over the founder from 0.034 to 0.023 on seed 17, from 0.102 to 0.059 on 18, and from +0.006 to **−0.006** on 29. Selecting by the average over six other assignments gave held-out gains of 0.023, 0.062 and 0.000. It kept the founder on 29. A further 12 assignments gave the original seed-29 winner a small +0.0034 gain (7/12 favorable, SD 0.0087). The sign depends on the order sample. This suggests cheap rescoring of shortlists before altering the optimization loop.

**Nesso-1** is useful for a fresh second opinion and disagreement checks. Use its classifier for discovery and its affinity scalar cautiously within binder series. Fresh inference succeeded on 44/47 generated molecules. Their median binder score was 0.091. Active and inactive JQ1 both scored about 0.98. A change in a fixed-crop scalar can vanish with a new conformer or crop. The gradient protocol uses the scalar, even though the worker metadata also describes a separate classifier. [Nesso-1 report](https://www.valencelabs.com/wp-content/uploads/2026/07/nesso1.pdf)

**Boltz-2** can audit poses and provide a second affinity readout. Its affinity data and architecture overlap with Nesso's, so agreement is correlated evidence. [Boltz output definitions](https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md) · [Nesso-1 training details](https://www.valencelabs.com/wp-content/uploads/2026/07/nesso1.pdf)

On [active S-JQ1 versus inactive R-JQ1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3010259/), the unrestrained Boltz panel returned the active configuration for both structures. Active JQ1 matched the crystal within 0.28 Å. Repeating just the pair in three seeds reproduced the R → S error **3/3 times**. Enabling physical potentials gave the requested R geometry **3/3 times**, yet both classifier outputs stayed near 0.99 and predicted affinity remained nearly identical. Use restraints and verify stereochemistry from coordinates. Getting the pose geometry right still did not recover experimental stereoselectivity here.

**Vina** should be checked with several preparations and physical pose filters. The seed-18 joint Newton endpoint scored 1.163 kcal/mol better than Protenix-only Newton over five paired repeats, but 0.275 worse than the founder on average (paired SD 0.544). It beat the founder three times. MMFF reached its iteration limit in 48/85 preparations. The exceptionally good Tiny contact candidate averaged −3.80 kcal/mol versus −8.49 for JQ1. Their compositions, sizes and stereo specification differ.

The two best JQ1 Vina scores were about 5 Å RMSD from the crystal and missed the triazole–Asn140 contact. Three slightly worse scores were within 0.52 Å. A positive-control failure matters more than several decimal places of energy. [JQ1 stereoselectivity and contact](https://pmc.ncbi.nlm.nih.gov/articles/PMC3010259/) · [PoseBusters](https://pubs.rsc.org/en/content/articlehtml/2024/sc/d3sc04185a)

## What to change next, in order

1. **Optimize and measure the hard molecule.** Make transfer from relaxed to hard the first endpoint. Show warm and hard losses, selection regret and held-out hard gain together. Benchmark the argmax-first rule and retain a warm exploration copy. Quantify the effect on new graph discovery before making it a default.
2. **Define a valid output.** Archive distinct valid graphs at every attempt. Resolve stereo, charge and protonation, check conformer strain, clashes and pocket occupancy. Record failures. For lead refinement require a prespecified core or similarity to the parent. For discovery retain several scaffold families. Keep the final relaxed loss as an optimization diagnostic and report best valid and end outcomes separately.
3. **Make the scorer pass controls.** Test measured BRD4 BD1 actives, close inactive analogues, wrong stereoisomers and unrelated pockets. Separate assays, then hold out compound series, documents and pockets. Measure within-series ranking and enrichment against property-matched negatives. Rerank a small fixed number of valid candidates per start using fresh slot assignments and poses. Freeze the shortlist before the independent evaluation. Reserve actual BRD4 measurements for the strongest claim. [Failure modes in molecular optimization](https://pubmed.ncbi.nlm.nih.gov/33386095/)
4. **Complete the fair Base comparison.** Pair guarded SGD with Newton on the same saved Base founders and 60 attempts. Include a cheap alternative only if this pilot justifies it. Tune each arm on disjoint starts, freeze all choices, then compare paired gains, failure rate, best valid and end scores. Repeat with an equal scorer-call budget including independent SGD restarts. Use the founder as the resampling unit. The primary discovery endpoint should be the number of distinct scaffold families passing fixed quality gates per budget, plus the fraction of starts yielding any qualifying improvement. [Practical molecular optimization benchmark](https://papers.neurips.cc/paper_files/paper/2022/file/8644353f7d307baaf29bc1e56fe8e0ec-Paper-Datasets_and_Benchmarks.pdf)
5. **Spend curvature only when it helps.** Use cheap descent for most steps. On stagnation, compare a damped rank-16 proposal with a steepest-descent candidate from the same center. Score each once. Adapt the damping or radius using predicted versus realized reduction. Fall back to the gradient when curvature predictions fail. A decoder-space change limit or [adaptive cubic regularization](https://doi.org/10.1007/s10107-009-0286-5) are alternatives. Our negative trust-region result argues for testing these against the current safeguards before replacing them. [Quadratic trust regions](https://doi.org/10.1137/0904038) · [Decoder geometry](https://proceedings.mlr.press/v151/arvanitidis22b.html)
6. **Combine objectives only after validating them.** In two archived Tiny + Nesso Newton paths, a starting weighted gradient-norm ratio of 2.5 became a median of 25 and 43. Only 25/40 and 28/67 accepted moves improved both losses. First try optimizing Base with the second validated readout as a shortlist constraint. If both must drive the update, solve for a common descent direction with separate gradient scales. Hold all weights fixed inside each curvature build and trial comparison. If the objectives conflict, retain the non-dominated alternatives. [Multi-objective gradient methods](https://arxiv.org/abs/1810.04650)

For local stability, compare exact repeats, small moves that preserve the founder graph and small moves that change it. Measure divergence of valid molecules, best valid losses and fresh poses over updates. For global diversity, compare distant starts **after** applying the same quality gates. A finite multistart experiment cannot certify a global minimum. No more long campaigns or changes to optimizer defaults were made in this session.
