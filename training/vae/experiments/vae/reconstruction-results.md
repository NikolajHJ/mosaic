# Exact reconstruction study · 6 December 2026

The starting point is the frozen update-650422 VAE with its motif and
topology refinement layers. We compare exact stereo-free canonical
identity under a single hard decode. The goal is to improve exact
reconstruction of real graphs, retain standard-Gaussian raw argmax
validity above 99% and preserve aromatic and amide yield. See
[reproduction and methods](reconstruction-methods.md).

**The confirmed decoder adds a size-dependent bond score adjustment
and 6,663 trained parameters for local degree coordination.**
It improved exact reconstruction from **70.28% to 78.40%**
on 11,200 unused targets from the legacy test population. It
retained **99.186%** validity on a separate 50,000-draw Gaussian panel.
The portable name is `motifs-degree`.

| True heavy atoms | Test rows | Parent exact | Size calibration | Calibration + degree |
|---|---:|---:|---:|---:|
| 11–20 | 1,600 | 96.81% | 96.81% | 96.81% |
| 21–30 | 4,000 | 93.90% | 94.20% | 94.23% |
| 31–40 | 4,000 | 57.88% | 70.43% | 73.20% |
| 41–50 | 1,600 | 15.69% | 28.25% | 33.44% |
| Total | 11,200 | 70.28% | 76.66% | 78.40% |

Relative to the parent it gained 1,007 exact reconstructions and
lost 97. The paired gain was 8.125 percentage points [7.563, 8.687].
For targets with more than 30 atoms, the gain was 16.018 points
[14.941, 17.095]. Degree coordination adds 195 exact reconstructions
over calibration alone, +1.741 points [1.344, 2.138].
Overall reconstruction validity rose from 8,689 to 9,983 out of 11,200.
The total reflects the stratified test mix rather than a population-wide
estimate.

| Standard Gaussian, 50,000 matched draws | Parent | Calibration | Calibration + degree |
|---|---:|---:|---:|
| Native valid | 49,596 | 49,593 | 49,593 |
| Valid aromatic | 2,496 | 2,496 | 2,496 |
| Valid amide | 12,720 | 12,718 | 12,718 |

The candidate's 95% Wilson validity interval was 99.103–99.261%.
It cleared all locked tests, including a positive paired exact gain,
a positive gain above 30 atoms and motif non-inferiority.
Validity uses the standard sanitizer and connectivity check after
the final argmax. On 16 saved prior draws and 16 saved real inputs,
the portable CPU path matched the saved GPU canonical outputs.

## Where exact reconstruction fails

We sampled four equal groups from the legacy test panel for the short
Runpod diagnostic. We repeated the oracle on a separate validation panel
on DTU. Counts are attempts with the selected target labels substituted
in a bounded best-aligned slot order. Substitutions use the input graph.
They are diagnostic interventions. Exact output is evaluated as chemistry
identity, independent of how atoms are numbered.

| Panel | Attempts | Starting exact | Misses | Delete extra bonds | Add missing bonds | Both topology changes | Atom and charge only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Runpod legacy subset | 384 | 250 | 134 | 61 | 2 | 111 | 3 |
| DTU independent validation | 2,048 | 1,346 | 702 | 368 | 8 | 604 | 7 |

The intervention columns count newly exact molecules among the original
misses. In the 2,048-row panel, 686/702 misses contained an invented
bond in the chosen alignment and 298 were missing at least one bond.
The bond order intervention alone recovered one. Atom/charge and
topology together recovered 678. When adding a missing edge, the
topology intervention chooses the decoder's current best bonded
category, which recovers most misses without changing bond-order ranks.
Incorrect element or charge labels still contribute in the largest bin.
The alignment uses target information and approximate search on misses.
These are conditional recoverability counts, not causal attributions to
individual model layers.

### One shared threshold cannot fix ranking errors

On a different sample of 2,048 validation graphs, raising the no-bond
logit by 1.2 increased exact reconstructions from 1,356 to 1,458.
On 4,096 Gaussian draws the identical change reduced validity from
4,058 to 3,205. This motivates conditioning the correction on soft
predicted occupancy. The prior and real reconstruction distributions
see very different graphs at the decoder.

The base reconstruction loss weights absent bonds at 0.1
relative to present bonds. In an ideal classifier trained on
these weighted labels, that changes the learned bond-to-no-bond
odds by a factor of ten. This is one plausible contributor to
the overly permissive edge decisions. The trained model also
uses other losses and learned decoder layers, so the ablation
does not identify the loss weight as the sole cause.

| True heavy atoms | Attempts | Baseline exact | Exact with +1.2 | Misses separable by some per-graph threshold | Misses with true and false edge scores overlapping |
|---|---:|---:|---:|---:|---:|
| 11–20 | 512 | 499 | 505 | 8 | 4 |
| 21–30 | 512 | 477 | 484 | 17 | 16 |
| 31–40 | 512 | 322 | 366 | 92 | 81 |
| 41–50 | 512 | 58 | 103 | 96 | 268 |

The last two columns require compatible node labels and matching
best bonded classes in the inferred alignment. For a strict match,
every false edge must have a smaller presence margin than every
true edge. Higher overlap in the largest graphs gives a reason to
try per-edge supervision and joint degree prediction in addition
to calibrating the global bias.

The saved VAE loss weights absent bonds at 0.1 relative to bonded
classes. In an idealized classifier minimizing this weighted
cross-entropy, predicted odds are multiplied by the ratio of class
weights. This can tilt edge decisions toward presence. The checkpoint
has other training objectives and refinement layers, so the loss
weight alone cannot establish the cause. The measured threshold
sensitivity and ranking overlap give stronger evidence than the
loss configuration by itself.

## What latent refinement can recover

The first Runpod test was designed for 384 rows. It was interrupted
before its 20-minute diagnostic allocation expired so that the archive
could retain completed batches. 336 rows completed, including only
48 of the 96 41–50-atom targets. The other three groups each have
96 completed rows. The order within each size group was selected
before decoding.

| True heavy atoms | Completed | One-pass exact | Reached exact under matched latent refinement | Exact at step 96 |
|---|---:|---:|---:|---:|
| 11–20 | 96 | 93 | 96 | 96 |
| 21–30 | 96 | 88 | 94 | 94 |
| 31–40 | 96 | 56 | 87 | 87 |
| 41–50 | 48 | 9 | 27 | 23 |
| Total | 336 | 246 | 304 | 300 |

At least one assessed checkpoint recovered 58 of 90 misses with
bounded latent optimization. Straight canonical supervision recovered
56. Sampling four posterior latents on the full 384-row experiment
recovered nine of 134 misses. Median first-hit latent movement among
the 58 recovered cases was 2.73 in Euclidean norm, with a radius
limit of 5. This establishes that the frozen decoder can represent many
missed real graphs when provided better latent codes. A finite search
that fails does not establish that the graph is unrepresentable.

This mechanism relates to semi-amortized inference. The implementation
here minimizes a graph reconstruction objective with the input known
and the decoder frozen. It does not optimize the full variational
posterior or train through the optimizer trajectory. [Kim et al.](https://proceedings.mlr.press/v80/kim18e.html)

## Early training screens

The matched development panel has 1,024 molecules per size group.
Its baseline is 2,724 exact matches out of 4,096. Per-bin rates are
essential because these cohorts intentionally overrepresent large
molecules relative to the original legacy holdout.

| Variant | Exact / 4,096 | Change |
|---|---:|---:|
| Frozen motif decoder | 2,724 | — |
| Posterior mean residual, ordinary cross-entropy | 2,702 | −22 |
| Posterior mean residual, extra weight on errors | 2,703 | −21 |
| Presence-only residual, mild cross-entropy setting | 2,715 | −9 |
| Presence-only residual, separately weighted false positives and negatives | 2,535 | −189 |

These controls show that improving a given target with per-example
optimization does not imply a small learned encoder residual generalizes.
They also show why we compare different strengths on paired inputs.
The train/val/test identity and job details are recorded with every run.

### Calibrate only where large graphs need it

A presence residual trained to make a small signed correction on
wrong pairs performed better than the heavily weighted presence loss.
At strength 0.7 it gained 136 exact matches and lost 48, for 2,812
exact versus 2,724. That unrestricted adjustment reduced prior
validity from 8,137/8,192 to 7,772/8,192. Scaling it by expected
size kept all reported prior counts identical, with 2,792 exact
reconstructions. This shows that a correction which helps known
large graphs can hurt small random graphs if used everywhere.

Degree coordination starts from the same size-dependent correction
for each graph and adds information about individual atoms. It
learns the desired degree from the decoder's hidden atom states. Four
continuous symmetric updates use the current soft degree to coordinate
the scores of incident edges. They change only the absent-bond logit.
Prior generation and reconstruction use the identical decoder and
no source flag. The correction grows continuously with predicted size.

| Decoder · validation | Exact / 4,096 | Exact 31–40 / 1,024 | Exact 41–50 / 1,024 |
|---|---:|---:|---:|
| Frozen motif parent | 2,724 | 626 | 142 |
| Size-dependent shift only | 2,952 | 721 | 274 |
| Size-dependent shift and learned degree | 3,032 | 760 | 315 |

The first degree screen used 8,192 training graphs and 1,500 updates.
All three variants in the table gave 8,135 valid, 400 aromatic and
2,059 amide outputs on the matched 8,192 prior draws in that screen.
The shift alone accounts for 228 of the 308 additional exact matches.
The degree network added 80 more. A new-seed replication and a frozen
confirmation are required before attributing the result to the architecture.

### Distilling the refined latent did not improve one-pass recovery

The 48-step teacher recovered 134 of 266 misses among 768 training
examples. Its median successful displacement was 2.81. We trained
two residual encoders from the same weights on the same batches.
With direct reconstruction supervision they recovered 2,692 of 4,096
validation graphs. Adding the verified latent targets recovered 2,687.
Both fell below the untouched encoder's 2,724. The screening sample
is small for learning a 256-dimensional correction. An individual
solution can also be one of several equivalent latents. This argues
against deploying this particular distillation recipe.

### Independent training and nearby latent inputs

A second degree fit used 8,192 disjoint training molecules and a new
seed. It recovered 3,006/4,096 validation targets against the same
2,724 for the parent and 2,952 for size calibration alone.
For 41–50 atoms it recovered 307 against 142 and 274 respectively.
On its matched 8,192 standard prior draws, the reported counts
stayed at 8,123 valid, 414 aromatic and 2,147 amide. The test
fixtures include both full training membership sets for the second
fit and their verified zero overlap.

The size-only sweep established a usable range. The 1.2 shift with
midpoint 29 gave 2,920 exact matches. A shift of 2.4 at midpoint
31 gave 2,867. A shift of 3.6 at midpoint 31 gave 2,530, dropping
below the unchanged parent's 2,724. The smallest molecules were
almost unchanged. Large outputs can be underconnected by excessive
suppression.

We also checked the selected degree weights on perturbed encodings
of 384 validation examples per size range. Each target and decoder
used the same fixed posterior noise. At one posterior standard
deviation, among 41–50-atom targets the degree schedule gave
187/384 valid and 74 exact versus 59 valid and 27 exact for the parent.
Among 31–40-atom targets it gave 314 valid and 237 exact versus
230 valid and 175 exact. This samples a different distribution from
the Gaussian prior. It tests local reconstruction robustness around
known molecules, not downstream optimization.

## Why old reconstruction rates are hard to compare

We replayed the bundled epoch-45 checkpoint on the same 4,096
validation targets. It reconstructed 1,502 exactly, compared with
2,593 for the unrefined coordinated checkpoint and 2,724 for the
motif decoder. The older checkpoint emitted at most 27 atoms on
this panel. It got none of the 2,048 inputs above 30 atoms exactly
right. The current model got the atom count right on 1,974/2,048 of
those inputs. The compared checkpoints differ in training data and
architecture, so this check establishes the observed size mismatch
without isolating its cause.

| Decoder | Exact 11–20 | Exact 21–30 | Exact 31–40 | Exact 41–50 |
|---|---:|---:|---:|---:|
| Epoch 45 | 890 | 612 | 0 | 0 |
| Coordinated checkpoint | 999 | 950 | 557 | 87 |
| Motif checkpoint | 1,001 | 955 | 626 | 142 |

Each column has 1,024 attempts. Claims about the older checkpoint's
higher reconstruction scores on its original test distribution
cannot be transferred to this more size-diverse panel.

## Refining the latent of a supplied molecule

On a separate 768-row validation subset, a bounded 32-step search in
the frozen decoder improved recovery. The topology-weighted objective
gives extra weight to the most incorrect edge-presence decisions.

| True heavy atoms | One pass | Standard latent margin | Topology-weighted latent margin |
|---|---:|---:|---:|
| 11–20 | 190 | 192 | 192 |
| 21–30 | 179 | 188 | 188 |
| 31–40 | 121 | 169 | 173 |
| 41–50 | 27 | 79 | 114 |
| Total | 517 | 628 | 667 |

Each bin has 192 inputs. The largest-bin gain was 87 out of 192.
The solver checks exact graph identity against the supplied molecule,
retains successful latents and replays the final decode. It is an
option for recovering a usable starting latent from a known graph.
It cannot contribute to unconditional generation or one-pass
reconstruction counts. The paired job took 520 seconds on an A100.

## Where to apply the degree correction

With the same weights and 4,096 validation targets, applying degree
coordination last gave 3,032 exact matches. Applying it before the
two selective topology passes gave 2,990. Applying it before motif
attention gave 2,991, with 3,593 valid reconstructions versus 3,509
when the correction was last. The earlier placement can be useful
for pure validity. The final placement retained more exact input
identities. The confirmation uses the final placement.

## What changed in the remaining failure modes

On the exact same 2,048 diagnostic targets, degree coordination cut
the total misses from 702 to 530. Among those remaining misses,
412 had an extra bond and 414 had a missing bond. Before correction,
those counts were 686 and 298. Predicted size and nominal atom labels
are fixed by the parent, but approximate matching can shift the
labels used to describe residual errors. Replacing connectivity
from the target still recovered 432/530 misses, so ranking the
right individual pairs remains the major opportunity.

Fitting a general late pair residual on top of the degree decoder
had at best a small validation improvement. The mildest learned
gap adjustment gave 3,043 exact versus 3,032. Stronger adjustments
and the other losses lost matches. The confirmed decoder stops at
degree coordination.

The general bond head with a critical-error loss also recovered
more exact validation targets, from 2,724 to 2,890 of 4,096.
On 8,192 Gaussian draws, validity fell from 8,127 to 7,965
and amide yield fell from 2,103 to 1,450. Plain bond
cross-entropy lost exact reconstructions as well. Fitting a
presence residual with wider or stronger ranking penalties
also lost matches relative to the size calibration alone.

A replay of the original distillation experiment showed that the
teacher still recovered all 134 previously solved training misses
on a fresh forward pass. The direct and distilled students recovered
15 and 16 of those same examples. Their median distances to the
optimized codes were 2.92 and 2.76, versus 2.83 for the original
encoding. Thus this student learned little of the teacher even on
training rows. Its validation loss cannot be explained solely by
generalization.



The stronger teacher-only fit resolved that fitting problem on the
training split. It reproduced 121/134 teacher hits and reduced the
median error to the teacher latent from 2.83 to 0.17. It then got
**2,347/4,096** held-out targets exact, versus **2,724/4,096** for
the original encoder. Anchoring the student to the original encoding
made that trade-off less severe, but the strongest anchored result
was still **2,654/4,096**. Distillation through this encoder adapter
did not transfer the lookup-like success of fitting individual
latents. Decoder-side topology correction had the stronger held-out
evidence in this study.

## Checks beyond the pooled exact rate

The exact gain persisted with scaffolds as the resampling unit.
On the 11,200-row panel, the scaffold-cluster bootstrap 95% interval
was **+7.04 to +9.29 percentage points**. For 10,557 molecules whose
scaffold was absent from the 8,192 adaptation examples, exact
matches rose from 7,228 to 8,138. Scaffold absence is with respect
to the degree layer's training set. It does not assert absence
from the larger base VAE pretraining corpus.

Many of the remaining failures are close to the target in bond
topology. On the 2,048-row diagnostic, of 432 misses that the
target-topology substitution resolved, 129 had at most one
presence disagreement, 220 at most two and 332 at most four.
Those counts depend on the selected slot alignment. The largest
targets still had a median of three presence disagreements
among the 271 topology-recoverable misses.

On the validation oracle, the 41–50-atom bin had 2,626 wrong
bond labels among 489,701 occupied pairs in the parent and 1,430
with degree coordination. Pair error fell from 0.536% to 0.292%.
That bin had 70 and 164 exact molecules out of 512, respectively.
The denominator includes nonbonds, so a high pair-wise score can
coexist with many wrong molecular identities.

The edge audit localized 416 of 898 extra edges to endpoints
that were two bonds apart in the target. It also found 154 of
903 missing edges across disconnected predicted components.
Only three incorrect topologies already had every target
degree correct. The remaining errors therefore include both
wrong neighbor choice and wrong degree. A degree-preserving
edge-swapping layer alone would leave many misses unresolved.

The path-context pilot supplied two explicit features to the
late presence head. It counted the strongest two-edge path
and separated indirect three-edge paths from immediate
backtracking. On matched validation, the mildest correction
gave 3,040 exact versus 3,032 for the degree decoder. The
same mild loss without the extra features gave 3,043. Both
stronger path corrections lost matches. The mild path arm
preserved the same validity and motif counts on 8,192
Gaussian draws. These results do not support adding it to
the confirmed model.

The shared matched-panel evaluator replayed all 4,096 validation
inputs through the same three arms. It reproduced all 12,288
stored outcome records, including failed outputs.

For real inputs, the number of reconstructed graphs that retained
at least one aromatic ring when the target had one rose from
8,398 to 9,565 out of 10,686. Exact aromatic-ring counts rose
from 8,343 to 9,498. Amide presence was retained in 5,381 to
6,235 out of 6,916 amide-bearing targets. Improved validity
contributes to these increases because invalid outputs count
as misses. The degree layer changes only bond presence scores
and does not directly fit aromatic or amide labels.



Using the degree decoder with the same 768 known inputs gave
563 exact results in one pass, 642 within eight topology-weighted
updates and **687/768** within 32. The 41–50-atom bin went from
54 exact in one pass to 93 within eight updates and **128/192**
within 32. At the full budget, the new decoder fixed 34 more
inputs and lost 14 relative to the original decoder with the
same refinement. All reported solutions survived replay.
The median refined latent displacement for newly solved cases
was 1.85 in L2 units. This search uses the supplied input graph
and is separate from unconditional decoding.

## Transfer to the added PubChem holdout

On 5,108 additional test targets, exact reconstructions increased
from **4,611 to 4,674**. The gain was +1.23 percentage points
[0.93, 1.54]. On all 1,108 held-out targets in the 31–40 atom
bin, the parent got 829 and the degree decoder got 890
(74.82% to 80.32%). This split had no added targets above
40 atoms. Shuffling all atom slots and padding for 256 of its
larger graphs produced identical posterior means and identical
hard output labels via the normal canonical input path.

Re-encoding a generated graph is still a weakness. From
4,096 matched Gaussian draws, 4,016 outputs per arm could be
losslessly canonicalized for the encoder. Reconstructing from
the new posterior mean kept exactly **623/4,016 (15.5%)** of
those identities in either arm. A valid generated graph can
therefore land at an encoding that decodes to a different
valid graph. This remained true after the degree correction.

## What the Gaussian panel does and does not establish

Of the 50,000 matched standard-Gaussian draws, only two produced
occupied counts above 30, and neither graph was valid. The degree
decoder left 49,977 complete outcome records unchanged. Thus the
Gaussian panel confirms preservation at the sizes the frozen
model already generates. Large-molecule reconstruction gains do
not imply strong large-molecule coverage under that prior.

We tested a size-conditioned sampler through the frozen degree
decoder. The reference encodings came from the training split.
Each arm used 2,048 draws per size range.

| Sampling strategy | Valid 31–40 | Unique outside cohort | Valid 41–50 | Unique outside cohort |
|---|---:|---:|---:|---:|
| Standard Gaussian | 0 | 0 | 0 | 0 |
| Full covariance Gaussian fitted to encodings | 131 | 131 | 11 | 11 |
| Encoded training means | 1,829 | 210 | 1,265 | 368 |
| Half posterior standard deviation around training means | 1,817 | 308 | 1,212 | 492 |
| Full posterior standard deviation around training means | 1,680 | 432 | 1,060 | 541 |

The right-sized valid counts include anchors that reconstruct
exactly. Unique counts exclude every identity in the 24,576-row
training cohort used by this study. They do not measure novelty
against the full pretraining dataset. The fitted Gaussian had
little support for valid 41–50-atom graphs even after estimating
cross-coordinate dependencies. Perturbing known encodings was
a much stronger source of candidates at fixed decoder weights.

We replayed the same 2,048 proposals per arm with the parent
decoder. Full posterior perturbations in the 41–50-atom range
gave **430/2,048** valid in-range graphs with the parent and
**1,060/2,048** with degree coordination. The gain was +30.76
points [28.57, 32.95]. Half posterior perturbations gave
569 versus 1,212. The fitted full Gaussian was weak for both
decoders and the change went the other way there. It gave 218
versus 131 valid graphs in the 31–40 bin and 20 versus 11 in
the 41–50 bin. The latent source matters for this correction.

A separate experiment perturbed held-out validation encodings
with matched isotropic noise of standard deviation 1.0 per
latent coordinate. At 41–50 atoms, validity rose from 59 to
187 out of 384 draws and exact reconstructions from 27 to 74.
At 31–40 atoms the corresponding counts were 230 to 314 valid
and 175 to 237 exact. The gain near real encodings also appears
outside the training anchors used by the conditional sampler.

## Architecture implications

On an A10, median decoder-only latency for 16 large encoded
inputs was 117.3 ms for the parent and 118.5 ms for the degree
decoder. For a single large input, it was 90.3 and 91.9 ms.
On 128 large encoded inputs, a random probe of the relaxed
probabilities had finite, nonzero gradients in both arms. The
95th-percentile norm fell from 220.9 to 98.5. Four directions
still reversed across an L2 displacement of 0.01 in each arm.
The same probe on 128 Gaussian draws gave near-identical results
between the arms. These are decoder probes, separate from a
downstream scoring objective.

The results support testing connectivity supervision before
increasing latent dimensions. Start by measuring invented and
missing edges separately by input size. A plausible next training
change is to focus the late decoder on the highest-scoring
wrong neighbors for each atom, with a matched Gaussian guard.
Include a degree-only control. Score on whole-graph exact identity,
because almost all individual absent-pair predictions can be
correct while the molecule is still wrong. The historical
[GraphVAE study](https://arxiv.org/abs/1802.03480) also used
one-shot probabilistic graphs and reported more difficulty
at larger sizes.

An alternative comparison would evaluate a scaffold-first decoder.
The [junction-tree VAE](https://proceedings.mlr.press/v80/jin18a.html)
uses substructure assembly to coordinate graph construction.
Its discrete assembly path differs from the continuous logits
required by the current optimizer. An invertible method such as
[MoFlow](https://arxiv.org/abs/2006.10137) is another baseline
for reconstruction. Its training-set inversion results and
validity correction should be evaluated separately from
held-out native argmax and relaxed-gradient behavior.



## Compute and reproducibility

Runpod supplied one A40 allocation for the time-sensitive oracle
diagnostic and the time-boxed latent search. The provider billed
**US$0.13687** including disk. The pod was deleted after copying
its outputs. The optimizer ran to its time limit and wrote 336
completed rows out of 384, so its recovery rate uses 336 as the
denominator. All subsequent fits and larger validations ran on
DTU. The machine-readable registry records named jobs, source
digests and archived outputs. The packaged decoder and checkpoint
remain opt-in on the research branch.

The first launches of the transfer, edge audit and size-prior
jobs exited before inference because the launcher duplicated a
module prefix. Their `-v2` jobs use the verified entry points.
