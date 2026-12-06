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

A replay of the original distillation experiment showed that the
teacher still recovered all 134 previously solved training misses
on a fresh forward pass. The direct and distilled students recovered
15 and 16 of those same examples. Their median distances to the
optimized codes were 2.92 and 2.76, versus 2.83 for the original
encoding. Thus this student learned little of the teacher even on
training rows. Its validation loss cannot be explained solely by
generalization.
