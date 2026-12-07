# Raising aromatic yield in the compact VAE

The 7 December 2026 study started from the 256-dimensional compact VAE and the
joint aromatic and amide setting from the [previous pilot](compact-aromatic-pilot.md).
The target is at least 20% valid raw argmax molecules with an aromatic ring.
The evaluation also tracks raw validity, paired exact reconstruction, other
motifs, ring and scaffold diversity, and replay of available training rows.
Mosaic's published decoder and checkpoints are unchanged.

## What we tested

1. **More shared-atom bond messaging.** Compare no message passing with one,
   three and five same-weight steps. Potential edges communicate through
   each common endpoint. The receiver can also update no-bond logits.
   The normalized total logit budget and training batches match across
   passes. The line graph of a simple six-ring has diameter three. More
   passes can transmit context beyond the perimeter but do not by themselves
   couple the final bond-type choices. Bond-centered messages are an
   established operation. [Yang et al.](https://doi.org/10.1021/acs.jcim.9b00237)
2. **Teach chemically verified rings.** Compare the three-pass closure arm
   with one limited to changes in existing bond orders. Both learn from
   complete native-graph targets, with guards on unrelated bonds. A separate
   offline audit estimates the number of such targets available in prior
   samples before any learning.
3. **Shift the Gaussian prior.** Fit a regularized conditional covariance,
   a mean shift, and linear and nonlinear aromatic and failure predictors
   on the same saved joint outputs. Compare fixed latent displacement radii
   without resampling or changing reconstruction.
4. **Sample local real-molecule posteriors.** Evaluate posterior jitter and
   same-size latent-neighbor blends around aromatic training examples.
   Report known and unseen aromatic outputs separately. Reconstruction
   still uses its original encoded mean and decoder.
5. **Predict one whole ring jointly.** Fit a scorer for candidate perimeters
   and give each bond in a proposed ring the same margin relative to its
   strongest alternative. The order mode preserves existing connectivity.
   The closure mode permits adding one bond. A wider alphabet and the
   three-pass bond head as a source of context are separate arms. Motif-level
   decisions are also explored in hierarchical molecular graph decoders.
   [Jin et al.](https://proceedings.mlr.press/v119/jin20a.html)
6. **Sample neighborhoods of generated aromatic latents.** Compare isotropic
   steps and steps orthogonal to the gradient of aromatic bond margins.
   Exact repeats of the center and overlap with the original panel and
   training cohort are recorded.
7. **Distill whole-ring coordination into a continuous head.** Use verified
   complete targets from the best structured order arm to train a new dense
   head. Compare three passes with margin loss alone, three with an additional
   penalty on the spread of target bond margins, and five with that penalty.
   The student does not run the discrete shortlist.

## Measurement and implementation

The [shared runner](compact_aromatic_common.py) verifies the compact checkpoint
digest, bitwise frozen-control bond logits, and a finite nonzero latent
gradient. Screening and confirmation use different Gaussian seeds. Comparisons
share the ordered Gaussian draws and, where a decoder changes, the same
held-out canonical molecules. A raw sample is one final argmax and the common
chemical evaluation. Unknown and invalid outcomes remain in the denominator
and in the saved compressed per-draw records. The validity and identity
checks run independently of aromatic target discovery.

The [line head](../../src/latentmol/models/line_bond.py) uses four attention
heads and preserves symmetric bond logits. The new zero-pass arm retains
local pair features and endpoint bond counts but disables messages. The
[training runner](compact_aromatic_bonds.py) fits heads on fixed float16
inputs from the frozen parent. Model comparisons run in float32. At
inference only the experimental generation-side correction is applied,
using the existing continuous routing weight. The bond-only experiments do
not modify atom or charge logits.

The [structured readout](compact_aromatic_structured.py) constructs a
bounded shortlist of chordless five- or six-membered perimeters from the
frozen parent graph's intermediate labels. Training verifies hypothetical
whole-ring targets with RDKit. Inference uses only learned scores and a
shared margin before the final argmax. No chemistry check, repair, filtering,
or repeat draw is used to change that final result. The shortlist and its
winning index are discrete. Gradients propagate through the selected
proposal's relaxed inputs and output, so the readout is piecewise
differentiable. The first carbon pilot activated the common margin above a
score threshold. The second version interpolates the common margin from
below the weakest existing margin, which removes the hard activation jump
while keeping all proposed bonds synchronized as the routing weight changes.

The [shift](compact_aromatic_prior.py),
[posterior](compact_aromatic_posterior.py) and
[Gaussian neighborhood](compact_aromatic_neighborhood.py) runners define
different sampling distributions over the frozen decoder. Report those
separately from architectural improvements on unmodified Gaussian latents.
Novelty is measured relative to the available training cohort and saved bank
where applicable. It should not be read as novelty against the entire corpus.

## Initial results

The offline [opportunity audit](compact_aromatic_audit.py) used 8,192
saved joint outputs from a different panel. It found 457 aromatic outputs,
93 invalid outputs, 3,151 additional graphs with a valid order-only
proposal and 4,286 more with only a closure proposal. The audit is an
estimate of reachable chemistry under this teacher's edits. It is not a
generation measurement.

The matched screening jobs used seed 26127101, 8,192 independent Gaussian
draws and 2,048 validation graphs for architectural arms. The joint update
produced 468 aromatic molecules and 8,122 valid outputs on these draws.

| Screen arm | Valid / 8,192 | Aromatic / 8,192 | Exact / 2,048 |
| --- | ---: | ---: | ---: |
| Frozen compact | 8,127 | 397 | 2,024 |
| Joint aromatic and amide update | 8,122 | 468 | 2,024 |
| Three-pass closure head at strength 0.6 | 7,952 | 539 | 2,024 |
| Five-pass closure head at strength 0.6 | 7,917 | 566 | 2,024 |
| Three-pass bond order head at strength 1.0 | 7,344 | 1,117 | 2,024 |
| Carbon whole-ring order at 0.22 calibration | 8,123 | 2,261 | 2,024 |
| Carbon whole-ring order or closure at 0.5 calibration | 8,123 | 4,360 | 2,024 |

Increasing the number of passes did not solve partial aromatic assignments.
Kekulization-related failures dominated the increase in invalidity.
The strongest carbon structured arm produced 53.22% aromatic molecules with
99.16% validity on the same screen. The order-only arm produced 27.60% with
the same validity. Both kept the exact-match membership unchanged. The
locked order arm uses the lower activation rate and leaves the count
and placement of existing bonds fixed.

The order setting produced 1,920 distinct aromatic scaffolds and the
closure setting produced 3,724, compared with 386 for the joint update.
They yielded 144 and 156 heteroaromatic molecules, respectively, compared
with 139 from the joint update. The carbon changes primarily improve
carbocyclic aromatic yield. Each setting fixed one invalid baseline sample
and introduced zero validity regressions on this panel.

The real-posterior mixture produced 2,463/8,192 aromatic molecules and
8,135/8,192 valid outputs at the lowest jitter. Of the 2,463 aromatic
outputs, 2,119 were in the available training cohort, leaving 344 unseen
aromatic outputs compared with 468 from the joint control. Larger blends
gave fewer exact replays but much lower validity. This route did not advance.

The generated Gaussian neighborhood study did find new structures. At radius
1.2, projecting away the aromatic margin gradient gave 2,805 aromatic
outputs, including 2,264 absent from the source panel and available training
cohort. It produced 1,646 distinct unseen aromatic scaffolds. The isotropic
arm gave 2,172 unseen aromatic outputs at the same radius. Validity was
8,038/8,192 for the tangent arm and 8,034/8,192 for the isotropic arm, so this
route did not clear the 99% screen.

## DTU job ledger

| Job | Study |
| --- | --- |
| 30634679 | Matched no-message, one-, three- and five-pass bond screens |
| 30634834 | Real posterior jitter, neighbor blends and overlap audit |
| 30634915 | Carbon whole-ring order and closure screen |
| 30634920 | Conditional Gaussian and latent score shifts |
| 30634984 | Generated Gaussian neighborhood and tangent screen |
| 30635028 | Locked 50,000-draw carbon order-only confirmation |
| 30635029 | Locked 50,000-draw carbon closure confirmation |
| 30635033 | Whole-ring screen with mixed elements and continuous common margin |
| 30635034 | Matched mixed whole-ring screen with three-pass bond features |
| 30635038 | Dense decoder distillation from the locked order-only teacher |

The prior screen was first submitted as job 30634641 on `gpua10`. It was
canceled before execution and requeued as 30634920 on `gpuv100`. The two
allocations did not overlap. The scoped release and result directory is
`/work3/s234818/mosaic/vae-aromatic-yield-20261207a`. Source overlays and
downloaded receipts are under
`C:/Users/nikol/mosaic-artifacts/vae-aromatic-yield-20261207a`.
