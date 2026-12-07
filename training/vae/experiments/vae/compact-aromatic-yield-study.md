# Raising aromatic yield in the compact VAE

The 7 December 2026 study started from the 256-dimensional compact VAE and the
joint aromatic and amide setting from the [previous pilot](compact-aromatic-pilot.md).
The target is at least 20% valid raw argmax molecules with an aromatic ring.
The evaluation also tracks raw validity, paired exact reconstruction, other
motifs, ring and scaffold diversity, and replay of available training rows.
All experiments use opt-in readouts or sampling maps on the research branch.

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
   The student uses only differentiable bond states during inference.
8. **Soften the competition between ring proposals.** Give proposals
   normalized weights, and allow a positive bond margin only if one
   whole ring controls more than half of the total weight. This avoids
   a hard winning-proposal index in the readout while preventing several
   conflicting perimeters from crossing their thresholds together.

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
using the existing continuous routing weight. Atom and charge logits come
from the frozen decoder.

The [structured readout](compact_aromatic_structured.py) constructs a
bounded shortlist of chordless five- or six-membered perimeters from the
frozen parent graph's intermediate labels. Training verifies hypothetical
whole-ring targets with RDKit. At inference a learned score and shared
margin produce the final logits. The first argmax goes directly to evaluation,
including invalid outcomes. The shortlist and its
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
Novelty uses membership in the available training cohort and saved bank
where applicable.

## Initial results

The offline [opportunity audit](compact_aromatic_audit.py) used 8,192
saved joint outputs from a different panel. It found 457 aromatic outputs,
93 invalid outputs, 3,151 additional graphs with a valid order-only
proposal and 4,286 more with only a closure proposal. The audit is an
estimate of reachable chemistry under this teacher's edits.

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

The regularized conditional Gaussian kept 8,125/8,192 outputs valid and raised
aromatic yield to 579/8,192. The largest mean shift raised aromatic yield to
1,381/8,192 but only 8,020 outputs were valid. Neither the linear nor nonlinear
score shift exceeded that aromatic yield. The continuous sampling transforms
alone did not approach the depth of improvement seen in the whole-ring arms.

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
| 30635116 | Locked 50,000-draw mixed-element order confirmation |
| 30635142 | Soft competition against the same locked mixed-element scorer |
| 30635171 | Conservative mixed-element confirmation on a new Gaussian seed |

The prior screen was first submitted as job 30634641 on `gpua10`. It was
canceled before execution and requeued as 30634920 on `gpuv100`. The two
allocations did not overlap. The scoped release and result directory is
`/work3/s234818/mosaic/vae-aromatic-yield-20261207a`. Source overlays and
downloaded receipts are under
`C:/Users/nikol/mosaic-artifacts/vae-aromatic-yield-20261207a`.

## Locked carbon confirmations

The order-only setting was locked from the screen and replayed from its
SHA-256-pinned weights on a new set of 50,000 Gaussian draws. It changed
the number of aromatic molecules from 2,908 to 13,503, a paired gain of
21.19 percentage points with a 95% interval of 20.83–21.55. It produced
13,933 aromatic rings and 10,697 distinct aromatic scaffolds, compared
with 3,040 rings and 2,197 scaffolds for the joint update. All 13,503
aromatic outputs had distinct molecular identities, and none appeared in the
available training cohort. Heteroaromatic
molecules moved from 793 to 827. Amides moved from 12,924 to 12,920,
ureas from 1,883 to 1,882, and esters from 1,249 to 1,247.

Raw validity was 49,570/50,000 or 99.140%, with a 95% Wilson interval
of 99.055–99.217%. The update fixed two invalid joint outputs and
introduced zero validity regressions. All 7,657 exact matches on 7,765
held-out molecules were preserved. Exact reconstruction remained 98.61%.

The archive `carbon-order-confirmation.tgz` was verified with SHA-256
`029af21c58c78ff78782ed9d4338b0836a5f5f745e088f874e432c359d8822f6`.

The carbon closure setting reached 26,294/50,000 aromatic molecules,
or 52.59%, on the same confirmation draws. It produced 27,270 aromatic
rings and 21,350 distinct aromatic scaffolds, and retained 12,898
amide-containing molecules. There were 989 heteroaromatic molecules.
Its raw validity matched the order arm at 49,570/50,000. It preserved
the same 7,657 exact reconstructions, fixed the same two invalid joint
outputs, and introduced zero new invalid outputs. All 26,294 aromatic
outputs were distinct and absent from the available training cohort.
The paired aromatic gain was 46.77 percentage
points with a 95% interval of 46.33–47.21.
Of the 23,386 paired aromatic gains, 11,864 kept the same bond count,
11,520 added one closure bond, and two gained aromaticity when the
original joint output was invalid. Atom counts were unchanged.

The archive `carbon-closure-confirmation.tgz` was verified with SHA-256
`dab5a8b7c331f793e3b1931c6660a987879af9167b569cda5be23314ac7e4d85`.

## Mixed-element screening

The continuous common-margin mixed-element scorer selected the order-only
0.35 setting. It increased aromatic molecules from 468 to 3,222 and
heteroaromatic molecules from 139 to 765, with 8,114/8,192 raw valid
outputs. It preserved 2,024/2,048 exact reconstructions. The matched
0.22 setting produced 2,240 aromatic molecules, of which 379 contained
a heteroaromatic ring, and 8,119/8,192 valid outputs. The strongest setting
that permits closure generated 4,280 aromatics but missed 99% validity.
The order-only 0.35 setting advanced to the new 50,000-draw panel.

Adding the trained three-pass head as a source of context changed 251
molecular identities at that setting. It yielded 3,214 aromatic molecules,
77 gains and 85 losses compared with the scorer without the extra context.
The paired difference was −0.098 percentage points with a 95% interval
of −0.402 to 0.207. It fixed one and introduced one validity error.
Extra messaging did not improve the order-only setting. The highest
closure setting had slightly more aromatic outputs with the additional
features but continued to miss the validity gate.

## Mixed-element confirmation

The 0.35 setting produced 19,397/50,000 aromatic molecules (38.79%),
20,128 aromatic rings, and 15,502 distinct aromatic scaffolds on the
same draws as the carbon confirmations. It gave 4,747 heteroaromatic
molecules, compared with 793 for the joint update. Amides moved from
12,924 to 12,905. Exact reconstruction remained 7,657/7,765.

Validity was 49,527/50,000 (99.054%), with a 95% Wilson interval of
98.965–99.135%. It fixed two invalid joint outputs and introduced
43 validity regressions. The carbon results provide stronger evidence
for validity above 99% at the tested thresholds. The more conservative
mixed setting was locked for a different confirmation seed to measure
how much of the heteroaromatic gain survives.

The archive `mixed-order-confirmation.tgz` was verified with SHA-256
`714174dd0bcecd5320510a376c424a438c459db6925b82600fad92dfd9e52b8e`.

The conservative 0.22 setting produced 13,722 aromatic molecules
(27.44%) with a different set of 50,000 Gaussian draws. The joint
control yielded 2,976 (5.95%) on that panel. The setting increased
heteroaromatic molecules from 819 to 2,413 and distinct aromatic
scaffolds from 2,232 to 10,788. Amides moved from 12,722 to 12,713.
Exact reconstruction remained 7,657/7,765.

Raw validity was 99.088%, with a 95% Wilson interval of
99.001–99.168%. The paired change was −0.01 percentage points
with six fixes and eleven regressions. This setting offers a stronger
heteroaromatic gain than either carbon-only setting while preserving
connectivity. The lower confidence bound is only marginally above 99%.

The archive `conservative-mixed-confirmation.tgz` was verified with SHA-256
`263895be943fcb38e24e033bb16b562998418dd5ce2787b3085f4bcaaf94faf5`.

## Dense distillation

The training bank retained 2,686 verified teacher targets and 9,480 valid
unchanged controls. Among 8,192 new draws, the highest-yield student
was the five-pass head with margin synchronization. It gave 1,939
aromatic outputs (23.67%) and 7,649 raw valid outputs (93.37%). The
three-pass synchronized head at full strength produced 1,932 aromatic
and 7,541 valid outputs. Reducing the strength improved validity, but
still left it below 99%. All arms preserved exact reconstruction on
the validation panel. No dense student advanced to confirmation.

The whole-ring method ties the competing bond margins to one decision
at inference. Teaching a dense student to align margins during training
does not create that same coupling at inference. The current two
comparisons show that added message depth alone provides no reliable
substitute for joint ring decisions.

The archive `teacher-distill-pilot.tgz` was verified with SHA-256
`f600ebfa1a740db5009bec19c83356858cc234391dac6163a510ad0c7cc66602`.

## Gradient verification

The local check loaded the locked mixed-element scorer and differentiated the
aromatic logits of an active proposal through the compact decoder. The
gradient was finite and nonzero. Its norm was 5.58, compared with a directional
finite difference of 5.80 at a perturbation of 0.001. This checks the
differentiable path within the current proposal region. The soft competition
pilot compares that readout with one that interpolates scores across competing
perimeters and still chooses a whole ring at argmax.
The same small local check at temperature 0.02 produced a gradient norm of
5.58 and a directional finite difference of 5.80. Both checks modified 12
undirected aromatic logits across the six tested draws.

On the 8,192-draw competition screen, temperatures 0.004 and 0.02
reproduced the hard scorer's totals of 3,222 aromatic and 8,114 valid
outputs. Temperature 0.08 produced 3,221 aromatic and 8,114 valid
outputs and kept every exact validation match. It entered confirmation
as the warmest tested setting that passed the screen.

On the fresh 50,000-draw panel, soft competition at that temperature
produced 19,395 aromatic molecules, compared with 19,397 for hard
selection. Both produced 4,747 heteroaromatic molecules, 49,527 valid
outputs and the same 7,657 exact reconstructions. The per-input
validity decisions were identical. The soft readout lost two
aromatic outputs, a paired change of −0.004 percentage points with
a 95% interval of −0.010 to 0.002. The shared validity interval was
98.965–99.135%. The replacement removes the hard winner in candidate
ranking. Candidate enumeration still uses the frozen graph's
intermediate bond labels.

The archive `soft-ring-confirmation.tgz` was verified with SHA-256
`e59d57fbe823e2952e3b33ab8ade5310f24666114d42996ca9f32ceb7a3b6c4d`.

## Reproduce the locked experiments

The Work3 launch script adds the sealed training and experiment packages to
`PYTHONPATH`, checks each source digest, and uses the existing Mosaic training
environment. Keep the release version alongside the checkpoint and selection
receipt. The two carbon confirmations used `structured-v1`. The mixed-element
screens and confirmation used `structured-v2`.

From the Work3 study directory, the original carbon order confirmation uses
the following command inside a single-GPU allocation. Pass a new output
directory for another run because the evaluator retains the original results.

```bash
bash launch.sh structured-v1 compact_aromatic_structured \
  --output /work3/s234818/mosaic/vae-aromatic-yield-20261207a/new-order-replay \
  --chemistry carbon --limit 3 \
  --use-selection /work3/s234818/mosaic/vae-aromatic-yield-20261207a/structured-carbon/order-confirm-selection.json \
  --confirm 50000 --batch 40
```

The initial source and tests are on branch `codex/vae-aromatic-yield`. The
regression suite passed 24 cases covering frozen reconstruction, legacy
message heads, deeper recurrence, verified training targets, Gaussian
transforms and the shared aromatic margin. The local numerical work included
the frozen checkpoint preflight and the saved-draw opportunity audit.
The larger panels ran on DTU GPUs. No RunPod resources were used.
