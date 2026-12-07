# One-pass reconstruction research · 6–7 December 2026

This study froze the portable `motifs-degree` checkpoint from update 650422.
It targets at least 95% stereo-free graph identity under one decode and
above 99% raw argmax validity on Gaussian draws. The decoder applies no
external chemical repair at evaluation. Exact graph identity ignores atom
ordering. Validity still requires a connected graph and successful sanitization.
Analyses around known input molecules use a separate denominator.

## Split and comparison

The [split builder](reconstruction_exact_cohorts.py) selects unique canonical
identities from the declared sparse-cache partition. Two earlier test panels
are excluded by cache index and canonical identity. The validation split has
1,024 molecules per size bin. A separate confirmation panel has 2,048 each at
11–20, 21–30 and 31–40 heavy atoms and 1,621 at 41–50, for 7,765 total. Training
contains 8,192 in each smaller bin and 16,384 in each larger bin. Each split
uses the source cache partition. This guarantees identity disjointness for
the new fitted branch. The separate PubChem panel checks scaffold overlap.

Validation selects candidate weights and continuous routing thresholds.
The confirmation runner records the checkpoint digest before opening the
held-out panel. Reports retain the result of every argmax, including invalid
graphs, and compare paired exact, validity, aromatic yield, and functional
groups. Gaussian generation is grouped by output size. Reconstruction is
grouped by target size. Aromatic and group counts use all attempts as their
denominator, including attempts that fail chemical checks.

## Experiments

* The [suffix continuation](reconstruction_suffix.py) trains about 275,000
  late decoder parameters. One arm uses cross-entropy and one adds margin
  supervision on the hardest edges. Both use the same size gate, batches and
  Gaussian and posterior replay. The 400-update exploratory matched comparison
  has 2,048 validation graphs. Exact counts were 1,504 frozen, 1,302 ordinary
  cross-entropy, and 1,511 with focused supervision. Around large encoded
  points valid posterior draws fell from 679 to 627 in the focused arm.
* The [slot VAE](reconstruction_slot_latent.py) learns local Gaussian codes
  for canonical atom slots. It reads a row of bonds, atom category and charge
  into each code, decodes atom and charge logits and symmetrizes bond logits.
  The composite model takes a single continuous vector and blends two sets of
  logits with a gate based on predicted occupancy. Both Gaussian and real
  latents go through the same gate and final raw argmax. The width-32 variant
  expands 256 coordinates to 1,856. The composite runs as an opt-in preset.
* The cycle gate compares each local code with the code obtained by decoding
  a relaxed graph and re-encoding it. At 6,500 updates, the largest encoded
  cycle error across 1,024 validation inputs was 0.0415. The smallest error
  across 4,096 Gaussian draws was 1.285. This supported testing a tight gate
  with threshold 0.25 and width 0.035 across all sizes. A broader gate, with
  threshold 0.45 and width 0.12, produces slightly more exact reconstructions
  at 14,000 updates and changes some Gaussian outputs. The two gates were
  evaluated on the same weights, reconstruction inputs and draws.
* An off-support residual bounds each category-logit correction by a fraction
  of half the frozen parent’s top-two margin. At zero slot routing weight it
  keeps the parent argmax and lets the local path change probabilities. This
  trades a small probability adjustment for a nonzero local gradient. Near the
  routing boundary both branches still blend, so the margin argument does not
  establish validity there. The [gradient probe](reconstruction_slot_geometry.py)
  uses a fixed random projection of the relaxed undirected bond probabilities
  and records valid hard edits under local perturbations. That is a decoder
  sensitivity evaluation, with no protein scorer.
* The compact variants use eight local coordinates per slot (656 total with
  the frozen code), or five per slot inside one shared 256-coordinate vector.
  In the shared variant the first 250 coordinates hold the local code and the
  whole vector is also the input to the frozen path. No ground-truth graph or
  atom count is supplied to the gate at inference.
* The [target-informed inversion](reconstruction_refine_known.py) measures
  how many misses can be recovered when the correct graph is known. Its
  reported rates refer to the recovery probe over multiple decoder calls.

## Reproducibility

The short A40 pilot reused the sealed source capsule for the frozen reference
and the same validated checkpoint throughout. The 3,500-update slot fit saved
weights but no optimizer state. The continuation uses those weights with a
fresh AdamW state and a declared changed RNG seed. Later saves include the
optimizer and sampling RNG. All research stayed outside Mosaic `main` and
any active production training allocation.

## Validation before confirmation

| Candidate | Exact | 41–50 exact | Gaussian valid | Aromatic | Amide |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen `motifs-degree` | 3,020/4,096 | 322/1,024 | 8,114/8,192 | 419 | 2,081 |
| Width 32, tight cycle gate, 14,000 updates | 4,011/4,096 | 964/1,024 | 8,114/8,192 | 419 | 2,081 |
| Width 32, broad cycle gate, 14,000 updates | 4,017/4,096 | 967/1,024 | 8,107/8,192 | 419 | 2,079 |

The broad gate lost seven valid draws and was below 99% on this panel. The
tight gate kept the same counts as the frozen path. This screen uses a
different Gaussian seed from the locked confirmation.

At 1,600 updates on DTU, the suffix control reconstructed 2,630/4,096
exactly and the focused arm reconstructed 2,962/4,096. The frozen parent
had 3,020/4,096. Focused supervision gained 93 and lost 151, a paired
change of −1.42 points (95% interval −2.16 to −0.67). In the 41–50 bin
the focused arm fell from 322 to 281 exact and from 593 to 472 valid.
On 2,048 posterior draws from large targets, valid outputs fell from
1,361 to 1,109. The longer fit confirms the weakness of late decoder
supervision with the original latent frozen.

## Locked reconstruction confirmation

| Target heavy atoms | Held-out graphs | Frozen exact | 1,856-coordinate model exact |
| --- | ---: | ---: | ---: |
| 11–20 | 2,048 | 1,993 (97.31%) | 2,045 (99.85%) |
| 21–30 | 2,048 | 1,906 (93.07%) | 2,046 (99.90%) |
| 31–40 | 2,048 | 1,470 (71.78%) | 2,036 (99.41%) |
| 41–50 | 1,621 | 503 (31.03%) | 1,593 (98.27%) |
| All | 7,765 | 5,872 (75.62%) | 7,720 (99.42%) |

The paired gain is 23.80 points (95% interval 22.84–24.76). There are
1,865 newly exact graphs and 17 regressions. Reconstruction validity climbs
from 6,780 to 7,737. In the 41–50 bin, valence exceptions fall from 266 to 9,
aromatic/kekulization exceptions from 238 to 8, and disconnections from 118 to
zero. Valid but different graphs fall from 496 to 11. These counts reflect
the joint intervention in the encoder, decoder path and training objective.

| Target heavy atoms | Aromatic targets | Frozen retained | Candidate retained | Reference rings | Frozen rings | Candidate rings | Amide targets | Frozen retained | Candidate retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11–20 | 1,916 | 1,900 | 1,913 | 3,318 | 3,285 | 3,309 | 1,028 | 1,026 | 1,028 |
| 21–30 | 1,972 | 1,903 | 1,970 | 4,682 | 4,486 | 4,679 | 1,268 | 1,233 | 1,267 |
| 31–40 | 1,946 | 1,707 | 1,940 | 6,186 | 5,367 | 6,165 | 1,300 | 1,138 | 1,297 |
| 41–50 | 1,501 | 939 | 1,487 | 5,219 | 3,222 | 5,159 | 1,136 | 730 | 1,125 |

The 41–50 bin also retains 158/160 urea, 40/40 cyclic urea, 237/239
sulfonamide, 441/444 ester, 918/926 ether, 121/121 nitrile, and 1,077/1,091
heteroaromatic targets. The [saved-output analysis](reconstruction_graph_analysis.py)
counts whether the intended motif remains present and counts incidental motifs
separately. Invalid reconstructions count as misses.

The selected checkpoint is `slot-32000.pt`, SHA-256
`04d7240081a09e035308a1b914a8111e46847e70510517531614e095d19fee45`.
It uses 271,689 learned slot parameters alongside the frozen checkpoint, a cycle
threshold of 0.25, width of 0.035, and off-support residual strength of 0.50.
The baseline, slot branch, and combined model were scored on each input.
For CPU use, `load_slot_reconstruction` in the runner loads the locked preset.
It exposes `encode_canonical(HardGraphBatch)` and `decode(z)`. General SMILES
inputs must go through `encode_smiles` from `latentmol.chemistry` before
forming the hard batch. In a separate CPU/GPU check, all 32 saved outputs
replayed exactly across the four size bins. The latent gradient was finite
through both paths.

## Fresh Gaussian confirmation

On 50,000 matched new draws (seed 710220136), the candidate and frozen
reference produced the same inspection record on every draw. Each had
49,584 valid outputs (99.168%). The Wilson 95% interval was 99.085–99.244%.
Each produced 2,423 molecules with aromatic rings, 2,521 aromatic rings,
and 12,663 molecules with amides. Each had 49,583 unique valid identities.
The saved results also agree for the other tested functional groups by size.
Six outputs had more than 30 heavy atoms, two of which were valid. This
Gaussian panel gives strong evidence for an overall validity rate and
limited evidence about random generation above 30 atoms.

The augmented checkpoint contains a frozen generation path and a fitted
slot path. The fitted slot branch alone produced zero valid graphs from
these standard Gaussian draws. The tight gate sends Gaussian draws to
the original graph decisions. On 128 independent Gaussian points, the
bound restored a median local-coordinate gradient of 0.00195 for the fixed
bond-probability projection, from zero with the pure tight gate. The median
global-coordinate gradient was 0.225. Local-only perturbations of up to
0.25 RMS per coordinate kept the hard graphs identical on that Gaussian
probe. The result establishes a probability gradient in the added
coordinates. Binding optimization and large valid edits require separate
evaluation.

In a 64-draw CPU roundtrip, all 64 generated identities were retained after
encoding and decoding with the new model. The same 64 identities yielded
18 exact reconstructions through the frozen encoder and degree decoder.
The original random code and the new posterior mean were separated by a
median of about 1.2 RMS per coordinate in each part of the latent. The
same graph can therefore have useful codes in two distant regions of
the experimental latent space.

Every held-out reconstruction kept the requested occupied atom count. The
45 misses consist of 28 failed chemical or connectivity checks, 13 valid
graphs with the same element-labelled topology and different charge or bond
labels, and four valid graphs with a different topology.

## What changed when the latent stayed at 256 coordinates

At 18,000 updates with the same fit/validation distributions, the width-eight
model scored 3,760/4,096 (91.80%) and the absolute-index width-five model
scored 3,039/4,096 (74.19%). Reindexing each bond row by the destination’s
offset from the source raised the latter to 3,982/4,096 (97.22%). The
41–50 bin rose from 441/1,024 to 953/1,024. The absolute fit ran on an A40
and the relative fit used a V100. The transform permutes every column in
the row and has an exact inverse in the original graph vocabulary.

A 32-graph CPU smoke test reproduced all saved outputs from the relative
model, including 31 exact reconstructions. The old encoder's cached-vectors
path reproduced only 17 of the frozen decoder's 32 saved outputs when
those vectors were interpreted by the compact research decoder. The two
encoders produce distinct 256-coordinate representations. Consumers need
the checkpoint and its own encoder when initializing from a known molecule.

On 512 training graphs per size bin, 72.4–73.9% of edges connect consecutive
canonical slots. For the 41–50 bin, directed bond-destination entropy was
5.55 bits as an absolute index, and the relative offset entropy was 2.90 bits.
These marginal statistics support the interpretation that relative coordinates
make the common local cases easier to represent with five coordinates per atom.

At 36,000 updates with all 49,152 fit graphs, the relative model reached
4,045/4,096 (98.75%) on validation and 992/1,024 (96.88%) for 41–50 atoms.
It retained 8,114/8,192 raw valid Gaussian draws and the parent’s aromatic
and amide counts on the validation panel. Selection of the 36,000-update
checkpoint used these validation metrics before the held-out comparison.

| Target heavy atoms | Held-out graphs | Frozen exact | 256-coordinate exact | 1,856-coordinate exact |
| --- | ---: | ---: | ---: | ---: |
| 11–20 | 2,048 | 1,993 | 2,045 | 2,045 |
| 21–30 | 2,048 | 1,906 | 2,039 | 2,046 |
| 31–40 | 2,048 | 1,470 | 2,009 | 2,036 |
| 41–50 | 1,621 | 503 | 1,564 | 1,593 |
| All | 7,765 | 5,872 (75.62%) | 7,657 (98.61%) | 7,720 (99.42%) |

The compact model gained 1,811 and lost 26 exact identities versus the
parent. Its paired gain was 22.99 points (95% interval 22.03–23.94). It
gained 43 and lost 106 versus the wider model, a paired change of −0.81
points (95% interval −1.12 to −0.50). In the 41–50 bin it kept 1,464/1,501
aromatic targets and 1,107/1,136 amide targets. The corresponding wide
counts are 1,487 and 1,125. The compact model’s larger-graph losses are
primarily chemical failures, including 32 valence exceptions and 10
kekulization exceptions in the 41–50 bin. The 11 valid reconstructions with
wrong identities in that bin match the wider model’s count.

A directional bond audit used 512 validation graphs per large size bin.
Within the 41–50 bin the raw endpoint predictions disagreed on 25,026
of 491,830 occupied pairs for the compact model and 7,307 for the wide
model. Symmetrization still gave only 17 and 14 incorrect bond labels,
respectively, in the chosen canonical slots. Endpoint disagreement was
present at 14 of the compact model’s 17 remaining errors and at seven
of its nine extra edges. Many thousands of disagreements resolved to
the correct category, so broad agreement alone would be a poor selector
for additional training supervision.

The compact checkpoint is `slot-relative-36000.pt`, SHA-256
`4bf39d6231109380f59abe0640a9bcd9251194183b3eebff2475cf8a34e28bbd`.
Use the relative checkpoint with `shared_latent=True`, cycle threshold 0.17,
cycle width 0.02 and residual strength 0.50. CPU inference reproduced all
32 selected A10 holdout outputs across the four size bins.

On the locked 50,000-draw panel, the compact model produced 49,584 valid
graphs (99.168%). Every recorded outcome matched its frozen A10 reference.
Each produced 2,424 aromatic molecules and 12,663 amide molecules, with
six outputs above 30 heavy atoms. The wide A40 panel recorded 2,423 aromatic
molecules. The matched reference within each environment is the comparator
for preservation.

On a second 50,000-draw panel (seed 26123279), the compact model and its
parent each produced 49,590 valid graphs, 2,537 aromatic molecules and
12,542 amide molecules. All 50,000 inspection records matched again.
Across the two seeds, compact-model validity was 99,174/100,000 (99.174%),
with a Wilson 95% interval of 99.116–99.228%. Eleven decoded graphs had
more than 30 atoms across the two Gaussian panels.

For deployment experiments, load `load_slot_reconstruction` with the
stored checkpoint and route values, encode known inputs using the model’s
own `encode_canonical`, and pass the continuous output of
`decode(z).probabilities()` to a scorer adapter. In the compact model,
codec compatibility still depends on the checkpoint identity. A test of
32 molecules and five shuffled inputs each produced 160 identical
canonical atom, charge and bond tensor triples.

On a 16-start path probe, each random molecule was recovered exactly at the
re-encoded endpoint in both models. Only five compact and 12 wide straight
paths stayed valid at all seven measured points. None kept the same graph
at every point. Holding the wide model’s original global coordinates fixed
while moving its local coordinates kept 14 paths valid at all measured
points and four at the same identity throughout. This probes how the two
regions connect for downstream optimization. It uses no binding scorer.

DTU inversion further showed that the original 256-coordinate decoder can
represent many targets its encoder misses. Using the true target and up to
128 numerical updates reached 367/384 exact graphs from 284/384 initially.
The 41–50 bin improved from 37/96 to 84/96. These numbers measure
target-informed recoverability only. They are separate from one-pass results.

## Independent PubChem scaffold panel

The appended PubChem test partition provided 1,024 molecules at 11–20
atoms, 1,024 at 21–30, and 908 at 31–40 after identity and scaffold
exclusion. The panel covers 2,916 distinct Murcko scaffolds that were absent
from this study’s training and validation samples. The appended split had
no eligible 41–50 molecules for this panel. The separate 7,765-graph
holdout covers that size range.

The wide checkpoint reconstructed 2,949/2,956 (99.76%) exactly versus
2,621/2,956 (88.67%) for the frozen reference. The paired gain was 11.10
points (95% interval 9.94–12.25), with 333 gains and five regressions.
Valid outputs increased from 2,798 to 2,950 and aromatic outputs from
2,619 to 2,759. In the 31–40 bin the gain was from 725 to 906 exact of 908.

The compact model reconstructed 2,937/2,956 (99.36%) exactly. In the 31–40
bin it reached 897/908. Its paired gain over the frozen reference was 10.69
points (95% interval 9.54–11.84), with 326 gains and ten regressions. It
produced 2,941 valid, 2,750 aromatic, and 1,448 amide outputs on this panel.

## Single decoder with a fitted prior

The [affine prior probe](reconstruction_slot_prior.py) used the relative
width-five decoder without the frozen path. Among 512 draws per arm,
standard normal, fitted diagonal Gaussian, and fitted full-covariance
Gaussian each yielded zero valid graphs. The full-covariance Gaussians
fitted separately in each size bin recovered the declared size range on
all draws and still yielded zero valid graphs. Sampling around actual
encoded points at one posterior standard deviation yielded 496/512 valid
graphs and 491 exact anchor copies. Two standard deviations yielded
162/512 valid and 135 exact anchor copies.

The [nonlinear prior](reconstruction_slot_flow.py) fits a small invertible
flow on 16,384 encoded graphs. The held-out code roundtrip had maximum
absolute numerical error of 0.000014. The frozen slot decoder produced
5/4,096 valid graphs when driven by the flow, versus zero directly from
the Gaussian. None of the five valid outputs had an aromatic ring or amide.
Fitted prior samples spanned all four size bins, with valence and
kekulization accounting for most failures. Held-out likelihood peaked early
while training likelihood continued improving. These results identify a
remaining generation problem even when the local graph representation has
high reconstruction and the learned prior captures output size.

A follow-up used all 49,152 fit graphs, a shorter training schedule and
checkpoint selection by held-out density loss. The reported held-out
loss fell to −0.540 per coordinate, compared with −0.238 at the final
checkpoint of the smaller fit, with the same omitted normalizing constant.
The larger fit produced 0/4,096 valid graphs from fresh draws. Better
density loss was insufficient for raw graph validity in this comparison.

## Run index

| Resource | Purpose | Result files |
| --- | --- | --- |
| DTU 30621964 | Fresh identity-disjoint fit, validation and test cohorts | `cohorts/*.json` |
| DTU 30621957 | Frozen target-informed recovery audit | `inversion/refined.json` |
| DTU 30622046 | Longer two-arm suffix comparison | `suffix/` |
| DTU 30622232 | Independent shorter slot training with larger fit panel | `slot/` |
| DTU 30622449 | Relative rows, width five, 256-coordinate code | `slot-relative/` |
| DTU 30622479 → 30622762 | Relative rows, larger fit panel and 36,000 total updates | `slot-relative-continued/` |
| DTU 30622602 → 30622764 | Dependent compact confirmation using validation-only selection | `slot-relative-locked/` |
| DTU 30622461 | Original scaffold build, failed because the appended PubChem test has no eligible 41–50 examples | `scaffold-build.30622461.err` |
| DTU 30622462 | Canceled dependent of the failed builder | Scheduler record |
| DTU 30622485 | PubChem scaffold cohort, explicitly 11–40 heavy atoms | `scaffold-cohorts-v2/test.json` |
| DTU 30622486 → 30622763 | Independent fixed width-32 checkpoint scaffold test | `slot-scaffold/` |
| DTU 30622760 | Invertible learned prior for an independently decoded slot graph | `slot-flow/` |
| DTU 30622811 | Larger learned prior fit with validation checkpoint selection | `slot-flow-large/` |
| DTU 30622938 | Compact checkpoint on the separate PubChem scaffold panel | `slot-relative-scaffold/` |
| DTU 30622949 | Compact checkpoint on a second new Gaussian seed | `slot-relative-replicate/` |
| Runpod `ibbqpeg86kujpm` | A40 fit, ablations and locked 50,000-draw confirmation | Local archives below |

The DTU files are under `/work3/s234818/mosaic/vae-exact-session-20261206a`.
The three pending V100 allocations were canceled and then submitted once
to the A10 queue, where the compact fit started. Local assets are under
`C:/Users/nikol/mosaic-artifacts/vae-exact-session-20261206a`.
The `interim-runpod.tgz` SHA-256 is
`628ba9c3b7103db800bbd16848f047da6b213e3e169ab35d0f68fabb53911b3a`.
The `completed-runpod.tgz` SHA-256 is
`72e9afe1f5c68b1272c7db459fcb906fe410967239302cd76a80d93fe85c6fce`.
The DTU `suffix-relative-dtu.tgz` SHA-256 is
`eb8c36e6cf326a9d1151eab26895556952d105c53373bb65acb9294418912b1c`.
The local DTU archives `slot-dtu-independent.tgz`, `slot-flow-dtu.tgz` and
`slot-flow-large-dtu.tgz` contain the supporting validation and prior runs.
The `slot-compact-confirm-dtu.tgz` SHA-256 is
`9aa644f7dcc27a490bb513f3cf99bf2dedd68efcd1b0a3ce07c0754779aea31c`.
The `slot-scaffold-wide-dtu.tgz` SHA-256 is
`f5d42bda7cdd4138b5905ab98b9443209a3891e3893437acbafa5fd7a9fc0261`.
The final `slot-compact-replicate-dtu.tgz` SHA-256 is
`54e3cc1ec82d0bf7c84eb7cab7f5c900e48911e220c8ee6321a53aa10ecd996d`.
`checkpoint-index.json` indexes the two opt-in checkpoint variants and
their confirmed results. All current research allocations have completed.
The A40 started at 22:31:08 UTC and its deletion was confirmed at 23:11:47
UTC on 6 December. The live rate was US$0.59/hour. Runpod’s final posted
itemized charge was US$0.31153 including ephemeral disk. The local
checkout passed 47 selected CPU regression tests. There are separate CPU
parity checks for 32 observations per locked checkpoint.
