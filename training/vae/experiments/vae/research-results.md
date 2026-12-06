# A single molecular decoder above 99% raw validity

**Research session of 6 December 2026 · Update 650422 · Mosaic VAE branch**

Use `--head motifs` with a standard Gaussian for the best tested balance
of chemical validity, motif yield and reconstruction. Use
`--head competition` for highest standard-prior validity and lower cost.
See the [final matched panel](#frozen-follow-up-on-fresh-draws) and
[size breakdown](#reconstruction-by-true-size). These are opt-in.

Both primary candidates passed on fresh Gaussian inputs. The extra
layers change continuous bond logits inside the decoder. They never run a
repair algorithm, checker, ensemble, retry or selector at inference.

Start with the [group guide](group-setup.md) and
[methods and loading examples](research-methods.md). The [job registry](research-results.json)
records commands, seeds, counts, source hashes and hashes of saved output files.
The [initial literature and design notes](validity-research-notes.md) describe
hypotheses formed before these results.

## Two candidates locked before confirmation

Each row uses the same 50,000 Gaussian vectors in 256 dimensions and the same
50,000 PubChem test molecules. The reconstruction input is the posterior mean.
Equality is canonical graph identity via stereo-free SMILES. This ignores slot
permutations and does not evaluate stereochemistry. Aromatic and amide columns
count valid molecules containing the motif divided by **all prior attempts**.
The reference is the trained graph head applied once. The underlying VAE and
encoder stay fixed in every arm.

| Single decoder | Valid / 50k | Valid % | Aromatic % | Amide % | Exact reconstruction % |
|---|---:|---:|---:|---:|---:|
| Graph only | 48,813 | 97.626 | 2.088 | 8.768 | 94.092 |
| Bridge + five gated passes | 49,592 | 99.184 | 2.614 | 8.982 | 94.124 |
| Three competing passes | 49,698 | 99.396 | 2.424 | 8.974 | 94.444 |

All 49,698 competing outputs counted as valid reparse and are distinct.
There are 49,051 distinct nonempty scaffolds. The two runs agree exactly on
the control for every matched index and target. The 97.5% Wilson intervals
for the two fixed candidates are 99.089–99.269% and 99.313–99.469%.
Both lower bounds exceed 99% with a Bonferroni adjustment for two tests.
These intervals cover random draws at fixed weights.

Against graph only, competition fixed 974 failures and introduced 89.
The gain was 1.770 percentage points, with a paired 95% interval of
1.643–1.897. Of the 302 remaining failures, 150 failed aromatic
kekulization, 97 exceeded valence and 55 were disconnected. These are
first reported failures. A graph may contain additional errors.
Among the 168 net new aromatic molecules, 143 arose from formerly
invalid graphs, 59 from valid nonaromatics and 34 original aromatics
were lost. Much of the gain came from rescuing molecules.

Exact test reconstruction gained 194 matches and lost 18, a net
0.352 points [0.295, 0.409]. Both models cleared the prespecified
0.10-point reconstruction and 5% relative motif non-inferiority tolerances.
The test is the added molecule-disjoint PubChem portion. The surplus-based
split underrepresents large compounds. The 31–40 predicted-atom bin had
only 587 test graphs and 428 exact reconstructions under competition.
This does not establish generalization across all 50 slots, novel scaffolds
or chemistry outside the represented elements.

**A second training seed exposed a real limitation.** With the same repair
bank and 2,500 updates, competition passed 16,281/16,384 fresh draws
(99.37%) and gained 0.36 points in validation reconstruction. Aromatic
yield fell from 322 to 228, with 16 gains and 110 losses. The validity
effect replicated across these two fits. Motif protection did not.

## Why this worked better than simply moving or repeating layers

The earlier local study was too small to separate some reconstruction changes.
A fresh matched screen used 50,000 prior draws and 50,000 **validation**
molecules. These counts come from a different panel than confirmation.

| End of decoder | Valid prior | Exact validation |
|---|---:|---:|
| Original coordinated decoder | 47,857 | 47,128 |
| Local shared bond messages, once | 48,202 | 47,181 |
| Local shared bond messages, twice | 48,390 | 46,960 |
| Graph head once | 48,825 | 47,218 |
| Graph head twice | 49,060 | 46,944 |
| Graph head three times | 49,153 | 43,034 |

The single graph head improved exact reconstruction by 0.180 points
[0.134, 0.226]. Repeated unconditional updates damaged already correct
graphs. Doubling the residual strength left only 134/1,024 prior outputs
valid in a preliminary screen.

On a separate matched 8,192-draw screen, inserting 22,080 parameters of
local bond attention either before the two final typed blocks or after
them gave the same 8,013 valid outputs, versus 8,004 with the graph head.
A 37,445-parameter path-aware output layer yielded 8,080, with 81 fixes,
five regressions and a drop from 88 to 28 disconnections. More parameters
and access to different inputs confound the comparison against local heads.

The selected competition design allocates learned attention over **all possible
bond changes and a no-change action**. It uses soft evidence about alternate
paths and recomputes that evidence at each pass. Weights are shared.
On confirmation, one, two and three passes gave 49,449, 49,629 and
49,698 valid predictions. This supports selective coordination. It does
not isolate any one feature as the cause.

## What validity misses

A separate size audit used the first 10,000 draws and all 50,000 true
PubChem targets, weighting each exact heavy-atom count to match the readable
generated distribution. These percentages are conditional on readability and
common sizes. The selected competing arm contributed 9,925 graphs.

| Property | Competing decoder | Size-matched real targets |
|---|---:|---:|
| Aromatic ring | 2.27% | 91.56% |
| Amide | 8.84% | 47.72% |
| Cyclic urea pattern | 1.49% | 1.22% |
| Three-membered ring | 68.90% | 5.34% |
| Ring with at least nine atoms | 76.83% | 0.26% |
| Bridgehead atom | 42.16% | 2.41% |
| Mean synthetic accessibility heuristic | 5.91 | 2.76 |

Ring categories overlap. Individual small or large rings can be legitimate.
The excess at matched sizes is evidence of a distribution mismatch.
[RDKit's SA score](https://github.com/rdkit/rdkit/blob/master/Contrib/SA_Score/sascorer.py)
penalizes several of these same features, so it is correlated evidence.
No score here establishes stability, practical synthesis or binding.

## Recoverability and gradients

On 512 fresh Gaussian starts, exact recovery after re-encoding valid,
label-preserving generated molecules was 42/495 with graph only, 40/502
gated and 43/503 competing. The same competing outputs encoded with
their emitted slot order gave 41 matches, packed order 40, shuffled
order bypassing canonicalization zero. Reordering alone does not close
the gap. On 62 eligible examples, refining a latent initialized at the
canonical encoder mean for 32 steps raised exact recovery from 8 to 51
and reduced invented bonds from 115 to 8. This diagnostic used the target
graph. None of those steps entered reported raw validity or reconstruction.

On 128 matched probes of relaxed probabilities, median latent gradient norms
were 8.92, 9.26 and 8.93 for graph, gated and competing respectively.
Maxima were 41.9, 11,526 and 126.2. For a displacement of 0.01 in Euclidean
latent distance, gradients reversed direction in 0, 5 and 1 probes.
This small test supports caution with the gated model in gradient-based
search. It is neither a binding test nor a global smoothness bound.

## How much is the sampling distribution responsible?

This table uses the same frozen competing decoder. Each row is one draw
per input. Changing the latent distribution changes the question. Only the
unshifted, unit-scale rows measure standard Gaussian validity.

| Distribution | Attempts | Valid | Valid aromatic | Valid amide | Distinct nonempty scaffolds |
|---|---:|---:|---:|---:|---:|
| Standard, first translation panel | 8,192 | 8,143 | 215 | 734 | 8,082 |
| Learned translation, scale 0.8 | 8,192 | 7,943 | 2,716 | 3,381 | 7,741 |
| Stronger penalties, scale 0.8, new panel | 8,192 | 8,060 | 2,380 | 2,754 | 7,893 |

The translation method learns 256 numbers from separate training draws
scored for readability, motif presence, size and excess rings. It applies
the same affine map to every evaluation input. At scale 0.45 the first
translation gave 838 aromatic molecules among 842 valid draws out of 1,024,
but only 516 distinct molecules. A concentrated sampler can give a
misleadingly good motif yield. On a separate 512-draw panel the first
translation at scale 0.8 improved exact re-encoding from 50/505 eligible
to 129/436, with more failures of the strict, label-preserving input checks.

Fitting a second competing layer on the shifted region **did not rescue it**.
At scale 0.72, three specialist passes lowered validity from 7,823 to
7,697 and aromatic yield from 4,455 to 3,620 of 8,192. The teacher
verified 1,593 of 1,620 training failures. Coverage alone did not translate
into reliable motif-preserving predictions.

### Catalogue overlap and nearby known molecules

An exact stereo-free canonical SMILES comparison scanned every verified
shard of the 81,549,264-row parent catalogue with matching RDKit versions.
Only three of 49,698 valid competing outputs matched. Of the remaining
49,695, just 4,154 had neither of the two frequently overproduced ring
sizes. Only 315 also contained an aromatic ring. This is absence from a
specific source, with no guarantee of novelty or practical utility.

A separate 4,096-example study used real 18–27-atom **training** anchors.
Decoding the encoder mean reproduced 3,942 anchors. Interpolating with
noise at coefficient 0.5 yielded 3,394 valid outputs, 3,022 absent from
the catalogue and 957 absent plus aromatic without either ring-size flag.
The standard Gaussian yielded 4,065 valid and just 31 meeting those
three criteria. At coefficient 0.25, 3,645 outputs copied the anchor.
This is useful evidence for a distribution mismatch and a copying trade-off.
It is not evidence that conditioning on an anchor solves unconditional generation.

## Direct motif and topology layers

At unit scale and zero translation, the competing head already exceeds
99% native validity. We next trained two selective preferences using
new training draws and preserved real reconstructions. All choose among
the same bond categories. The chemistry teachers run only during fitting.

* Loop attention shares atom evidence across bonds using a continuous
  covariance over edge flows. The isolated-ring teacher could provide
  a verified aromatic target for 860/16,384 prior examples. At offset 4
  this layer increased aromatic yield from 197 to 396 of 8,192 evaluation
  draws, with four fewer valid outputs and two fewer exact validation
  reconstructions. At offset 0 it produced 785 aromatics but cost 109
  valid outputs and 55 exact matches.
* Local order attention learned from 3,117 verified amide opportunities
  per 16,384 training draws. At offset 4 it lifted valid amide yield
  from 737 to 2,180 of 8,192 with eight fewer valid outputs and identical
  reconstruction outcomes. We used 4.4 in the combined model for caution.
* A separate training-only teacher proposed one verified single-bond
  removal where it would reduce excess three-membered or large rings.
  The unrestricted head produced 277 disconnections after one pass,
  compared with five before the pass. Its softmax allocated enough
  mass to move multiple winners. We reused the same weights with an
  alternate-path factor and a bound on the total change of winners.
  This changed the forward layer and needed no new training.
* A fourth residual learned same-identity aromatic label normalizations
  alongside verified repairs. On 4,096 draws it reduced native validity
  from 4,059 to 4,048 after three passes and unchanged-label valid count
  from 4,012 to 4,007. We left it out.

The matched development screen tested motif layers before and after
selective layers. Early preferences at offsets 4 and 4.4 followed
by one additional competition pass and two selective passes produced
2,034/2,048 valid, 93 aromatic and 494 amide outputs, against
2,035, 47 and 171 in the competing control. Exact validation counts
were 1,950 versus 1,945. Late preferences gave more aromatics but
more failures. Late and early offsets differed, so a comparison of
these settings alone does not isolate placement.

The encoder has 2,565,466 parameters and the base decoder 3,069,268.
Graph alone adds 33,705, the gated schedule adds 45,533 in total,
competition adds 71,150, and the motif schedule adds 133,877
(4.36% of the original decoder). Extra passes reuse the same weights.
These are optional heads. The original production weights and defaults
are unchanged.

In the 4,096-draw topology experiment, selective attention retained five
reported disconnections through all three passes. For the same learned
scorer, unrestricted updates had 5, 277, 721 and 1,175 first-reported
disconnections over zero to three passes. A [direct graph-cut audit](research_cuts.py)
ignored sanitization and examined the 4,091 initially connected graphs.
One unrestricted pass cut multiple bonds in 945. It disconnected 273,
including 151 that lost an original bridge and 122 where only the joint
set of cuts severed connectivity. One selective pass removed 3,218 bonds
with zero multiple cuts and zero new disconnections. This supports both
parts of the architecture change. Graph connectivity and the checker's
first reported failure are distinct counts.

On the same draws after three selective passes, large-ring graphs fell
from 3,045 to 1,190 and triangles from 2,785 to 891. Applying both motif
preferences *then* a competing update raised valid aromatic count from 88
to 478 but left 4,026 valid (98.29%). Placement matters for chemistry
and for how much topology is reintroduced by later passes.

### A stricter definition of raw labels

The reported native check accepts a connected, sanitized nonradical graph.
There are no retries or explicit edits at inference. RDKit sanitization
can nevertheless normalize categorical bond labels, for example by
aromatizing an alternating ring. A molecule is counted as strictly
unchanged only if every surviving predicted bond category and formal
charge matches the sanitized value in native slot order. This measure
penalizes equivalent representations as well as genuine inconsistencies.
It also differs from being losslessly canonicalizable as an encoder input.

### Sampling with a stronger validity penalty

A later translation was trained from the first two centers using only
generated training draws, with an invalid cost of 62, a repeated-scaffold
cost of 2 and a Euclidean norm limit of 10. The distribution at inference
is one Gaussian with a fixed mean. The translation changes typical inputs
to the frozen decoder, so it is not part of the standard-prior claim.
On a new, paired 8,192-draw development panel, we observed the following.

| Sampling law with competition | Valid | Aromatic | Amide | Distinct valid molecules |
|---|---:|---:|---:|---:|
| Standard Gaussian | 8,139 | 218 | 736 | 8,139 |
| Translated, scale 0.83 | 8,122 | 1,350 | 2,197 | 8,117 |
| Translated, scale 0.93 | 8,151 | 690 | 1,520 | 8,151 |

At scale 0.93 the validity estimate was 99.50% [99.32%, 99.63%].
At scale 0.83 it was 99.15% [98.92%, 99.32%]. These are screening
estimates. On a separate 512-draw panel at scale 0.93 just 59 of the
477 strictly encodable generated graphs reconstructed exactly, compared
with 57 of 505 for the standard prior. Translation alone does not resolve
the encoder issue. The supplied optional center is the final 256-value
vector. Do not shift real posterior means.

## Frozen follow-up on fresh draws

We locked the motif schedule before receiving the new panel. The
[follow-up validation](research_decision.py) checks model, dataset,
source archive, argument flags and the membership of the saved test
sets. The upper software boundary is the decoder's continuous logit
tensor. Only the evaluator hardens labels and invokes RDKit.

The following four arms saw the same **50,000** new Gaussian inputs.
All percentage denominators are attempted draws.

| Decoder | Native valid | Unchanged labels and valid | Valid aromatic | Valid amide |
|---|---:|---:|---:|---:|
| Unmodified coordinated VAE | 95.600% | 93.934% | 1.810% | 8.466% |
| Graph only | 97.624% | 96.126% | 2.068% | 8.844% |
| Competing bonds | 99.390% | 98.508% | 2.366% | 9.066% |
| Motif and selective topology | **99.200%** | **98.050%** | **4.856%** | **25.344%** |

The motif arm's native validity was 49,600/50,000, with a Wilson 95%
interval of 99.118–99.274%. Its 98.75% interval is 99.094–99.294%,
allowing for four locked comparisons. It fixed 2,018 original failures
and introduced 218. Relative to competition alone, it fixed 133 and
broke 228, a loss of 0.190 percentage points [−0.264, −0.116].
The gain in aromatic yield was 2.490 points [2.347, 2.633] and in
amide yield 16.278 points [15.952, 16.604]. This is a measurable
trade-off. The 400 remaining first reported failures were 207
kekulization, 147 valence and 46 disconnection failures.

All 49,600 valid outputs were readable and distinct. Sanitization
changed at least one bond label in 575. Even counting only graphs with
no label changes, the motif arm increased aromatic molecules from
895 to 2,020 and amides from 4,418 to 12,469 versus competition.
The stricter unchanged-label goal remains unmet. Distinct nonempty
scaffolds fell from 49,008 to 38,370 and acyclic molecules rose from
69 to 1,941. Reducing excessive ring formation changes scaffold diversity.

Three-membered rings occurred in 15,593 valid outputs versus 33,879
under competition. Rings of at least nine atoms occurred in 19,192
versus 37,602. These still greatly exceed size-matched real frequencies.

### Distinct molecules, ring burden and composition

Exact matching to the 81.55M catalogue found 19 known molecules
among the 49,600 valid motif-model draws. All 50,000 real positive
controls were found. Relative to competing bonds, the number of distinct
readable molecules absent from the catalogue **and** without either ring-size
flag increased from 4,169 to 20,858 of 50,000. Adding the requirement
of an aromatic ring gave 330 versus 1,820, about 5.5 times as many.
This criterion is a comparative diagnostic. It can exclude legitimate
structures and include undesirable ones.

On size-matched first-10k subsets, motif layers changed the mean
SA heuristic from 5.91 to 5.04 versus 2.76 for real molecules.
They reduced bridgehead prevalence from 41.9% to 25.1%, still
above the 2.4% in real inputs. Sulfur prevalence was unchanged at
about 25%. The learned translation can have a larger effect on
composition. With competition at scale 0.93, 44.5% of matched
molecules contained sulfur and 7.7% had a cyclic urea pattern.
Do not enable the translation as a universal default.

### Broader reconstruction

The older test population gives a much more demanding test than
the added PubChem holdout. All four schedules used the same 20,000
source-test rows. These rows are a separate evaluation distribution
and may have appeared in historical studies.

| Decoder | Native valid | Exact matches | Exact % |
|---|---:|---:|---:|
| Original | 15,921 | 15,175 | 75.875 |
| Graph only | 16,194 | 15,416 | 77.080 |
| Competing | 16,835 | 15,660 | 78.300 |
| Motifs and selective topology | 16,965 | 15,817 | 79.085 |

Versus competition this is 209 gains and 52 losses in exact
reconstruction, +0.785 points [0.627, 0.943]. It still leaves
more than one in five older test molecules unmatched.

### Reconstruction by true size

We checked the actual test indices and manifest identities. The two
PubChem panels are disjoint and together cover **100,000 distinct
molecules**. Competition and graph alone were evaluated on both.
The final motif decoder was tested on the second 50,000.

| Decoder | Valid of 50k reconstructions | Exact matches | Exact % |
|---|---:|---:|---:|
| Original | 48,066 | 46,958 | 93.916 |
| Graph only | 48,192 | 47,072 | 94.144 |
| Competing | 48,717 | 47,261 | 94.522 |
| Motif and selective topology | **48,809** | **47,344** | **94.688** |

The motif arm gained 549 and lost 163 matches versus the original,
+0.772 points [0.668, 0.876]. Versus competition the gain was 83
matches, +0.166 points [0.090, 0.242]. The prespecified non-inferiority
check passed. Across the two PubChem panels competition reconstructed
94,483/100,000 exactly and the graph-only arm 94,118/100,000.

[The size audit](research_sizes.py) uses heavy-atom counts of the actual
test molecules. The same atom head is used everywhere, so size errors
cannot differ between these decoders.

| Source | Target heavy atoms | Examples | Competing exact | Motif exact | Wrong count |
|---|---:|---:|---:|---:|---:|
| Added PubChem | 11–20 | 22,147 | 21,584 | 21,558 | 1 |
| Added PubChem | 21–30 | 27,316 | 25,286 | 25,390 | 58 |
| Added PubChem | 31–40 | 537 | 391 | 396 | 5 |
| Older holdout | 1–10 | 12 | 11 | 9 | 0 |
| Older holdout | 11–20 | 2,750 | 2,661 | 2,656 | 0 |
| Older holdout | 21–30 | 10,255 | 9,549 | 9,592 | 25 |
| Older holdout | 31–40 | 5,749 | 3,257 | 3,356 | 31 |
| Older holdout | 41–50 | 1,234 | 182 | 204 | 82 |

Only 16.53% of 41–50-atom molecules reconstructed exactly. Of 1,030
misses, 948 had the correct size. Among those there were 673 first
reported valence failures, 141 aromatic failures, one disconnection
and 133 valid different molecules. The size mechanism alone cannot
explain these losses. Element, charge and edge errors can all contribute
to a valence failure. In the more common 11–20-atom PubChem bin
the motif schedule lost 26 exact reconstructions. The aggregate gain
is not uniform across sizes.

### Cost and reuse in optimization

On one A100, median decoder-only times per 16 inputs after warmup
were 54.9 ms for the original, 57.3 for graph, 70.6 for competition
and 89.5 for the motif schedule. The motif version cost about 27% more
than competition and 63% more than the original. An independent timing
gave 46.6, 48.4, 59.5 and 75.4 ms. These estimates exclude chemistry
checks, the encoder and any external scoring models.

Among 1,024 new draws, exact recovery after canonical re-encoding rose
from 95/1,008 eligible to 150/1,001. This compares each decoder's
own generated identities. Poor recovery remains a substantial weakness.
Median cosine similarity between nearby decoder gradients was above
0.9995 for both. The largest gradient norm was 340 for competition
and 1,870 for the motif schedule, with 0 versus 3 reversals on 128
probes. The largest single probability changes were 0.057 and 0.179
for the same displacement length 0.01. New probes also found spikes
in competition. These maxima are sensitive to the input sample.

## Fixed translation at unit scale

This last comparison used the **same frozen decoder** as the final
study. Only the generation distribution changed. The candidate and
translated competition arms use the same Gaussian noise plus the
learned center, with scale 1.0. The standard arm receives the same
noise without translation. These are 25,000 new draws per arm.

| Input and decoder | Valid | Aromatic | Amide | Unchanged and valid |
|---|---:|---:|---:|---:|
| Standard, competition | 24,847 | 605 | 2,338 | 24,624 |
| Translated, competition | 24,827 | 1,281 | 3,372 | 24,163 |
| Translated, motif schedule | 24,737 | 2,829 | 10,751 | 23,881 |

The motif schedule gave 98.948% native validity [98.814%, 99.067%]
and missed the prespecified goal. It yielded 11.316% valid aromatic
and 43.004% valid amide molecules. Three-membered and large-ring
counts fell to 4,250 and 4,343. Relative to translated competition
it fixed 59 failures and introduced 149, a net −0.360 points
[−0.473, −0.247]. Translation is an optional way to enrich motifs.
Only the standard-Gaussian confirmation supports the headline claim
for this motif decoder.

The 24,737 translated motif outputs counted valid were all readable
and absent from the catalogue. There were 24,734 distinct molecules
and 20,668 distinct nonempty scaffolds. Of all attempts, 2,470
were absent, aromatic and free of the two ring-size flags.
About 49.1% of the first 10,000 matched readable molecules contained
sulfur and 8.34% matched the cyclic urea pattern. The unit-scale
translation alone produced the same sulfur excess. Bond-only layers
cannot introduce sulfur atoms. A high motif yield from a narrow region
can hide composition bias.

## What to try next

1. **Separate atom errors from bond errors in large molecules.** On matched
   validation rows of 31–50 atoms, align slots and substitute just target
   atom/charge labels, then just target bond orders, then topology. This
   is a diagnostic with ground truth, never an inference or validity
   procedure. Separate valence, aromatic, wrong-valid-graph and size
   failures. Use it to choose which predictions need additional supervision.
2. **Train on large real reconstructions that the frozen model misses.**
   The current bank protects only already-exact real reconstructions.
   It largely omits the hard large cases. Try a small residual with a
   replay stratum for these misses and atom-matched targets, retaining
   small exact reconstructions and valid prior examples. Keep a
   scaffold-disjoint size-balanced evaluation separate from model selection.
3. **Make the motif decoder easier to invert.** Distill optimized inverse
   codes into the encoder on training-only generated graphs. Use graph
   reconstruction as the main criterion because more than one latent
   can encode a molecule. Compare one-pass recovery, diversity and real
   reconstruction. Keep standard-prior predictions fixed during this test.
4. **Preserve single-decoder generation and learn a broader latent prior.**
   A small invertible transform fitted to training posteriors could replace
   a single translation. Evaluate both the original and transformed prior.
   Match size and elemental composition across batches and track scaffold
   concentration to detect collapse. A high validity percentage cannot
   select a good sampling distribution by itself.
5. **Replicate the complete motif fit.** Repeat independent seeds and
   bank construction, including the topology and motif layers. Aim to
   improve strict unchanged-label validity and aromatic yield together.
   Follow with a matched downstream optimization study measuring both
   fresh scores and degradation in validity off the prior. This session
   did not establish an advantage for binding optimization.

## Execution and verification

The fixed checks covered both primary comparisons and two separately
locked follow-ups. A conservative 98.75% Wilson interval for each of the
four native validity tests gives lower bounds of 99.077% for gated,
99.303% for competition, 99.094% for standard motifs and 98.774%
for translated motifs. Those bounds address draw noise. They do not
address the variance of the training procedure, new datasets or adaptive
optimization.

The scheduler recorded 48 completed evaluations, training runs and
short audits. Two interactive submissions were rejected before dispatch
because the queue supplies its own wall limit. One pending V100 job was
cancelled before its A100 replacement. A few interactive clients exited
with code 255 after writing complete outputs. LSF recorded DONE and the
files were verified. The allocated GPU jobs used about 3.19 combined
GPU-hours including interactive checks. All substantial model computation
ran on DTU. Only smoke tests, regression checks and saved-output analysis
ran locally.

The archive contains the original source bundles, LSF launchers, job
receipts, locked plans, per-draw panels, banks, weights and hashes. The
Mosaic branch includes the runnable code, chosen weights and compact
registry. Large training banks and complete panels remain in the separate
study archive. For a local gallery run the saved-output renderer in the
[methods guide](research-methods.md). The original training run, default
inference behavior and main branch are unchanged.


We verified 473 original files against the cluster-side SHA-256 index.
All 47 targeted tests passed in a clean Git export, including slot-order
invariance, symmetry, gradients, portable assembly and holdout exclusion.
For each of the four bundled refinement options, CPU inference reproduced
the saved canonical outputs of the first 16 matched GPU draws. This is
a small portability check. The results do not rely on an editable
installation of the old repository.
