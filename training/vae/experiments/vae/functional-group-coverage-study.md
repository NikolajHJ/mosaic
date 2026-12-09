# Closing the functional-group gaps

The comparison starts from the fixed-connectivity VAE head selected in
job 30639529. It uses the learned aromatic logits and one guarded
bond-order pass. Group frequencies use all Gaussian draws as the
denominator, including invalid outcomes. Targets come from the archived
88,170-molecule sample of the 60M training view, reweighted by the
heavy-atom counts of the corresponding generated output.

The chemistry checker labels training proposals and evaluates the raw
argmax panels. New learned edits operate on logits before argmax. All
arms use identical latent draws and compare to their own frozen
readout on that panel. The files retain the failed attempts.

## What held back the existing head

Replaying the frozen bond-order head on 4,096 draws yielded little
after its first pass, even with edited edges frozen across passes.
Amides went from 1,222 after one pass to 1,227 after four, esters from
176 to 182 and acids stayed at 20. The head leaves element identities
unchanged. It already raised ketones from 7 to 466 after one pass
(11.38%, against a size-matched training rate near 5.84%). Ketone
frequency is therefore monitored without rewarding additional ketones.

## Three ways to expand the edits

- [Local atom and terminal attachment](compact_motif_growth.py)
  compares substitutions and adding terminal atoms, optionally combined
  with changing a neighboring bond order. The first insertion pilot
  exposed extra pair logits when it occupied a slot previously masked
  as absent. The corrected action explicitly assigns NO_BOND to every
  non-parent edge of the new slot. In the two-terminal variant, pairs
  of elements and bond orders are mined from the real training graphs
  and constrained by a joint valence budget.
- [Learned peripheral replacement](compact_motif_fragments.py) mines
  acyclic branches by cutting one edge from real training graphs.
  Frequent branches across the target groups define the proposal
  library. Generated graphs offer detachable branches of matching
  size. The head learns gain probabilities per group and a separate
  preservation/safety score from verified candidate edits. Replacements
  keep the attachment edge and the atom count. Multiple replacements
  can use disjoint sites and different predicted target groups.
- [Composed readout](compact_motif_stack.py) compares independent
  leaf-growth and fragment heads plus both application orders. A
  composed output still goes through one raw argmax. Each replay
  verifies the exact referenced checkpoint digests.

The single-threshold head can concentrate edits in the easiest family.
The later threshold protocol calibrates each group's confidence
separately, using source-distribution prevalence as a two-sided
target. The alternative coverage grid derives score cutoffs from a
different panel at multiple candidate acceptance fractions.
The combined screen is separate from individual calibration, and
families can be absent from the chosen policy when they lack a safe
gain. The fresh confirmation panel uses the entire locked readout.

## Early matched confirmation on RunPod

The following rows use 4,096 same-seed fresh draws and the compact
bond-order checkpoint. All rows yielded the same 4,053 valid graphs
and 3,046 aromatic molecules. Each retained the matched
reconstruction outcomes on its own 384-molecule test panel.

| Arm | Amide | Ester | Acid/carboxylate | Sulfonamide | Nitrile | Nitro | Carbon-bound halogen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen comparator | 1,222 | 176 | 20 | 9 | 19 | 0 | 993 |
| Substitution | 1,247 | 178 | 24 | 8 | 95 | 0 | 1,103 |
| Corrected single leaf | 2,249 | 432 | 155 | 9 | 19 | 0 | 993 |
| Peripheral replacement | 1,228 | 176 | 45 | 9 | 159 | 54 | 1,110 |
| Individually calibrated fragments | 1,295 | 177 | 177 | 9 | 148 | 1 | 1,097 |
| Sulfonamide-only fragment replay | 1,219 | 174 | 20 | 185 | 19 | 0 | 986 |
| Fragment then single leaf | 2,285 | 436 | 298 | 9 | 148 | 1 | 1,097 |
| Two-terminal edits, coverage calibration | 2,030 | 393 | 229 | 9 | 19 | 0 | 993 |
| Context-aware fragments | 1,222 | 176 | 20 | 334 | 19 | 0 | 1,609 |
| Shared rare-group bank, coverage calibration | 1,221 | 175 | 54 | 56 | 75 | 52 | 1,059 |

More weight on nitrile, nitro and halogen gain in one shared selection
increased nitro to 243/4,096 and halogenated molecules to 2,730/4,096,
while yielding 59 nitriles. Halogen incidence overshot its reference.
This motivates independent confidence calibration and a check of the
combined recipe against both target deficits and target excesses.

Coverage-calibrated paired terminal edits reached 49.56% amides,
9.59% esters and 5.59% acids/carboxylates. Their output contained
22.95 heavy atoms on average, versus 22.18 in the comparator. The
earlier single-leaf composition gained more acid at 7.28%, with
55.79% amides. The context-aware fragment features brought
sulfonamides to 8.15% and carbon-bound halogens to 39.28%.
They were 7.64% and 38.41% in the size-matched training reference.
This arm selected neither nitrile nor nitro on its coarse
calibration grid. The broad rare-group replay selected both,
but reached only 1.83% and 1.27% on fresh draws. In the individual
calibration sweeps, the broad bank hit about 4–5% nitriles and
4% nitro at some thresholds. Evaluating or composing these choices
requires tracking what other groups and structural metrics each
edit affects. The training bank had sites for all five rare groups,
so absence of any candidate alone cannot explain the remaining gaps.

On the 1,536-draw calibration panel, the five independently selected
rare-group thresholds found at least one successful edit on 335
molecules. Of these, 124 supported more than one target group,
including 76 that supported both an acid and a sulfonamide edit.
An offline capacity check using the recorded top candidate for each
group assigned 324 edits under a one-edit-per-molecule limit while
protecting existing motifs and aromatic status. It needed 603
additional motif occurrences to reach all five targets. This explains
why independently tuned thresholds yield less when composed. It
also points to increasing the available distinct attachment sites
and evaluating the marginal contribution of second and third
edits after the first edit. The overlap and capacity checks reuse
calibration data and are not held-out generation results.

The rankers modify logits using proposals chosen from a hardened
intermediate graph. Within a selected action, gradients can flow
through the logits. Candidate enumeration, hard slot activation
choices and action selection have discrete boundaries. Validate
gradient behavior separately before using a new readout in latent
optimization. These experiments measure unconditional generation
and held-out reconstruction.

Repository output is under
`C:/Users/nikol/mosaic-artifacts/vae-functional-coverage-20261208a`
locally and `/work3/s234818/mosaic/vae-functional-coverage-20261208a`
at DTU. The verified initial RunPod archive is `first-pilots.tgz`,
SHA-256 `281a8b799c2e7fe629ca3d77b6b26d8aa60cb9545a1534d5405fa2bb98edcd12`.
`remaining-pilots.tgz` has SHA-256
`720e6f376fe90f65eb6db33c64f35f62515944562e77c2ef558a45af1dbf212c`.
`quota-final.tgz` has SHA-256
`e061b5f1fa991b934253be91f9fc027a252eac09189c7fa45ab9333737dcb416`.
The 35-minute budget timer terminated the A40 pod. It interrupted
the second comparison of composed readouts before those reports
were retrieved. The verified input archives retain the models and
policies needed to replay the paired and context-aware composition.

## Longer DTU comparisons

| Job | Comparison |
| --- | --- |
| 30652849 | Learned peripheral replacements with individual calibration and up to three disjoint sites |
| 30652850 | Larger single-terminal fit with separate thresholds for amide, ester and acid |
| 30652935 | Larger two-terminal fit with coverage-calibrated thresholds |
| 30652939 | Context-aware peripheral ranker and expanded rare-group catalog |
| 30653373 | Locked paired-terminal and context-aware readouts, alone and in both orders |

The fit jobs use a new seed, larger training banks and a separate
screen before 50,000-draw confirmation. Comparisons track raw validity,
aromatic yield, three-membered-ring count and held-out reconstruction.
The locked stack evaluates both orders on 50,000 new draws with fixed
heads and no fit. An initial submission for the rare-context run,
30652934, was canceled before it started because it contained two
invalid catalog options. Its replacement is 30652939.

### First 50,000-draw DTU result

Job 30652849 completed. Its independent screen selected an operating
point that reached the nitrile target within 0.11 percentage points
on the confirmation draws. It nearly matched the comparator in
aromatic yield and retained every exact reconstruction.

| Metric | Frozen comparator | Edited | Training reference |
| --- | ---: | ---: | ---: |
| Raw argmax validity | 99.136% | 99.142% | |
| Aromatic | 75.102% | 75.106% | |
| Held-out graph exact | 7,657 / 7,765 | 7,657 / 7,765 | |
| Amide | 31.15% | 31.01% | 49.52% |
| Ester | 4.05% | 4.02% | 9.93% |
| Acid/carboxylate | 0.42% | 2.55% | 9.79% |
| Sulfonamide | 0.28% | 0.48% | 7.63% |
| Nitrile | 0.50% | 4.68% | 4.79% |
| Nitro | 0.002% | 0.03% | 4.28% |
| Carbon-bound halogen | 23.31% | 24.60% | 38.36% |

The local verified archive is `motif-fragment-cal-30652849.tgz`,
SHA-256 `4ba6ab79cabd1ae4a96db680dc425380ff8f4a028ed3366b5932c9abc5969d41`.
The 2,342 nitrile-bearing outputs span 2,105 distinct scaffold
labels, versus 240 for the original 252. The paired output
audit recorded three validity gains and zero validity losses.

The local Python regression suite passed 22 tests using a writable
pytest base directory. Ruff lint and format checks passed.

On its 8,192-draw selection panel, the longer single-terminal run
raised acid/carboxylate incidence from 0.37% to 5.24%. The selected
arm also produced 54.97% amides and 14.07% esters, exceeding their
references, with 8,118 valid graphs in both arms. The stronger
sparsity offsets lowered the ester and amide gains simultaneously.
The paired-terminal policy is worth testing at scale because its
short confirmation stayed nearer to both targets.

## Completed DTU comparisons and follow-up

The five jobs above completed. The strongest combined policy used
fragment replacement before terminal growth in job 30653373.
Across 50,000 matched draws it had 99.136% raw validity and 75.106%
aromatic yield. All arms in that job retained the same 7,657 exact
reconstructions out of 7,765 held-out graphs.

| Group | Combined policy | Size-matched training reference |
| --- | ---: | ---: |
| Amide | 47.972% | 52.140% |
| Ester | 9.750% | 10.315% |
| Acid/carboxylate | 4.718% | 9.260% |
| Sulfonamide | 8.108% | 7.817% |
| Nitrile | 0.504% | 4.747% |
| Nitro | 0.002% | 4.271% |
| Carbon-bound halogen | 37.990% | 38.275% |

Reversing the edit order reduced sulfonamides to 4.634%.
The rare-context job 30652939 reached 7.012% acids/carboxylates,
2.132% nitriles and 0.816% nitro in a separate readout.

### December 9 matched comparisons

The [targeted runner](compact_motif_gaps.py) uses the frozen
fragment-then-growth policy as its shared control. The output key
`fixed` refers to that combined control. All comparisons draw the
same latent vectors from seed 26133741 with matching panel offsets.
No variant updates the shared VAE or its existing edit heads.

| Job | Run | Hypothesis | Allocation |
| --- | --- | --- | --- |
| 30669637 | `gap-nitrile` | Recalibrate the successful nitrile fragment ranker from 30652849 on the combined output and accept one edit. | A10, 90 minutes |
| 30669638 | `gap-nitro` | Train a nitro-specific fragment ranker on the combined output. Mine the nitro branches from real training graphs, screen up to six sites per branch size and use nitro gains when sampling positives and mining unsafe negatives. | L40S, 120 minutes |
| 30669639 | `gap-carbonyl` | Replay the independently trained two-terminal head from 30652935 as a second growth pass. Calibrate amide, ester and acid separately, measure each single-group policy and screen their joint thresholds. | A10, 105 minutes |

The 4,096-draw calibration and 8,192-draw selection panels are
independent. Each passing selection triggers a locked 50,000-draw
confirmation and held-out reconstruction check. The confirmation
decision records targeted prevalence distance and the existing raw
validity, aromatic yield, 3-member ring, exact-reconstruction and
other-group retention checks. A failed gate leaves the per-draw
output and metrics for diagnosis.

DTU experiment root is
`/work3/s234818/mosaic/vae-functional-gaps-20261209a`. The release
adds four runner modules to the sealed coverage-v2 source and
verifies their SHA-256 digests before each worker runs. Each job
performs a real-input two-latent GPU smoke check first. The matched
run reserves 0.5 GiB of output space through the existing quota
guard.

Release archive `functional-gaps-v1.tgz` has SHA-256
`dc5b310708b97abca41039a5a39e5fdfe366447e52454e826054bda9e963a8a1`.
All three generated command lines parsed on DTU before submission.
Twenty-four local regression tests passed.

### Confirming the three specialists together

The three individual jobs passed all gates. On their shared
50,000-draw panel, nitrile moved from 0.494% to 3.946%, nitro
from 0% to 4.136%, acid/carboxylate from 4.856% to 8.080%, and
amide from 47.734% to 53.482%. The carbonyl selection retained
amide and acid thresholds. Esters stayed close to 9.77% across
the panel. All three kept the same 49,559 valid and 37,430
aromatic outputs, and recovered the same 7,657 out of 7,765
held-out graphs exactly.

The [combined runner](compact_motif_combined.py) keeps the
fragment-then-growth decoder as the control. Each variant adds
the three successful specialists at their previously confirmed
thresholds and performs one raw argmax after all stages. It screens
all six orderings on 8,192 new draws. It then freezes the chosen
ordering for 50,000 separate draws and the full held-out
reconstruction panel. The seed 26138253 differs from the
individual comparisons. The held-out check requires at least
90% of the isolated improvement for **each** of the four groups,
along with the earlier raw validity, aromatic yield, 3-member
ring, exact reconstruction, other-group retention and target
distance checks. A successful screen alone does not release the pilot.

The [conditional pilot](compact_motif_combined_pilot.py) uses four
common Gaussian starts with identical valid raw graphs across arms
and matched fixed slots. Each arm gets 33 frozen Protenix-Tiny BRD4
contact evaluations, including the initial and final states, with
32 normalized updates capped at L2 length 0.20. The model loads
the same validated native source and pocket as the degree pilot.
Each arm freshly evaluates its one-hot founder and every distinct
valid edit representable in that same context. It records charged
graphs, changed occupied slots and vocabulary mismatches as
separate rescoring exclusions. Protenix in this setup receives
elements and bond existence at fixed slots and cannot score the
full charged nitro graph. The score is a frozen-context predicted
contact proxy and does not include a new pose or affinity estimate.

DTU output root is
`/work3/s234818/mosaic/vae-combined-motifs-20261209a`. The two
stages share DTU job **30682920**, one A10 with four cores and a
150-minute limit. The launcher checks the held-out
decision before loading Protenix. The sealed overlay
`combined-motifs-v2.tgz` has SHA-256
`fc46c99d18f5dbac16d80ec7db79822d7b3cecda145fc425208ea511385ebd4e`.
Both entry points passed their DTU preflight, and 26 focused local
regression tests passed. The allocated worker runs a real-input
gradient smoke check before starting the ordering screen.
