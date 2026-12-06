# Which bond edits increase aromatic yield on fresh VAE draws?

Checkpoint 634116, independent of the running epoch-48 job. All counts in this
record describe unmodified decoder outputs unless explicitly labeled as
counterfactual edits. The objective is higher distinct aromatic yield with
preserved sampled validity, argmax validity and exact graph reconstruction.

## What the previous comparison missed

Of the seven categorical draws that lost aromaticity under protected
whole-ring supervision, six failed RDKit sanitization and one became a valid
nonaromatic molecule. On the unprotected arm six failed sanitization and one
became disconnected. In the protected arm all four newly aromatic draws had
been invalid under control.

On the previous 1,024-draw control panel, 556 sampled molecules contained a
five- or six-membered ring. Only 19 contained an aromatic ring of either size.
The local 512-molecule PubChem validation panel contained 502 with a ring
of those sizes and 460 with an aromatic one. Generating a ring of approximately
the right size appears much easier than coordinating the aromatic bond orders.
The counts describe these panels, not the prevalence in the 60M corpus.

## Experiment

From 4,096 independent training-bank draws, 68 chemically eligible sites
allowed at least two verified bond assignments. Conditional on those enumerated
assignments, the median probability share of the fully aromatic assignment was
1.0 at the precision of the calculation. In the bounded search, converting
one raw bond label to aromatic sufficed for 22 sites and two sufficed for the
other 46. Each edit was verified on the whole graph, with off-ring bond types
preserved after sanitization. This measures feasibility with the surroundings
fixed.

* Every fourth update draw four candidate sites. Repeat the search on the
  current graph, stop at the smallest verified edit and apply a bond-logit
  margin only to edges needing a change. An already-completed site gets no
  edit gradient. Ties prefer assignments with greater model support.
* Protect four examples selected from 46 independent, actually sampled
  valid aromatic molecules by supervising their mapped ring bond labels.
  Also include four anchors from 237 independently verified valid prior
  molecules. Preserve the starting distributions around these examples
  and the edited molecules, excluding edited edges from that penalty.
* Use total weight 0.06, relative weights 1 for the edit, 0.5 for the
  positive-site margin and 3 for distribution preservation. A second
  treatment restricts this auxiliary gradient to the parameters of the
  bond readout. The ordinary loss updates the entire VAE in all three arms.
* Train each arm for 64 updates with 32 real and 32 prior molecules and
  microbatches of 16. Match checkpoint, restored AdamW, training examples,
  dropout and prior draws. Score the original 1,024-draw panel, a fresh
  4,096-draw panel (seed 2026112691) and 512 held-out reconstructions.
  Use independent RNGs for candidate selection and for evaluation.

[Objective](aromatic_margin.py) · [Matched pilot runner](aromatic_margin_pilot.py)

| Arm, 64 updates | Fresh distinct valid aromatics / 4,096 categorical draws | Valid categorical / 4,096 | Valid argmax / 4,096 | Distinct valid amides, categorical | Exact / 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 118 | 2,809 | 3,699 | 264 | 469 |
| Minimal edit + positive retention | 152 | 2,791 | 3,642 | 241 | 473 |
| Same auxiliary gradient, bond readout only | 127 | 2,660 | 3,629 | 277 | 473 |

The full-gradient treatment gained 50 and lost 16 aromatic draws relative
to the control and gained 228 and lost 246 valid draws. Its argmax aromatic
yield went from 174 to 241. On the original 1,024-draw panel, the same
treatment increased distinct sampled aromatics from 19 to 32 and sampled
validity from 672 to 684. Both panels were evaluated on the same training
seed. The bond-readout-only treatment failed the validity checks on both
panels. Each arm saved its per-draw outputs and endpoint weights. Full
outputs and the exact local launch script are in the local artifact directory
`mosaic-artifacts/vae-aromatic-margin-20261126a`.

A separate fixed panel (seed 2026112698) contained 68 verified near misses
from 4,096 source draws. At the endpoint, the control completed the exact
mapped aromatic site with the original incident topology in 7/68 cases.
The full-gradient treatment completed 23/68 and the bond-readout arm 17/68.
Of these 68 molecules, 47, 44 and 48 remained chemically valid respectively.
The site-completion gain therefore generalizes outside the training bank.

The sequential arm times (1.96, 4.15 and 2.71 seconds/update) varied
substantially even on updates where no auxiliary term ran. To measure the
overhead under comparable load, rotate all six possible arm orders on one
RTX 4060 with the same real batch and paired RNG on each step. After four
warmup steps, the next 20 updates per arm took 3.11, 2.99 and 3.53 seconds
on average, respectively. Both additions met the 40% local steady-state
budget. The apparent negative overhead for joint training should be treated
as timing variation. Local setup to the first training log took approximately
37–41 seconds longer when preparing the auxiliary banks, based on file
timestamps. Production-scale V100 overhead for this loss is unmeasured.

### Half of the learned change

Interpolate matching floating-point parameters halfway between the control
and joint-treatment endpoints. They share the same source checkpoint and
matched training data. This tests the size of the learned parameter change.
Training directly with a lower loss weight is a separate experiment. Evaluate
the midpoint on the first fresh panel and evaluate all three endpoints on a
second fresh panel (seed 2026112696). Both panels contain 4,096 draws.

| Panel | Weights | Distinct valid aromatic, categorical | Valid categorical | Valid argmax | Distinct valid amide, categorical | Exact / 512 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | Control | 118 | 2,809 | 3,699 | 264 | 469 |
| First | Half | 134 | 2,818 | 3,680 | 256 | 472 |
| First | Full | 152 | 2,791 | 3,642 | 241 | 473 |
| Second | Control | 116 | 2,771 | 3,710 | 322 | 469 |
| Second | Half | 128 | 2,795 | 3,700 | 309 | 472 |
| Second | Full | 143 | 2,769 | 3,691 | 290 | 473 |

The midpoint increased sampled validity, distinct valid aromatics and exact
reconstruction on both comparisons. It also lowered argmax validity and amide
yield on both. Independent evaluation draws test generalization of this one
trained model. They do not establish reproducibility across training seeds.
The present pilot does not qualify for production under the original gates.

## Sampling diagnostic

Separately, freeze the original checkpoint and compare standard-normal draws
with a global shift estimated from training posterior means, then with a
shift and covariance transform. Fit to training data only. Include both
within-posterior and between-molecule variance, shrink covariance halfway
toward identity, and compare the same 4,096 random vectors and categorical
RNG draws. Report validity, distinct motifs, scaffold counts and matches to
the small fitting panel. This diagnostic changes the generation distribution
and cannot demonstrate improvement of the decoder at standard-normal inputs.
[Prior diagnostic](aromatic_prior_audit.py)

At the frozen starting checkpoint, standard-normal sampling gave **109**
distinct valid aromatics and **2,883** valid categorical draws out of 4,096.
Shifting the mean gave 93 and 2,685. Shifting the mean and adjusting the
covariance gave 88 and 2,436. No categorical arm reproduced an exact SMILES
from the 512-molecule fitting panel. Both moment-matched alternatives lowered
validity and aromatic yield on this panel. More complex distributions were
outside this test.

## DTU production-batch comparison submitted November 26

| Job | Purpose | Allocation / dependency |
| --- | --- | --- |
| 30395197 | Screen current recipe against directly trained aromatic weights 0.03 and 0.06 | One 32 GB V100, four CPU cores, six-hour limit |
| 30395198 | Decide whether to submit two further matched training seeds | One CPU slot after 30395197 ends |
| 30395199 | Decide whether to submit a matched amide interaction experiment | One CPU slot after both 30395197 and amide benchmark 30390687 end |

Every training arm starts independently from the immutable update-634116
checkpoint (SHA-256 `20995e2fd583eb77da107a5efbd0c1eeb4c52bf7f5deb2d88f5de2eead04786d`).
One arm gets 512 updates, 240 real examples and 240 prior examples per update,
in microbatches of 48. Both treatments send the same auxiliary formulation
through the full decoder. A seed controls the training-data permutation,
dropout, posterior draws and private prior generators. Each repeat also has
its own training bank and evaluation seeds. Within a repeat all arms share
these inputs. The screen trains the two weights directly.

Measure fixed panels at relative updates 0, 128, 256 and 512. Independently
evaluate the saved endpoint on 16,384 fresh latent draws, 2,048 held-out
PubChem reconstructions and a mapped-site panel drawn independently of
training. Store paired argmax and categorical SMILES, failed draws, reference
molecules and reconstructed SMILES. The main outcome is distinct valid
aromatic molecules per fixed draw budget. Report amides, distinct scaffolds,
three-membered rings, sampled and argmax validity and exact reconstruction.
Wall time per training update excludes eight warmup updates; the report also
amortizes one-time training-bank construction separately.

Confirmation requires higher aromatic yield, no observed decrease in either
validity measure or exact reconstruction, and at most 40% update-time
overhead. Among passing arms prefer preservation of amide yield, then the
larger aromatic gain, then the lower weight. The confirmation allocation runs
only the selected dose and its paired control on each of two fresh training
seeds and reports whether the original gates passed on all three.

The interaction allocation requires an affordable standalone amide gain in
30390687 and an affordable aromatic gain with an amide decline at both 256
and 512 updates, or an amide decline at both screened doses at 512. Skip this
allocation if a screen arm already passes while preserving amides. Otherwise
train standalone amide and combined amide + aromatic arms on the original
screen seed. Reuse the matched screen control and aromatic-alone endpoint.
The amide formulation retains weight 0.1 and its original cadence. Comparisons
against the reused arms involve separate V100 allocations. No stage promotes a
checkpoint to production.

DTU work and receipts live under `~/dbmol-control/vae-margin-benchmark-20261126a`.
The stage-level result is `<stage>/comparison.json`. Each per-seed arm also
saves `arm-result.json`, `training.jsonl`, `quality-panel.jsonl`, its final
checkpoint and `endpoint/draws.json`. The release and submission receipts
are mirrored in the local `mosaic-artifacts/vae-margin-benchmark-20261126a`
directory. The scheduler callbacks record their decisions separately and
require complete results before requesting a GPU.

[Study recipe](margin-benchmark.json) · [Benchmark runner](margin_benchmark.py) ·
[Selection rules](margin_decisions.py) · [LSF submission](submit_margin_benchmark.py)

### November 26 launch rehearsal

DTU CPU job **30395661** completed with the archive submitted for screen
**30395197**. The worker authenticated the 60-million-row corpus and both
checkpoint handoffs, restored the 5,058,652-parameter model and all 421 AdamW
parameter states at update 634116, and evaluated 32 prior draws and 16 real
PubChem holdouts. It verified that the exact reconstruction count agreed with
the saved molecules. The receipt is in
`~/dbmol-control/vae-margin-benchmark-20261126a/audit-cpu/passed.json`.

A separate RTX 4060 rehearsal used the same released code and starting weights.
The control and combined-loss arms had identical initial raw outputs on 128
prior draws and 48 held-out molecules. Each arm took eight real optimizer
updates, saved a checkpoint, reloaded it and produced paired endpoint results.
The combined arm found four aromatic edit sites and three amide sites across
its scheduled calls. This rehearsal used 32 real molecules per update,
microbatches of 16 and a reduced functional-group proposal budget to fit the
laptop. Its endpoint counts are an integration check. The 512-update V100
screen supplies the production-batch timing and the estimate of motif yield.

All three planned seeds produced usable aromatic targets on the RTX 4060.
The training banks contained 68, 58 and 64 eligible ring sites, respectively.
Their independent evaluation banks contained 65, 68 and 58 sites.
The focused worktree suite passed 42 checks. The sealed deployment passed
all 41 checks applicable to it. The extra worktree check exercises a separate
prior-distribution analysis. A reporting regression decodes a small CPU VAE
and checks that saved endpoint molecules reproduce the reported counts.

The CPU callback checks used DTU's Python 3.9, the deployed submission template
and the actual screen receipt. Replaying a submission receipt kept the original
job ID. An interrupted submission with no acknowledgement required
reconciliation. The local rehearsal files and downloaded CPU receipt are in
`mosaic-artifacts/vae-margin-benchmark-20261126a/`.

## November 27 production continuation

Job **30413293** starts from the production checkpoint at update **647862**.
It uses one 32 GB V100 and four CPU cores for up to four hours. DTU CPU
rehearsal **30413292** verifies the release, checkpoint, optimizer state,
data and evaluation before the scheduler releases the GPU job.

The continuation adds the full-decoder aromatic margin at weight **0.03**
every fourth update. It restores AdamW, the training-data cursor and saved
random states. A fixed target bank is built from the parent checkpoint with
an independent seed. The leg ends at update **649862** if the quality checks pass.

The baseline and the 512-, 1000- and 2000-update checks each evaluate 16,384
fixed prior draws and 2,048 held-out molecules. The parent panel supplies
the reference for this production leg. A drop beyond two percentage points
in either validity measure or half a point in exact reconstruction stops the
run at the checked checkpoint. The last check also requires increased
distinct valid aromatic and amide yields. Each panel records the scaffolds
and raw draws. The endpoint decision is stored alongside the saved checkpoint.

The job recordings are under
`~/dbmol-control/vae-aromatic-continuation-20261127a`. Checks and raw draws
are under `segment/aromatic-panel/`. [Runner](aromatic_continuation.py) ·
[Production recipe](aromatic-continuation.json)

The DTU rehearsal passed and the V100 worker evaluated the baseline. The
parent produced 10,907 valid categorical samples, 476 distinct valid
aromatics, 1,249 distinct valid amides and 14,810 valid argmax decodes from
16,384 prior draws. It reconstructed 1,954 of 2,048 held-out molecules exactly.
The training bank contains 59 verified edit sites, 56 aromatic positives and
237 valid reference molecules.

The worker completed 2,000 updates. Its final checkpoint at update 649862
passed the validity and reconstruction checks and missed the requirement
that both motifs increase. The training leg paused at that checkpoint.

| Updates in leg | Distinct valid aromatics | Distinct valid amides | Valid samples / 16,384 | Exact / 2,048 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 476 | 1,249 | 10,907 | 1,954 |
| 512 | 485 | 1,310 | 10,759 | 1,961 |
| 1,000 | 446 | 1,259 | 10,721 | 1,950 |
| 2,000 | 440 | 985 | 11,220 | 1,960 |

The margin found an eligible edit on 66, 30, 25 and 28 of the 125
scheduled calls in successive 500-update blocks. That shows the edit
signal weakened. The logs aggregate completed and ineligible sites. This
leg compares with the starting checkpoint and has no simultaneous
continuation control.
