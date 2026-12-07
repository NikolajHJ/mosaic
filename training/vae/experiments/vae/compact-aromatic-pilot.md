# Matched aromatic generation pilot for the compact VAE

This compares bond-order updates to the frozen 256-coordinate compact model
on standard Gaussian inputs. The compact encoder, slot decoder, generation
backbone and existing chemistry layers retain their original weights. The
sole trainable module in the refit is a copy of the existing loop scorer.

## Method

The [runner](compact_motif_pilot.py) shares the frozen generation prefix and
computes the control with the original motif offsets. An experimental arm
changes the loop scorer or its offset, optionally lowers the existing amide
offset, and runs the same downstream topology and degree layers. It applies
the change to the compact output with the cube of the generation routing
weight. It preserves atom classifications, charge logits and the margin
between the strongest bonded category and the no-bond logit. This keeps the
order update focused on existing bond decisions. The scored output is one
raw argmax. Verification of chemical targets happens during training.

For training, mine existing, chemically eligible five- and six-membered
rings from a separate Gaussian seed. Keep an all-aromatic perimeter only if
the exact proposed product sanitizes and retains any original amide. A site
must also have compatible bonds at the layer receiving the gradient. Average
the edge loss and a worst-edge term within each ring. An anchor loss keeps
the copied score close to the frozen score on supported neighboring and
unrelated edges. Training never uses the screening or confirmation inputs.

Startup verifies the compact checkpoint digest, exact equality between the
assembled control and its existing bond logits, and a finite nonzero latent
gradient. The local regression suite checks that the update changes bond
order while keeping both directions and the presence decision consistent.

## Selection and confirmation

Each arm sees the same Gaussian points and same real graphs as its control.
Count valid aromatic molecules across all draws, total aromatic rings,
heteroaromatics, amides, urea, cyclic urea, sulfonamides, esters, ethers,
nitriles, unique molecules and nonempty scaffolds. Real graphs are evaluated
by stereo-free exact identity and target size. A screen candidate requires
raw validity above 99%, increased aromatic yield, and at least the control
exact counts overall and for 41–50 atoms. The aromatic screen allows up to a
2% relative loss of amides. The DTU joint screen requires an amide gain too.
Selected weights and offsets are locked before testing 7,765 held-out graphs
and 50,000 fresh Gaussian draws. The decision records the validity point
estimate and whether the lower 95% Wilson bound also exceeds 99%.

## Runpod screen

The A100 screen used seed 26123701, 4,096 training draws, 200 refit updates,
8,192 matched screening draws, and 1,536 real validation graphs. The
training bank contained 654 verified graphs and 653 compatible whole rings,
with 48,584 anchored edges. The joint offset screen used the same evaluation
draws and kept the existing pretrained scores. All screened arms gave
1,517/1,536 exact validation outputs, matching the compact control.

| Arm | Valid / 8,192 | Aromatic molecules | Aromatic rings | Heteroaromatic | Amide | Distinct scaffolds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen compact | 8,124 | 415 | 435 | 109 | 2,119 | 6,657 |
| Refit, offset 4.0 | 8,112 | 555 | 582 | 206 | 2,110 | 6,653 |
| Refit, offset 4.4 | 8,119 | 537 | 563 | 198 | 2,113 | 6,661 |
| Original loop scorer at 3.65, amide at 4.2 | 8,120 | 455 | 477 | 125 | 2,154 | 6,660 |

The highest-yield refit increased aromatic molecules by 1.709 points
(paired 95% interval 1.424–1.994) and lost 0.146 points of raw validity.
The more conservative offset increased aromatic molecules by 1.489 points
(1.225–1.754) and lost 0.061 points of validity. The joint offset increased
aromatic yield by 0.488 points and amide yield by 0.427 points. Both refit
offsets entered separate locked confirmations. The second offset was
selected from the screen using a minimum 99.1% validity point estimate.
The joint setting was locked separately for a 25,000-draw confirmation.

## Locked Runpod confirmation

The joint setting increased valid aromatic molecules from 1,178 to 1,305
on 25,000 matched new draws, a gain of 0.508 points (paired 95% interval
0.416–0.600). Total aromatic rings rose from 1,237 to 1,369, molecules
with a heteroaromatic ring from 279 to 330, and amide molecules from
6,482 to 6,579. Raw validity was 24,791/25,000 (99.164%, 95% Wilson
interval 99.043–99.270%), compared with 24,805/25,000 for the control.
It retained the same 7,657 exact identities on 7,765 held-out graphs.
There were 19,577 distinct nonempty scaffolds versus 19,586 for control.

Both aromatic refit offsets were independently tested on the same 50,000
new draws. The frozen control produced 49,605 valid outputs and 2,399
aromatic molecules. At offset 4.0, the refit produced 49,511 valid (99.022%)
and 3,142 aromatic (6.284%). At offset 4.4 it produced 49,528 valid
(99.056%) and 3,033 aromatic (6.066%). The 95% Wilson lower bounds were
98.932% and 98.967%. Both retained the same 7,657 exact reconstructions.
The refits offer more aromatic gain and give weaker evidence for clearing
the validity floor than the joint setting.

## DTU runs

The sealed release and launcher are under
`/work3/s234818/mosaic/vae-compact-motifs-20261207a`. The local artifact
directory is `C:/Users/nikol/mosaic-artifacts/vae-compact-motifs-20261207a`.

| Job | Purpose |
| --- | --- |
| 30626158 | A10 launch, frozen-control parity and gradient preflight |
| 30626164 | Aromatic refit with existing-layer offset controls |
| 30626165 | Joint aromatic and amide update, with amide-only control |
| 30626174 → 30626178 | Conservative calibration of the saved A100 refit |

The two matched A10 jobs use seed 26123906, four CPU cores each, an 8,192-draw
training bank, 350 updates, and an independent 16,384-draw screen. Candidate
offsets include 4.0, 4.4 and 4.6 for the refitted loop scorer. Both jobs use the
same evaluation inputs. Each uses a single held-out confirmation after
selection. A failing screen still saves the paired results and quality metrics.

The conservative job uses the same DTU evaluation draws and loads the
SHA-256-pinned A100 refit. It evaluates offsets 4.4, 4.6, 4.8, 5.0 and 5.2.
Its selection floor is 99.1% raw validity to reserve some headroom on the
smaller screen. The independent 50,000-draw gate remains above 99%.
The initial 45-minute request was still pending with a whole-duration
resource message after both other jobs finished. It was canceled before
launch and submitted again for 25 minutes with the same input and runner.

In the 16,384-draw A10 screen, the frozen compact control produced 16,239
valid, 844 aromatic and 4,142 amide outputs. The independent refit raised
aromatic yield to 1,096 at offset 4.0, with 16,208 valid outputs (98.93%).
Its higher screened offsets also fell below the validity floor. The
aromatic job selected the original loop scorer at offset 3.45, with
16,226 valid and 977 aromatic outputs. The joint job selected offsets
3.45 and 4.2, with 16,224 valid, 977 aromatic and 4,213 amide outputs.
All arms matched 4,045/4,096 exact validation reconstructions. The
selected fixed-offset candidates both passed the locked tests.

| DTU arm, matched 50,000 draws | Valid | Aromatic molecules | Aromatic rings | Heteroaromatic | Amide | Exact / 7,765 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen compact | 49,595 | 2,510 | 2,640 | 623 | 12,637 | 7,657 |
| Aromatic offset 3.45 | 49,555 | 2,859 | 3,023 | 786 | 12,616 | 7,657 |
| Joint offsets 3.45 and 4.2 | 49,547 | 2,858 | 3,022 | 786 | 12,815 | 7,657 |

The joint arm gave 99.094% validity (95% Wilson interval 99.007–99.173%).
Its paired aromatic gain was 0.696 points (0.622–0.770), and amide gain
0.356 points (0.294–0.418). Raw validity moved by −0.096 points and
the exact comparison had zero gains and zero losses. The aromatic-only
candidate achieved 99.110% raw validity and a 99.024% interval lower bound.

Local archive `screens.tgz` has SHA-256
`d5373ba3970f2f622a5a008e57b31597f0d80938bad92c4a4235fe249d227e14`.
`dtu-screens.tgz` has SHA-256
`ded61b7748f454facc8f9139ced6020a3451458642674f164e46c4f62286536b`.
`dtu-confirmations.tgz` has SHA-256
`0a1dbb853a78652cf5f1bd8c014e955ced9c5a25e77079bc6104fc598c2dddd5`.
`joint-confirmation.tgz` has SHA-256
`556b721f3aa4c02cb3f747d8241016e9f65bf2a417c3c62a8fd378a0f6a56b6f`.
`locked-refits.tgz` has SHA-256
`25ec288a6c914d3434df5ae4f9be5e7837e33202646f9ebe8ae3c437ace4d062`.

The A100 pod `uta99tn70fsy9k` was created at 06:56:58 UTC and its deletion
was verified at 07:20:13 UTC on 7 December. At US$2.19/hour the elapsed
compute estimate is US$0.85. The billing API had posted no itemized rows at
the first post-deletion check. The local CPU regression suite passed 11 tests.
