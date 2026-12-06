# Three versus four aromatic bond edits

DTU study directory `~/dbmol-control/vae-ring-edits-20261130a`. All outputs and checkpoints for this study are independent of production.

## What counts as an edit

One edit relabels an existing single bond as double or vice versa. Each verified aromatic product is counted at its minimum distance over alternative Kekulé assignments. The comparison covers isolated six-membered C/N rings and isolated five-membered heterocycles with neutral C/N/O/S ring atoms. The enumerator preserves topology, formal charges, element identities and off-ring bond orders. It rejects exocyclic multiple bonds, radicals and products that fail SMILES round-trip. Implicit hydrogen counts may change. Fused systems and rings in molecules that are already aromatic are outside this study.

For example, the two Kekulé assignments on a six-carbon cycle have complementary single/double bonds. Four differences against one assignment imply two against the other. In contrast, the five-membered neutral imine `N1=CC=CC1` requires four differences to make the verified pyrrole product with the same heavy-atom graph. Regression tests cover both cases and check the direction of the training gradient on the altered bonds.

## Same-draw evaluation

[The evaluator](ring_edit_study.py) runs each categorical draw through both edit budgets, deterministically choosing the lowest-cost verified product and resolving ties by canonical SMILES. Existing valid aromatic products pass through. Other molecules fall back to their original output on failure, and invalid draws stay in the denominator. Each compressed row records all the admissible products as well as both selected outputs. Equal binary validity here is a property of fallback. Raw decoder validity during training is measured independently.

The archived panel uses the same 16,384 latent draws at each checkpoint. Three disjoint fresh seeds add 8,192 categorical draws each at the fixed endpoint. DTU array 30482962 runs at most three shards simultaneously. The earlier array 30482957 exited in argument parsing before any outputs were produced. Its wrapper contained a literal plus sign, which was removed for the verified replacement.

| Updates from 647862, fixed-target trajectory | Valid raw draws | Distinct raw aromatics | After up to three edits | After up to four edits |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 10,907 | 476 | 1,248 | 1,248 |
| 512 | 10,759 | 485 | 1,364 | 1,364 |
| 2,000 | 11,220 | 440 | 1,233 | 1,233 |

The [independent confirmation](ring_edit_confirmation.py), DTU job 30483163, verified the output pairs for all 24,576 fresh draws. The three seeds produced 229, 223 and 238 distinct raw aromatics; both budgets produced 633, 662 and 640 respectively. After deduplication across seeds there were **690 raw versus 1,935 aromatic products at either budget**, with exactly 16,856 valid draws under each policy. Every budget-three output matched its budget-four counterpart. No fresh draw had even an unselected product with minimum cost four in the enumerated ring classes.

## Bounded training experiment

[The miner](ring_edit_bank.py) used a separate seed to decode 8,192 argmax training points from the SHA-256-pinned checkpoint at update 647862. Job 30483026 stored one target per eligible latent, with its minimum cost and slot mapping. It found 168 two-edit sites, 393 three-edit sites and one four-edit site. A sorted-key SHA-256 fingerprint covers the full ordered list of latent indices, costs, labels, and products. Each arm draws the same replay indices. When an index selects the four-edit site, the lower-cap arm substitutes one eligible site, preferring a three-edit site of the same ring size. The training metrics record four-edit draws and successful verification separately.

The first dispatch callbacks (30483054 and 30483270) exited without creating job receipts. After checking LSF, the [dispatcher](submit_ring_edit_training.py) was invoked directly with the tested matched-replay archive. DTU confirmed the three-edit job **30483764**, the four-edit job **30483766** and the [dependent training report](ring_edit_training_report.py) **30483767**.

[The training module](ring_edit_training.py) revalidates the targets on the allocated device and on the current hard graph before applying a whole-ring margin. It retains positive aromatic references and the existing background KL protection, using a quarter-strength positive edit term. It requests one A40 per arm for up to seven hours and stops at 3,072 updates or a pre-existing quality limit. Panels at 0, 128, 512, 1,000, 2,000 and 3,072 measure **raw** sampled and argmax validity, distinct valid aromatics, amides, scaffolds and exact reconstruction. The parent-relative stop limits are two percentage points for sampled and argmax validity and half a point for exact reconstruction. These are stop limits, not evidence of zero validity loss.

The molecule-level fallback experiment and the raw training experiment answer different questions. A shared bank establishes equivalence of the two caps on that bank. A single training trajectory measures change since its parent and cannot isolate the effect of the whole-ring objective from ordinary continued training.

## December 1 storage recovery

The original two edit-budget jobs exited before writing a launch receipt or training panel. The A40 fixed control reached logged update 649860, then left an incomplete 46,039,040-byte temporary checkpoint for 649862. Its last committed checkpoint and evaluated panel were at 648862. DTU reported 30.00 GB used of a 30.00 GB home quota. The incomplete write supports a storage failure for the control. There is no saved application traceback for either edit-budget job.

The incomplete file was checksum-verified on scratch and its original path preserved as a symlink. Recovery outputs, LSF logs and launch receipts live in `/work3/s234818/latentmol/ring-recovery-20261201a`. Compute-node check **30500836** verified all three archive and parent identities and wrote, flushed and renamed a 64 MiB checkpoint-sized file. The matched three-edit and four-edit retries are **30500857** and **30500859**. The fixed control retries from the original common parent as **30500860**. The dependent reports are **30500861–30500863**. The originals had exited before the retries were submitted.
