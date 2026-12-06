# Aromatic target refresh and sanitization

Study directory on DTU: `~/dbmol-control/vae-aromatic-specificity-20261129a`. Its controls are the independently trained `fixed` and `refresh` arms in the sibling `vae-motif-refresh-20261128a` directory. Both restore checkpoint 647862, have identical saved draws after 512 updates, and finish at update 649862.

## What changed

Refreshing replaced exhausted training examples with currently eligible ones. In the last 500 updates, the loss supervised 237 edited edges versus 51 for fixed replay. Its summed edit margin increased from 14.42 to 78.02 under the same nominal loss weight. Margin values measure the objective and do not measure gradient norms. The minimal-edit target only requested the raw AROMATIC bond class on selected edges. It verified the product on that particular hard graph, while the atom and bond heads are shared across graphs and bond labels are sampled independently conditional on the latent.

CPU job 30470977 reconstructed both endpoints on the same 1,024 argmax latents. Of 242 draws moving from valid to sanitization failure, 202 raised KekulizeException, 24 raised AtomKekulizeException and 16 raised AtomValenceException. Replacing newly aromatic bonds by their control labels on existing bonds with matching endpoint elements and charges rescued 170/242 without changing atom labels, charges or adjacency. Restricting the same intervention to off-ring edges rescued 25/242. The control may change other labels on those molecules, so the failing cases that remain after this intervention are unresolved. The rollback is a retrospective diagnostic requiring the paired control graph. [Paired replay](refresh_sanitization.py)

## Raw-output remedies under test

DTU CPU array 30470982 evaluated single networks at 0%, 25%, 50%, 75% and 100% of the trained parameter difference from the fixed to the refreshed checkpoint. Each network has a single decoder forward. Its raw outputs are evaluated before any repair. All five share the same 2,048 random latent points, categorical sampling seeds and 512 validation molecules.

| Refreshed parameter fraction | Distinct valid aromatics | Distinct valid amides | Sampled valid | Argmax valid | Exact reconstruction |
|---:|---:|---:|---:|---:|---:|
| 0 | 57 | 120 | 1,403 | 1,855 | 489 |
| 0.25 | 76 | 145 | 1,397 | 1,831 | 489 |
| 0.50 | 97 | 145 | 1,331 | 1,780 | 486 |
| 0.75 | 121 | 147 | 1,182 | 1,658 | 485 |
| 1 | 149 | 133 | 918 | 1,418 | 484 |

The 25% blend was selected on this panel, then compared with the fixed endpoint on a fresh seed with 4,096 random draws and 1,024 reconstruction examples in job 30471039. [Checkpoint interpolation and evaluation](aromatic_blend.py)

On confirmation the fixed and 25% networks gave 111 and 128 distinct valid aromatics, 227 and 232 distinct valid amides, 2,864 and 2,766 valid categorical samples, 3,692 and 3,637 valid argmax graphs, and 969 and 970 exact reconstructions. The sampled validity difference was −2.39 percentage points, beyond the two-point tolerance (paired approximate 95% interval −3.22 to −1.57 points). The raw candidate therefore missed the promotion threshold. [Paired confirmation](aromatic_blend_report.py)

Two independent training interventions use the original frozen-bank objective until update 512 and the same refresh schedule thereafter. The quarter-weight arm (30470989) scales only the positive edit term by 0.25 while keeping aromatic retention and background KL at their previous weights. The whole-pattern arm (30470991) selects the highest-supported **complete** single/double assignment that sanitizes to the same verified aromatic product and preserves the off-ring bond types. It supervises all perimeter logits against that joint assignment and retains the original weight. Neither arm changes the decoder vocabulary. The former tests the increased edit dose. The latter tests whether the way aromaticity is represented in the edit target matters.

Endpoint reports compare both arms against the completed fixed-target job 30460806. They verify the matched starting checkpoint, batch, data cursor, seed and exact common-prefix draws. They retain partial panels from stopped arms, report paired validity/motif transitions, and evaluate success only at update 2,000. The existing parent quality guards apply during training. Relative to the fixed control, the endpoint also requires increased distinct aromatic yield, at most a two-point drop in either validity measure and at most a half-point drop in exact reconstruction. Amide and scaffold counts are reported separately. [Training entry](motif_refresh_pilot.py) · [Verified bond-pattern objective](aromatic_margin.py) · [Endpoint comparison](aromatic_specificity_report.py)

On November 29 the two pending V100 training submissions and their report jobs were canceled before execution. The replacements in `a40/` use the A40 queue and verify one A40 device with 42–49 GiB visible and four allocated CPU cores. The quarter-weight job is 30471260, the whole-pattern job is 30471261, and the same-device fixed-target control is 30471262. Reports 30471263 and 30471264 each depend on their corresponding treatment and the A40 control. The A40 archive SHA-256 is `ba1e7a12bfb3f9ba0055268950dc06b5387d27a44a9d146c96cdc913bce04ab5`.

## Bounded output repair

DTU CPU array 30471036 performs a separate postprocessing experiment on 1,024 new matched latents per arm. Both controls receive the same allowance of up to 32 sanitization attempts per failed graph. It tries changing up to three existing aromatic labels into single or double bonds, prioritizing fewer edits and then higher decoder support. It preserves atom types, charges and topology. Valid raw draws pass through directly. Failed attempts stay in the denominator. Each row preserves the raw and final SMILES, edit count and number of attempts. [Repair experiment](aromatic_label_recovery.py)

Categorical comparisons on these 1,024 draws:

| Model | Raw valid | Raw distinct valid aromatics | Valid after repair | Distinct valid aromatics after repair |
|---|---:|---:|---:|---:|
| Fixed | 702 | 28 | 745 | 31 |
| 50% blend (30471047) | 651 | 38 | 744 | 53 |
| Full refresh | 463 | 67 | 693 | 102 |

The 50% blend plus the same bounded repair was chosen for a second paired, independent 2,048-draw comparison in job 30471055. This evaluates final discrete products. The discrete repair supplies no validation of relaxed-space gradients.

| Independent confirmation, 2,048 draws | Fixed | 50% blend |
|---|---:|---:|
| Raw sampled valid | 1,360 | 1,267 |
| Raw distinct valid sampled aromatics | 66 | 90 |
| Sampled valid after repair | 1,427 | 1,436 |
| Distinct valid sampled aromatics after repair | 78 | 119 |
| Argmax valid after repair | 1,894 | 1,877 |
| Distinct valid argmax aromatics after repair | 93 | 184 |

The sampled validity difference after identical repair was +0.44 percentage points (110 gains and 101 losses, approximate paired 95% interval −0.95 to +1.83 points). Sampled aromatic presence improved by 2.00 points (51 gains, 10 losses, interval +1.26 to +2.74). Argmax validity dropped 0.83 points (interval −1.59 to −0.07). The repair rescued 169 originally invalid categorical draws from the 50% blend. Of those, 140 required one changed label, 28 required two and one required three. The agreement across both evaluation seeds supports this as an output-stage candidate for these particular checkpoints. Training-seed replication and downstream optimization remain open.
