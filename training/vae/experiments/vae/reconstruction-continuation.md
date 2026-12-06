# Large-molecule bond supervision continuation

This comparison starts from the validated `motifs-degree` decoder.
The encoder, recurrent decoder, motif refinement, degree layer and
bonded-category order stay frozen. Each training arm starts from
the existing final NO_BOND row. Its learned change is applied at
the final output, with the existing decoded-size gate. Both arms
receive the same minibatches, optimizer, rare-edge-weighted bond
cross-entropy and replay penalty. The focused arm also penalizes
the eight largest margin violations per graph in each direction,
for absent and present edges separately.

The fit uses 6,144 training inputs from each of the 31–40 and
41–50 heavy-atom bins. Fixed targets are aligned once to the
shared frozen parent. Generator replay includes standard normal
latents and posterior draws around training molecules. The parent
is also evaluated with zero training updates as a reference.

The [runner](reconstruction_continuation.py) saves all hard
outcomes and compares one-pass stereo-free exact reconstructions,
native argmax validity, aromatic ring counts and functional-group
coverage. Reconstruction groups use the target atom count.
Generation groups use the decoded occupied count. It measures
50,000 matched standard Gaussian draws and separate posterior
panels anchored at held-out 31–40 and 41–50 atom inputs. Functional
group counts use all attempted draws as the denominator, and
the results also retain the valid and readable denominators.

The two arms each receive 2,500 updates. The checkpoint stores
the original NO_BOND row and each fitted row. This is a late
readout continuation of a frozen VAE. It does not update the
encoder or jointly retrain the full decoder.

DTU job **30618953** requests one A10, four CPU cores and a
two-hour limit. The source bundle SHA-256 is
`2f374b253edde5142d1a7cd8f3a874605ce6e6cafb96edcfca11ccfd43ba30c3`.

## Held-out reconstruction

| Heavy atoms | Inputs | Parent exact | Control exact | Focused exact | Parent valid | Control valid | Focused valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11–20 | 1,600 | 1,549 | 1,549 | 1,549 | 1,576 | 1,576 | 1,576 |
| 21–30 | 4,000 | 3,769 | 3,768 | 3,770 | 3,874 | 3,874 | 3,875 |
| 31–40 | 4,000 | 2,928 | 2,559 | 2,920 | 3,549 | 3,037 | 3,525 |
| 41–50 | 1,600 | 535 | 336 | 546 | 984 | 586 | 956 |
| All | 11,200 | 8,781 | 8,212 | 8,785 | 9,983 | 9,073 | 9,932 |

The focused arm improved on the cross-entropy control by 573 exact
graphs, a paired gain of 5.12 percentage points [4.64, 5.59].
Compared with the frozen parent, it gained 141 exact identities
and lost 137, for +0.036 points [−0.256, +0.328]. The improvement
over the training control does not translate to a clear gain over
the current checkpoint. In the 41–50 bin, the focused arm gained
53 exact identities and lost 42 versus the parent, +0.69 points
[−0.51, +1.88].

The following are counts across all reconstruction attempts in
each large size bin. A molecule can contribute more than one
aromatic ring and can match more than one group.

| Target atoms | Arm | Aromatic molecules | Aromatic rings | Amide | Urea | Sulfonamide | Ester | Ether | Nitrile | Heteroaromatic |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 31–40 | Parent | 3,374 | 10,701 | 2,303 | 278 | 500 | 468 | 1,885 | 230 | 2,543 |
| 31–40 | Control | 2,904 | 9,221 | 1,971 | 223 | 452 | 376 | 1,653 | 192 | 2,183 |
| 31–40 | Focused | 3,352 | 10,629 | 2,280 | 273 | 500 | 468 | 1,877 | 235 | 2,520 |
| 41–50 | Parent | 937 | 3,264 | 720 | 95 | 176 | 273 | 571 | 64 | 665 |
| 41–50 | Control | 573 | 2,075 | 445 | 68 | 121 | 127 | 341 | 33 | 412 |
| 41–50 | Focused | 922 | 3,229 | 709 | 98 | 179 | 245 | 539 | 65 | 651 |

## Random and posterior draws

| Sampling panel | Draws | Parent valid | Control valid | Focused valid | Parent aromatic | Control aromatic | Focused aromatic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard Gaussian | 50,000 | 49,619 | 49,622 | 49,620 | 2,411 | 2,411 | 2,411 |
| Posterior around 31–40-atom inputs | 1,024 | 830 | 691 | 825 | 802 | 674 | 796 |
| Posterior around 41–50-atom inputs | 1,024 | 508 | 242 | 489 | 478 | 241 | 463 |

The standard Gaussian panel had only five outputs with more than
30 occupied atoms in each arm. The focused arm's validity there was
99.240% over all 50,000 draws, with a 95% Wilson interval of
99.160–99.312%. Amide counts were 12,686, 12,687 and 12,687
for parent, control and focused, respectively. Around the largest
held-out encodings, the focused arm produced fewer valid and
aromatic outputs than the parent. The size-stratified posterior
panels provide a more direct generation check at 31–50 atoms.

Job 30618953 finished in about 14 minutes. The verified raw archive
is `results-30618953.tar`, SHA-256
`197a040a76b77c4444aa58d5a3c342fa8147c24b991b1d0d4adf9270f63b92eb`.
The post-run motif recount uses the same amide definition as
the reconstruction panel and requires ring bonds in cyclic urea.
