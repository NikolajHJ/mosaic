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
