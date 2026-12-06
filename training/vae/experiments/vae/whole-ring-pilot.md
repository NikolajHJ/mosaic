# Whole-ring aromatic supervision

The comparison starts all three arms at the same saved VAE checkpoint, update
634116. The baseline uses the epoch-48 training objective. The two treatments
add the same ring loss at the same weight. The protected treatment also asks
the decoder to preserve the chemistry around the edited site and on a separate
set of valid prior samples. The amide experiment runs separately.

## Training target

Decode a bank of independent prior points with the starting checkpoint. In
each valid, nonaromatic molecule, consider up to three high-scoring existing
five- or six-membered ring perimeters that have a double bond after RDKit
sanitization. Sanitization matters because the raw decoder bond labels can
encode a different bond order from the one RDKit assigns to a nonaromatic
ring. Retain at most one site per molecule and require at least two valid
assignments for that site in the starting bank.

Try all-aromatic labels and cyclic permutations of an alternating
single/double pattern. To qualify, the entire edited graph must sanitize,
remain connected and radical-free, and have an aromatic bond at every mapped
perimeter edge. Each accepted assignment must yield the same canonical
product and preserve every off-perimeter bond type of the original sanitized
graph. The bank contains chemically verified hypothetical edits. Evaluation
uses the unedited output of the trained decoder.

For ring edges (E) and the distinct accepted label vectors (A), minimize

[
-rac{1}{|E|}logsum_{ain A}expleft(sum_{ein E}log p_e(a_e)ight).
]

Each edge uses the decoder's symmetric full bond logits, including the
no-bond class. This is the total probability of the verified assignments
under the decoder's independent edge sampling, conditional on the chosen
atom labels and external graph. Before every replay, recheck atom identities,
charges and incident bond presence and verify the assignments on the current
graph. Ineligible sites contribute zero.

The protected arm adds distillation from the starting checkpoint at temperature
2. Half the protection weight goes to the replay molecules, excluding their
ring edges. The other half goes to independent valid prior anchors. The
distillation loss averages present and absent occupied pairs separately and
includes atom and charge distributions. Both arms use the same site draws.
[Loss implementation](whole_ring.py) · [Replay and paired evaluation](whole_ring_protocol.py)

## DTU job 30391860

One 32 GB V100, eight CPU cores, four hours requested. Each arm gets 256
updates, 240 real molecules and 240 prior points per update. Four thousand
and ninety-six starting draws supply the training bank. Score a separate
bank from 2,048 draws. Every fourth update, sample eight bank sites. Both
treatments use ring weight 0.05. The protected arm adds eight independent
anchors and a protection weight of 3 inside the same 0.05 coefficient.

The primary outcome is the number of distinct valid aromatic molecules in
4,096 fresh categorical draws. Compare sampled validity, argmax validity and
exact reconstruction on 512 held-out graphs against the matched control.
Passing requires positive aromatic gain, no observed drop on these three
quality measures and at most 40% additional time per update after eight
warmup updates. Also report one-time bank preparation separately and
amortized over the 256 updates. Each arm saves one row per latent for
argmax, categorical and mapped-site outcomes in `paired-draws.json`. Compare
validity gains and losses in both directions, their failure categories,
and whether the exact ring was completed on held-out sites.
[Recipe](whole-ring-pilot.json) · [Runner](whole_ring_pilot.py)

## Local cross-check

A separate RTX 4060 pilot uses the same model checkpoint, a matched control
and both treatment arms. It runs 64 updates per arm with 32 real and 32 prior
examples from the local panels. It uses four sites per scheduled update and
four anchors for protection, 1,024 fresh evaluation draws and 256 held-out
reconstructions. The independent site banks contain 18 training and six
held-out molecules. The small mapped-site panel limits interpretation of
completion rates. Local artifacts are under
`mosaic-artifacts/vae-whole-ring-20261126a/local-v2`.

| Arm | Distinct valid aromatics, categorical | Valid categorical / 1,024 | Valid argmax / 1,024 | Exact reconstruction / 256 | Completed mapped sites / 6 | Seconds/update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 19 | 672 | 908 | 234 | 2 | 3.140 |
| Whole ring | 15 | 658 | 896 | 233 | 1 | 3.217 |
| Whole ring with protection | 16 | 697 | 922 | 237 | 1 | 2.697 |

Both treatments failed the primary motif-gain criterion on this seed. The
protected arm gained validity on 77 matched categorical draws and lost it on
52. Four draws acquired a valid aromatic molecule and seven lost one. Of the
64 replay examples attempted per treatment, 52 unprotected and 55 protected
examples still had usable sites. Separate sequential timing varied across
arms. Both measured update times met the local budget. The production-batch
V100 benchmark provides a separate timing and quality check.
