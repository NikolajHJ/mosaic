# Endpoint-anchored interpolation for the relaxed decoder

The preceding 96-update local-consistency pilot increased the worst
probability jump on saved steps. This comparison tests whether the shape of a
steep transition can change while keeping the soft distributions at its
endpoints. It also tests a search-side correction on the frozen checkpoint.

## Decoder training

Start from checkpoint 647862 and freeze the encoder. Draw prior centers and
screen five directions per center. Keep only directions where both outer
endpoints and the center decode to the same valid hard graph in the same
slots. Record probabilities at latent distances -0.28, -0.05, 0.05 and 0.28
along each direction. Prefer a concentrated change near the two interior
points. The training and held-out chord banks use disjoint random seeds.

Both arms give the decoder 64 updates and penalize drift from the frozen
teacher at the outer endpoints and at unrelated prior points. The
interpolation arm matches the interior probabilities to linear targets for
each categorical distribution. These targets preserve the shared hard
labels, including conditional bond labels on occupied pairs. The other arm
penalizes interior travel above the fraction expected from the endpoints.

Endpoint preservation sets a limit on what interpolation can solve. A
straight probability chord can reduce a concentrated peak in the slope.
The total endpoint change can still be too large for an optimizer step.
Measure the largest small-substep change, total endpoint change, retained
endpoint identities, validity, reconstruction, and nearby valid edits.
Use the same evaluation seeds in both arms and the frozen parent.

Two saved optimization panels stay out of training. The first includes
uniformly sampled steps and a separate set of observed jumps. The second
includes every positive step of length at most 0.10 from seed 42. The
historical latents were generated with checkpoint 633116. Decode them again
under 647862 and the two updated decoders. Each panel describes a set of
nearby proposals from shared trajectories.

## Search-side comparison

Apply the same 0.10 probability-change budget to simple halving, refined
backtracking, and a direction correction. The correction removes part of
the motion responsible for the largest probability change and verifies
the new proposal through the decoder. Refined backtracking is its fallback.
Measure forward progress along the original direction, valid endpoints and
edits, and the additional decoder work. This replay uses frozen candidate
latents and geometry. A native scoring run would measure the effect on the
future optimization trajectory. [Projection method and preliminary replay](relaxed-step-projection.md)

[Training runner](relaxed_chord_pilot.py) · [DTU suite launcher](run_relaxed_chord_suite.sh)

## DTU launch

Job **30428966** runs the two decoder training arms and the larger
projection replay sequentially on one V100. It requests two CPU cores
and a 45-minute allocation. The job depends on interactive checkpoint
and backward-pass check **30428953**, which passed both losses and verified
the saved decoder states reload to the same logits. The first pending
GPU submission, 30428910, was replaced after DTU rejected an in-place
dependency change. Inputs, the sealed source and
job receipts are under
`~/dbmol-control/vae-relaxed-chord-20261127a`.

The final decoder-only checkpoints and quality reports are written under
`chord/`. The larger frozen replay writes `projection.json`. These are
research copies made from update 647862.

## Results from November 28

Job 30428966 completed both 64-update arms and the frozen replay. The
training bank contained 36 chords and the held-out chord bank contained 22.

| Fixed evaluation | Frozen parent | Interpolation | Slope penalty |
| --- | ---: | ---: | ---: |
| Worst jump, 149 seed-42 steps | 0.18945 | 0.18974 | 0.19336 |
| Seed-42 steps above 0.10 | 17 | 17 | 18 |
| Worst jump, 46 seed-17 steps | 0.41882 | 0.40585 | 0.41886 |
| Seed-17 steps above 0.10 | 3 | 3 | 3 |
| Concentrated change p95 on held-out chords | 0.01515 | 0.01065 | 0.01606 |
| Largest short jump on held-out chords | 0.08908 | 0.08783 | 0.08925 |
| Same endpoint slot labels / 44 | 44 | 41 | 41 |
| Valid categorical draws / 1,024 | 693 | 693 | 701 |
| Valid argmax decodes / 1,024 | 929 | 931 | 930 |
| Exact reconstructions / 192 | 175 | 173 | 174 |
| Nearby valid edits at radius 0.5 | 160 / 248 | 159 / 248 | 153 / 244 |
| Valid one- or two-label nearby edits | 119 | 116 | 116 |

Nearby-edit denominators count proposals from valid centers under each
decoder. Interpolation reduced the concentration of probability changes on
the fixed chord panel. Its largest independent trajectory jump and count
above threshold remained essentially the same. The slope penalty increased
the number of above-threshold independent steps and reduced nearby valid
edits. Neither of the tested weights yielded a clear improvement on the
sharp steps seen during optimization.

On the larger frozen replay, correction retained 88.5% of forward movement
on the 17 seed-42 outliers, compared with 72.8% for refined backtracking.
Both kept 15 valid edits. On 128 random radius-0.25 proposals, 78 crossed
the probability budget. Correction kept 95.7% of forward movement on
those outliers and yielded 39 valid edits overall, compared with 59.7%
and 36 for refined backtracking and 44 valid edits unguarded. These are
fixed-proposal results. Fresh optimization scores remain open.
