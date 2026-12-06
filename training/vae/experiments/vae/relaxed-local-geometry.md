# Relaxed decoder changes at small latent distances

## Frozen decoder

The analysis used the saved 633116 optimization checkpoint and the later
649862 training endpoint. The latter was kept as a research checkpoint
after the aromatic continuation's final motif counts fell below its starting
panel. This study did not change the production training job.

The audited distance is the L2 length of the whole 256-dimensional latent
step. At temperature 1, the graph metric takes the largest per-site total
variation distance across atom labels, occupancy-weighted charges and
occupancy-gated bond labels. A charge or bond on an almost absent atom is
downweighted through occupancy. Soft measurements use the unrounded
probabilities. The hard graph and RDKit validity provide independent checks.

At checkpoint 649862, the audit used 96 prior draws and the encoder means of
96 held-out molecules. Each center received six unit directions and a
series of fixed step lengths. The table gives the 95th percentile and the
largest per-site probability change among the 576 steps per row and cohort.

| Latent step L2 | Prior p95 | Prior maximum | Encoded p95 | Encoded maximum |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0.012 | 0.025 | 0.0014 | 0.011 |
| 0.05 | 0.060 | 0.130 | 0.0071 | 0.056 |
| 0.10 | 0.126 | 0.312 | 0.014 | 0.118 |
| 0.25 | 0.340 | 0.696 | 0.038 | 0.297 |

The saved low-rate optimization transition 236 to 237 had latent length
0.04279. The hard graph stayed identical. Presence probability for edge
10–15 changed from 0.73239 to 0.91908. Both atoms were already occupied with
probability above 0.9999. The exact decomposition assigns about 0.18668 TV
to the conditional bond distribution and 0.000007 to its occupancy gate.
The largest prior probe at checkpoint 649862 also held its valid hard graph
constant. A step of length 0.05 changed the presence of edge 6–7 from
0.72742 to 0.59754 with both endpoint occupancies stable.

In the traced examples, holding the bond-attention residual at its starting
value changed the response little. Holding the extra refinement residual
could damp a given edge and sometimes increased the response of a different
example. The early refinement can amplify one edge and suppress others.
These are perturbations of the local forward computation with the starting
graph preserved. The evidence does not isolate a universally unstable block.

The saved step's conditional bond-presence log odds rose from 1.01 to 2.43.
The curve resolved smoothly over 60 finer intervals. Varying only the pair
state entering the bond head raised probability to 0.925. Varying only the
node context lowered it to 0.707. In the newer prior example, changing the
node context accounted for more of the bond response. This indicates that
different decoder paths can drive a steep response at different points.

A separate before/after comparison used 48 new prior draws, including 45
valid at both checkpoints, plus 48 encoded holdouts. At radius 0.05 the
95th percentile on the shared valid prior centers was 0.0564 before the
aromatic continuation and 0.0565 after it. The corresponding encoded
values were 0.0042 and 0.0046. The prior sensitivity is present among valid
decodes and was already present before the aromatic objective.

## Inference pilot

Replay 43 uniformly selected saved optimization transitions of length at
most 0.10. Use the original checkpoint and again use the later checkpoint at
the same historical latent coordinates. Halve a candidate step until no
atom, occupied charge or bond distribution moves by more than 0.10 TV.
The original checkpoint shortened 1/43 candidates and reduced the maximum
change from 0.244 to 0.073. It retained 98.3% of proposed step length on
average across the 43 candidates. At checkpoint 649862 it shortened 2/43,
lowered the maximum from 0.213 to 0.098, and retained 97.7% of proposed
length on average. All candidates remained nonzero. This pilot measures
decoder-side screening on fixed proposals using no additional protein
scorer calls. It leaves the effect of accepting the new steps on future
scores and search coverage open.

Increasing output temperature to 1.3 or 1.6 lowered the worst measured change
on the same 43 saved steps to 0.193 or 0.158. One transition still exceeded
0.10 at each temperature. On 384 fixed random latents at the later checkpoint,
categorical validity was 271/384 at temperature 1, 236/384 at 1.3, and 183/384
at 1.6. These are separate decoder-side checks of step sensitivity and
sampling, using the historical and later weights respectively.

The separate native Protenix optimizer experiment used a stricter cap of
0.05 on atom TV and bond presence. That cap shortened all 249 proposals
in both seeds. The largest uphill contact changes fell from 0.073 and
0.210 for fixed SGD to 0.00105 and 0.00019. The number of distinct valid
edits fell from 98 and 55 to 4 and 1 at the same native-score budget.
This supports screening exceptional small steps with a looser cap. Native
results for that selective policy are still an open measurement.

## Local training pilot

The pilot restores checkpoint 649862 and its optimizer state. Control and
treatment use the same reduced training configuration with a batch of 16
real and 16 random molecules, microbatches of 8, and matched data and noise
streams. The treatment selects up to four valid prior centers every second
update and evaluates two neighboring points per center at radius 0.15.
It compares soft predictions with the detached center in evaluation mode
and penalizes the squared excess above 0.035 TV among the four largest
changes in each output channel. The auxiliary gradient has weight 0.12 and
is capped at 15% of the base gradient norm before ordinary clipping.

The fixed evaluation includes prior and encoded perturbation panels,
earlier optimization intervals, 1,024 categorical draws, and 192 held-out
reconstructions. It also counts valid nearby changes confined to one or two
slot-label edits at a larger radius of 0.5.

Both arms completed 96 updates. The consistency gradient ran on 48 updates.
Its median norm was 0.64% of the base gradient and its maximum was 8.35%.

| Fixed evaluation | Matched control | Local consistency |
| --- | ---: | ---: |
| Worst change on 43 saved steps | 0.21310 | 0.24637 |
| Saved steps above 0.10 TV | 1 | 1 |
| Worst prior change at radius 0.05 | 0.08594 | 0.10942 |
| Valid categorical draws / 1,024 | 657 | 660 |
| Valid argmax decodes / 1,024 | 910 | 893 |
| Exact reconstructions / 192 | 174 | 174 |
| All valid changes at radius 0.5 | 147 / 240 | 134 / 236 |
| Valid one- or two-label changes at radius 0.5 | 105 / 240 | 103 / 236 |

Nearby-edit denominators count proposals from valid centers for each arm.
This single-seed trial found larger worst-case responses, similar sampled
validity and exact reconstruction, lower argmax validity and fewer valid
changes overall. Both arms had lower validity than the starting checkpoint,
which produced 703 valid categorical and 929 valid argmax draws.

[Frozen decoder analysis](relaxed_local_geometry.py) ·
[Training pilot](relaxed_consistency_pilot.py)

## Targeted consistency pilot

An isolated decoder-only pilot probes four directions around each valid
training center at radius 0.15. It selects the largest response and trains
on both sides of that direction. The checkpoint acts as the frozen teacher
at the center. Extra center examples and a 4:1 anchor-to-neighbor weight
protect the starting distributions. The pilot uses 48 AdamW updates, with
the encoder frozen, and the same evaluation as the local training pilot.
The frozen parent is the reference for the isolated update. [Targeted pilot](relaxed_neighbor_distillation.py)

| Fixed evaluation | Frozen parent | After targeted distillation |
| --- | ---: | ---: |
| Prior p95 change at radius 0.05 | 0.06165 | 0.05829 |
| Prior p95 change at radius 0.15 | 0.17999 | 0.17838 |
| Worst change on 43 saved steps | 0.21263 | 0.20673 |
| Saved steps above 0.10 | 2 | 2 |
| Valid categorical draws / 1,024 | 703 | 705 |
| Exact reconstructions / 192 | 175 | 175 |
| Valid one- or two-label neighborhood edits | 121 | 120 |

The gain was small on the held-out panel. One of the 256 radius-0.05
prior probes exceeded 0.10 after distillation and zero did before. The
observed validity and reconstruction counts held steady. The new loss
has yet to demonstrate a reliable reduction in the sharpest responses.
