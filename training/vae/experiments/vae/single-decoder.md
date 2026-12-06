# Single-decoder validity study, 2026-12-04

The primary outcome is the fraction of fresh Gaussian latents whose first
argmax graph passes the native checks. All attempts count. The endpoint is
one decoder, one forward pass and no graph edits at evaluation. Track exact
reconstruction, diversity, size and valid motif yield alongside validity.

## Evidence

The [independent confirmation](bridge-confirmation.md) used 50,000 matched
latents. These counts use the first failure reported by the native checker.

| Frozen model | Valid | Valence | Disconnected | Aromatic failures | Valid aromatic | Valid amide |
|---|---:|---:|---:|---:|---:|---:|
| Control | 47,892 | 315 | 1,367 | 426 | 950 | 4,288 |
| Wide 64 | 47,941 | 1,060 | 596 | 403 | 521 | 4,021 |

The paired validity difference was +0.098 percentage points for wide 64
(approximate 95% interval −0.125 to +0.321). The separate
[teacher audit](audit_prior_teacher.py) replayed all 665 failures across the
two original 8,192-draw panels. The control had 218/228 disconnections
reparable by one edge. Wide 64 had excess neighbors in 146/158 valence
failures. Median repair logit gaps were 0.28 for control disconnections and
0.13 for wide-64 valence errors. Targets are bounded search results.

The epoch-46 conditional teacher labels occupied slot pairs on graphs it
considers valid. In the control it favored the original absent edge on
35/59 supervised bridge edits. In wide 64 it disagreed with 96/117 proposed
aromatic edits where eligible. Different valid targets can exist. The audit
measures label disagreement on frozen outputs. Training-mode logits and
parameter gradients can differ.

## Runs

DTU work directory `/work3/s234818/mosaic/single-decoder-20261204a`.
Source SHA-256 `0ca81848b4840fee2bb5d4813a175f03d6c2364c6822368700ee6777b2ff1317`.

| Job | Change |
|---|---|
| 30580966 | Train a new bond readout on the frozen control |
| 30580967 | Train a separate readout on frozen wide 64 |
| 30580968 | Conditional teacher weight 1 → 0 |
| 30580969 | Conditional teacher weight 1 → 0.25 |
| 30580970 | Approximate valence projection weight 0.375 → 0 |
| 30580971 | Verified joint repair margin weight 0.1 → 0.025 |

The four loss ablations share the parent, optimizer state, streams, 1,500
updates, occupancy weight and evaluation panels of control job 30580788.
Each also evaluates the same 50,000 Gaussian latents as the bridge holdout
(seed 26120441). Compare each ablation against control0.

The [readout](../../src/latentmol/models/bond_context.py) adds 4,901
parameters to one decoder. Features include soft incident bond counts,
element and charge probabilities, two-step paths and effective resistance
with and without the edge. The graph Laplacian uses a 0.02 diagonal shift.
The symmetric MLP starts at zero and supplies a bounded additive logit
shift. All features are computed inside the differentiable forward pass.

The [runner](single_decoder.py) trains only this layer for 2,500 steps using
64 random draws per step, AdamW at 0.001 and weight decay 0.0001. Only
training uses search. It enforces a 0.5 margin on verified edits and
protects other edges up to their original margin capped at 0.25. Unresolved
failures are counted and skipped. The readout has its own ablation against
its exact frozen parent on 50,000 fresh matched draws (seed 26120462).
The readout experiments and full decoder continuations use different
training budgets and objectives.

To restore a trained readout, authenticate the parent receipt saved in the
head checkpoint, load the parent model and initialize BondContext with its
spec. Load the saved head state and set model.decoder to
`torch.nn.Sequential(model.decoder, head)` on the same device in eval
mode. The encoder and all original decoder weights are frozen.

Each new arm starts with one training seed. Replication and an independent
panel are needed after selecting a winner. The confirmation threshold is a
single-checkpoint Wilson 95% lower bound above 99%.

## First results, 2026-12-05

All six jobs exited successfully. Counts on the matched fresh 8,192 draws
include the same-seed continued control. Its larger panel is pending.

| Arm | Valid / 8,192 | Valid aromatic / 8,192 | Valid / 50,000 |
|---|---:|---:|---:|
| Continued control | 7,632 | 228 | Pending |
| Projection off | 7,822 | 145 | 47,612 |
| Margin low | 7,721 | 248 | 46,889 |
| Teacher low | 7,407 | 472 | 44,671 |
| Teacher off | 6,735 | 367 | 41,052 |

On the separate matched 50,000-draw readout panel, the control readout
gained 23 valid graphs and lost 22 (47,860 to 47,861). The wide64 readout
gained 10 and lost 15 (47,915 to 47,910). Neither showed a meaningful
validity gain. The teacher ablations lowered validity despite the
label-level conflicts in the audit.

## Where the validity gains went

Pair each row of `motif-panel/draws-0.json` with the same row of
`draws-1500.json` in each run. Count non-null argmax SMILES as valid.
All arms started with 385 invalid and 7,807 valid draws on this fixed
panel. A gain or loss measures validity at one latent coordinate. The
decoded molecule itself can change between checkpoints.

| Run | Invalid to valid | Valid to invalid | Net |
|---|---:|---:|---:|
| Control 0 | 248 | 444 | −196 |
| Control 1 | 277 | 381 | −104 |
| Control 2 | 238 | 395 | −157 |
| Weak bridge 0 | 255 | 612 | −357 |
| Weak bridge 1 | 261 | 766 | −505 |
| Projection off | 291 | 289 | +2 |
| Margin low | 242 | 405 | −163 |
| Teacher low | 254 | 737 | −483 |
| Teacher off | 240 | 1,289 | −1,049 |

Including checkpoints 256, 512 and 1,000, 364 initially invalid control-0
latents decoded validly at least once. Of those, 116 were invalid again
at 1,500. The training log records 1,220 verified targets for 1,225
invalid graphs in the 16-row joint-repair subsets. There were 675 updates
without a failure and 520 with exactly one. The other training objectives
also ran during these updates. Evaluation latents are excluded from
training and future replay banks.
