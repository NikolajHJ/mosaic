# Shared bond-to-bond message passing

Submitted on 5 December 2026 as DTU job **30599035** using one 32 GiB
V100, four CPU cores and an eight-hour limit. Production weights and
earlier comparisons are untouched. The job has no scheduler dependencies.

## Protocol

The [runner](line_bond_study.py) loads the frozen coordinated control at
update 650422. The original decoder is the no-training baseline.
Both additional [heads](../../src/latentmol/models/line_bond.py) start
from the same weights and an exactly zero correction. One uses a single
pass. The other repeats the same module twice, carrying hidden pair
states and recomputing probabilities. Both have the same parameter count
and maximum cumulative logit shift of four. The two-pass arm takes
half-size residual updates. The experiment matches updates and examples,
but the second pass requires extra computation.

Each prospective pair attends through each of its endpoints to the other
incident pairs. Four heads use the predicted elements, charges, bond
probabilities and summed competing probabilities by type. The sending
weight depends on occupancy and bond existence, with a zero-valued null
sender. Receiver gating depends only on occupancy. Both orientations
are combined and symmetrized. Atom and charge logits are unchanged.

The [training bank](frozen_correction.py) uses 96,000 Gaussian draws.
Keep verified complete bond-only repairs and the first 16,384 valid
graphs. Count unresolved failures. Each of 3,000 updates gives the two
heads the identical minibatch of eight repaired and 24 valid graphs.
Use the existing [repair and preservation margins](../../src/latentmol/models/bond_attention_correction.py),
independent AdamW states, learning rate 0.001, decay 0.0001 and gradient
norm cap 1. The frozen encoder and base decoder receive no updates.

## Evaluation

Seeds 26120661 through 26120665 govern bank, initialization, batch
indices, monitoring and final evaluation respectively. Monitor on
4,096 matched points at baseline and after 500, 1,500 and 3,000 updates.
Use the fixed final step for both heads regardless of monitoring results.

All three models decode the same 50,000 fresh Gaussian points with one
raw argmax and no repair, filtering or retries. Compare each head with
the control and the two heads directly. Count invalid-to-valid fixes,
valid-to-invalid regressions and their first failure types. Valid aromatic
yield includes all attempts in its denominator. Also record amides,
distinct scaffolds, size bins and exact and valid reconstruction on
2,048 validation rows. Wilson and paired intervals describe sampling
uncertainty conditional on one training seed.

## Files and validation

Work3 study directory is `/work3/s234818/mosaic/line-bond-20261205a`.
The [submitter](submit_line_bond.py) records the job command in
`matched.submission.json`. Read `matched/comparison.json` for the final
results, `matched/coverage.json` for the bank, and each panel's
`draws.json` and `summary.json` for intermediate outcomes. Reuse the
saved heads by constructing LineBondHead with the saved pass count,
loading the saved state and appending it to the verified frozen decoder.

Source SHA-256 is `c028fb680e3cf394419b763c6575105dfc8e752470148c2b59886902984f8a9b`.
The archive is also under `~/mosaic-artifacts/line-bond-20261205a`.
All 29 targeted CPU tests passed from the release, including the
[new message tests](../../tests/training/test_line_bond.py).
GPU performance was unverified at submission.

On 6 December the scheduler recorded exit 1 after 105 seconds. The
output directory was empty. Storage pressure was observed, but the
logs contain no definitive cause. After verified storage cleanup the
same release and control were resubmitted as **30612046**. Use
`matched-r1/comparison.json` and `matched-r1.launch.json` for this attempt.
