# Selective decoder-based step correction

The frozen-decoder pilot compared four policies on the same proposals. The
unguarded arm applied the proposed displacement. Halving reduced its length
until the largest relaxed probability change was at most 0.10 TV. The
refined ray spent up to three more forward passes searching between the last
safe and unsafe lengths. Jacobian correction allowed a change in direction.
It pushed the candidate away from the current worst affected atom, charge,
or bond probability distribution, using that distribution's gradient with
respect to the latent. It verified the full graph at the resulting point.
It kept the checked ray as the fallback and required at least as much
progress in the original direction. The norm could never exceed the
original proposed displacement.

We express forward progress as the projection of the accepted step onto
the proposed direction divided by the proposed length. A value of one means
the original displacement was preserved in that direction. The probability
budget checks the largest site change, and validity and edit counts use
canonical molecules after hardening. The inputs and gradients came from the
decoder. This replay isolates the effect on each proposed molecular step.

## Initial 649862 replay

The small local panel used 24 randomly seeded latent points at each
radius and 43 previously saved small optimization proposals. The old
proposals were replayed with checkpoint 649862, which differs from their
original decoder. The initial panel ran on two local CPU threads. The
extended runner accepts an independent seed-42 momentum trajectory for a
DTU check.

| Proposals | Above 0.10 TV | Mean forward progress on outliers, halving / refined ray / projection | Valid changed molecules, unguarded / halving / refined ray / projection |
| --- | ---: | --- | --- |
| Historical, L2 ≤ 0.10 | 2 / 43 | 50.0% / 71.9% / 75.3% | 0 / 0 / 0 / 0 |
| Random prior, L2 = 0.10 | 2 / 24 | 50.0% / 84.4% / 99.7% | 2 / 1 / 1 / 1 |
| Random prior, L2 = 0.25 | 14 / 24 | 46.4% / 71.4% / 99.6% | 7 / 4 / 5 / 6 |

All guarded proposals met the 0.10 TV threshold. The largest change at
radius 0.25 was 0.248 before correction and 0.100 after correction. All
four policies kept 22 of the 24 random endpoints valid at both radii
and all 43 historical endpoints valid. Projection used 120 forward trials
at radius 0.25 versus 82 for the refined ray, plus its derivative work.
These are one-step probes. A separate native evaluation would need to
measure whether the change in direction preserves actual score gains and
how often its extra decoder work pays off.

## DTU check on the accepted checkpoint

Interactive job **30428914** used two CPU cores on DTU and completed in
3m 15.5s of numerical wall time. It verified the sealed source, inputs
and checkpoint 647862 on the compute node. The held-out set consisted
of the 149 nonzero recorded proposals of L2 length at most 0.10 from a
different optimization start, seed 42. All replays used checkpoint 647862.

| Set | Proposals above 0.10 TV | Forward progress on outliers, halved / refined / projected | Valid edits, original / halved / refined / projected |
| --- | ---: | --- | --- |
| Held-out historical small steps | 17 / 149 | 48.5% / 72.8% / 88.5% | 16 / 15 / 15 / 15 |
| Random prior at L2 = 0.10 | 4 / 24 | 43.8% / 65.6% / 99.2% | 5 / 4 / 4 / 4 |
| Random prior at L2 = 0.25 | 16 / 24 | 43.0% / 59.3% / 94.7% | 10 / 5 / 6 / 6 |

The held-out replay reduced the maximum change from 0.1895 to 0.1000.
The projected arm accepted 15 corrections and used the checked ray
for the other two outliers. All three guards produced 120 valid
endpoints versus 119 unguarded. Projection incurred 258 trial forwards
plus its gradient work, compared with 218 trial forwards for the
refined ray and 167 for halving. The two previously selected extreme
spikes used the ray fallback. The geometry result on independent
proposals supports the selective correction and leaves native scores
and multi-step search as separate measurements.

[Replay runner](relaxed_step_projection.py)
