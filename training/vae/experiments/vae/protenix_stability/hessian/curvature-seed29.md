# Four curvature comparisons from seed 29

Does the Hessian proposal rule change the relaxed BRD4 loss reached after 100 update attempts from the same saved latent? Reuse the [running LR 60 pair](backtracked-rate60.md#three-independent-starts) for damped Newton and SGD. It uses checkpoint 633116, the frozen scalar scorer and the 25 saved occupied slots. The new jobs verify the same seed-29 latent and use fresh full Hessians with 512 central-difference probes at ±0.0025.

Saddle-free Newton divides the negative gradient in the Hessian eigenbasis by the magnitudes of the eigenvalues. It floors those magnitudes using the same absolute and relative floor as the LR 60 damped solver, then scales the proposal by LR 328.47411083182004. [Saddle-free Newton paper](https://proceedings.neurips.cc/paper_files/paper/2014/hash/04192426585542c54b96ba14445be996-Abstract.html)

Trust-region Newton minimizes the original quadratic inside the current latent L2 radius. Its spectral solve finds the multiplier by bisection and handles the hard case by adding a minimum-eigenvalue direction. The solve returns a displacement directly, with unit scale. [Trust-region optimality conditions](https://ora.ox.ac.uk/objects/uuid%3A2920b3ed-d418-4aa2-bcf4-9e091027af8a)

Both variants use the LR 60 worker's clipping guard and radius update with maximum radius 0.5, the same nine trial scales through 1/256, and the measured relaxed loss decrease threshold of 10⁻⁷. A failed ladder retains the latent. Each variant budgets up to 52,202 scorer calls including founder setup.

| Arm | DTU job | GPU profile | Wall limit |
| --- | --- | --- | ---: |
| Damped Newton and SGD | `30466027[3]` | `a40-48gb-v1` | 12 h |
| Saddle-free Newton | `30466380[3]` | `a40-48gb-v1` | 12 h |
| Trust-region Newton | `30466381[3]` | `l40s-48gb-v1` | 9 h |

At 10:34 CET on November 29, 2026, the two new jobs were pending. The control had saved three iterations. Report relaxed loss at equal update counts and record the hardware alongside timing. The trust-region arm uses a different GPU family from the control.

The sealed launcher runs `run_fixed.sh` in `backtracked-multistart` mode with the method as its fifth argument. Its directory is `~/dbmol-control/protenix-vae-curvature-seed29-20261129a/`. The source snapshot and submission receipts are copied to `~/mosaic-artifacts/protenix-vae-curvature-seed29-20261129a/`. The variant records are under `/work3/s234818/mosaic/runs/20261129-vae-curvature-seed29-01/initial-3/`. CPU job `30466382` runs [compare_curvature.py](compare_curvature.py) after all three GPU jobs end and writes `comparison.csv` and `comparison.json` at the run root. The JSON records whether all four arms reached 100 updates.

## Saddle-free continuation to update 200

The original saddle-free job completed 100 updates in about 8.1 hours on an A40. Its last ten attempts all moved the latent, taking the relaxed loss from −0.48606068 to −0.48740095. The additional 100 attempts measure whether this trend persists.

DTU accepted job `30541648[3]` at 11:23 CET on December 2, 2026, with a 12-hour limit on an exclusive A40. The continuation starts at update 101 from the saved latent, accepted-update count and radius of 0.5. It uses the original worker and a new sealed rate plan with the update ceiling raised from 100 to 200. It keeps LR 328.47411083182004, fresh full Hessians, clipping and eight backtracking halvings. The suffix budgets at most 52,202 scorer calls including founder setup.

The control directory is `~/dbmol-control/protenix-vae-saddlefree-continue-20261202a/`. The new trajectory is under `/work3/s234818/mosaic/runs/20261202-vae-saddlefree-continue-01/initial-3/saddle-free/`. The staged prefix is a byte-for-byte copy, and the worker checks the full expected contract before writing update 101. [Continuation in the interactive report](http://127.0.0.1:8798/?run=saddle-free-200&measure=loss#trajectory)
