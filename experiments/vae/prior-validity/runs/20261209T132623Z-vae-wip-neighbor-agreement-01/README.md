# 20261209T132623Z-vae-wip-neighbor-agreement-01

Repeat [the same-class neighbor analysis](../20261209T132044Z-vae-cosine-neighbor-agreement-01/README.md) using the
whitened inner product of Svendsen et al. (arXiv:2605.30596, Appendix B).
Estimate one sample mean and covariance from all 10,000 unlabeled latent
vectors. Use isotropic shrinkage 0.15 and covariance epsilon 5e-8.
Rank by the dot product after centering and whitening, retaining vector norms.
Exclude the query and keep the original k grid.

Run directly in an allocated DTU HPC CPU shell from the checkout root.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-wip-$$" .venv/bin/python -u 'results/releases/20261209T132623Z-vae-wip-neighbor-agreement-01-source/experiments/vae/prior-validity/scripts/plot_neighbor_agreement.py' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/latent-draws.npz' 'results/vae/prior-validity/20261209T130749Z-vae-prior-knn-cosine-01/summary.json' 'results/vae/prior-validity/20261209T132623Z-vae-wip-neighbor-agreement-01' --similarity wip
```

The PNG, numeric averages and input digests are under `results/vae/prior-validity/20261209T132623Z-vae-wip-neighbor-agreement-01/`.
Preparation used syntax and input identity checks. No experiment ran then.

Started at 2026-12-09T13:27:11Z in interactive CPU allocation 738171.hnode41.

Completed at 2026-12-09T13:27:17Z. Both validity classes are reported for all 14 neighborhood sizes.
