# 20261209T125457Z-vae-class-fitted-pca-01

Fit one mean and two principal axes on valid draws and a second mean and
two axes on invalid draws. Transform all draws into each PCA space using
the respective fit. Use the original
[10,000 draws and validity labels](../20261209T122058Z-vae-prior-validity-01/README.md).
The plotted percentages refer to variance of the class used for each fit.
Both panels use the same axis limits. No molecule decoding or scoring runs.

Run from the checkout root in an allocated DTU HPC CPU shell.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-class-pca-$$" .venv/bin/python -u 'results/releases/20261209T125457Z-vae-class-fitted-pca-01-source/experiments/vae/prior-validity/scripts/plot_class_fitted_pca.py' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/latent-draws.npz' 'results/vae/prior-validity/20261209T125457Z-vae-class-fitted-pca-01'
```

The figure, 2D coordinates, fitted bases, source and input digests are under
`results/vae/prior-validity/20261209T125457Z-vae-class-fitted-pca-01/`. No experiment ran during preparation.

Started at 2026-12-09T12:55:48Z in interactive CPU allocation 738171.hnode41.

The first attempt exited during NPZ export due to a repeated key. See the [replacement](../20261209T125700Z-vae-class-fitted-pca-02/README.md).
