# 20261209T125700Z-vae-class-fitted-pca-02

Retry the [prior PCA rendering](../20261209T125457Z-vae-class-fitted-pca-01/README.md) with a distinct array
name for the validity mask. The first attempt rendered the figure and failed
while exporting coordinates. The new attempt uses the same inputs and fits.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-class-pca-$$" .venv/bin/python -u 'results/releases/20261209T125700Z-vae-class-fitted-pca-02-source/experiments/vae/prior-validity/scripts/plot_class_fitted_pca.py' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/latent-draws.npz' 'results/vae/prior-validity/20261209T125700Z-vae-class-fitted-pca-02'
```

The figure and coordinates are under `results/vae/prior-validity/20261209T125700Z-vae-class-fitted-pca-02/`.

Completed at 2026-12-09T12:56:21Z in 738171.hnode41. Both panels contain all 10,000 saved draws.
