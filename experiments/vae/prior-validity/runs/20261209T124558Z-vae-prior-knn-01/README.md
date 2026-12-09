# 20261209T124558Z-vae-prior-knn-01

Classify graph validity from Euclidean neighbors in the original 256-dimensional
latents. Use uniform votes. Choose k by mean AUROC across five stratified
training folds. Select the classification threshold by out-of-fold balanced
accuracy. The final evaluation reuses the 2,000 test draws from the
[prior validity run](../20261209T122058Z-vae-prior-validity-01/README.md). Use seed 17.

Run from the checkout root inside an allocated DTU HPC CPU shell.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-knn-$$" .venv/bin/python -u 'results/releases/20261209T124558Z-vae-prior-knn-01-source/experiments/vae/prior-validity/scripts/knn_prior_validity.py' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/latent-draws.npz' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/held-out-predictions.npz' 'results/vae/prior-validity/20261209T124558Z-vae-prior-knn-01'
```

Source hashes, the k-selection plot, metrics and test predictions are under
`results/vae/prior-validity/20261209T124558Z-vae-prior-knn-01/`. Preparation checked the driver syntax. No model ran then.

Started at 2026-12-09T12:47:37Z in interactive CPU allocation 738171.hnode41 on n-62-30-5.

## Outcome

Verified at 2026-12-09T12:48:33Z. Training CV selected k = 2,401 with mean AUROC 0.690. On 2,000 held-out draws the classifier reached AUROC 0.699 and balanced accuracy 0.649.
