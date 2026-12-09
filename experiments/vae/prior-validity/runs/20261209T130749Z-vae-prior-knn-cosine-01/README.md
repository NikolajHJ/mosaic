# 20261209T130749Z-vae-prior-knn-cosine-01

Repeat [the original k-nearest-neighbor analysis](../20261209T124558Z-vae-prior-knn-01/README.md)
using cosine distance, one minus cosine similarity. Keep the saved latents,
uniform votes, k grid, folds, threshold rule and test split. Run directly on
an allocated DTU HPC CPU from the checkout root.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-knn-cosine-$$" .venv/bin/python -u 'results/releases/20261209T130749Z-vae-prior-knn-cosine-01-source/experiments/vae/prior-validity/scripts/knn_prior_validity.py' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/latent-draws.npz' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/held-out-predictions.npz' 'results/vae/prior-validity/20261209T130749Z-vae-prior-knn-cosine-01' --metric cosine
```

Metrics, predictions, plot and digests are under `results/vae/prior-validity/20261209T130749Z-vae-prior-knn-cosine-01/`.
Preparation checked syntax and saved input identities. No experiment ran then.

Started at 2026-12-09T13:08:28Z in interactive CPU allocation 738171.hnode41.

## Outcome

Verified at 2026-12-09T13:09:16Z. Training CV selected k = 1,601 with mean AUROC 0.700. Held-out AUROC was 0.693 and balanced accuracy was 0.644.
