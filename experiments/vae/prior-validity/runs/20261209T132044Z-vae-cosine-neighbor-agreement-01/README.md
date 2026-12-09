# 20261209T132044Z-vae-cosine-neighbor-agreement-01

Use all 10,000 saved draws as queries and neighbor candidates. Exclude the
query itself. Rank by cosine similarity on the full latent vectors and
reuse the k grid from the [cosine k-NN run](../20261209T130749Z-vae-prior-knn-cosine-01/README.md).
Count same-class neighbors per draw and average within each class.
The random reference is k times the same-class fraction among the other
9,999 draws. The lower panels report the same counts as fractions.

Run from the checkout root in an allocated DTU HPC CPU shell.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-agreement-$$" .venv/bin/python -u 'results/releases/20261209T132044Z-vae-cosine-neighbor-agreement-01-source/experiments/vae/prior-validity/scripts/plot_neighbor_agreement.py' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/latent-draws.npz' 'results/vae/prior-validity/20261209T130749Z-vae-prior-knn-cosine-01/summary.json' 'results/vae/prior-validity/20261209T132044Z-vae-cosine-neighbor-agreement-01'
```

The PNG, numeric summary and input hashes are under `results/vae/prior-validity/20261209T132044Z-vae-cosine-neighbor-agreement-01/`.
Preparation used syntax and input identity checks. No experiment ran then.

Started at 2026-12-09T13:21:47Z in interactive CPU allocation 738171.hnode41.

Verified complete at 2026-12-09T13:21:52Z. The figure reports both classes across all 14 neighborhood sizes.
