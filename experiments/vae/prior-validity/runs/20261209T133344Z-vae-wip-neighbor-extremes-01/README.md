# 20261209T133344Z-vae-wip-neighbor-extremes-01

Rank the ten draws per validity class farthest from the class-specific
random-neighbor fraction for each k. Reuse the
[whitened inner product and query exclusion](../20261209T132623Z-vae-wip-neighbor-agreement-01/README.md).
Rank by absolute deviation and report its signed value. Break ties by
the zero-based draw ID. Use k = 1,601 for the headline comparison to
match the previously selected cosine neighborhood size.

Run from the checkout root in an allocated DTU HPC CPU shell.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u 'results/releases/20261209T133344Z-vae-wip-neighbor-extremes-01-source/experiments/vae/prior-validity/scripts/rank_neighbor_extremes.py' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/latent-draws.npz' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/validity.jsonl' 'results/vae/prior-validity/20261209T132623Z-vae-wip-neighbor-agreement-01/summary.json' 'results/vae/prior-validity/20261209T133344Z-vae-wip-neighbor-extremes-01'
```

The rankings and input hashes are under `results/vae/prior-validity/20261209T133344Z-vae-wip-neighbor-extremes-01/`. No experiment ran
during preparation.

Started at 2026-12-09T13:34:44Z in interactive CPU allocation 738171.hnode41.

Completed at 2026-12-09T13:34:48Z. The aggregate counts matched the previous analysis. Saved ten draws per class for all 14 neighborhood sizes.
