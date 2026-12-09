# 20261207T111404Z-vae-10000-overlay-01

Render the 10,000 available random draws and four reference rows, including
the supplied Hessian seed 17 state 11 SDF readout. Preserve the prior 1,000
draws, JQ1 and the other optimized overlays. Five new draws have no Boltz
affinity because the Boltz conformer generator failed. Plot them in panels
where the scores exist and retain blank affinity cells in the CSV.

Input shards are from the [prior extension](../20261204T113944Z-vae-prior-extra-9000-01/README.md).
The original collector is pending with an invalid dependency following the
five worker failures. This saved-only rendering runs directly on an interactive
CPU from the checkout root. No models are executed.

```bash
env MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-mpl-10000-$$" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u 'results/releases/20261207T111404Z-vae-10000-overlay-01-source/experiments/brd4/vae-prior-vina-contact/scripts/render_prior_overlay.py' 'results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/all-scores.csv' 'results/brd4/vae-prior-vina-contact/20261204T123042Z-vae-hessian-sdf-score-01/hessian-scores.json' '/work3/s235058/mosaic/20261204T113944Z-vae-prior-extra-9000-01' 'results/brd4/vae-prior-vina-contact/20261207T111404Z-vae-10000-overlay-01'
```

The PNG, CSV and missing-affinity IDs are under `results/brd4/vae-prior-vina-contact/20261207T111404Z-vae-10000-overlay-01/`.

## Completion

Rendered directly in interactive allocation 737428.hnode41. The PNG and CSV contain 10,000 random samples and four overlays. Affinity is available for 9,995 random samples. No models were rerun.
