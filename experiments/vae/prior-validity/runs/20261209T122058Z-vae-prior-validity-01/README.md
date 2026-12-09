# 20261209T122058Z-vae-prior-validity-01

Run from the DTU HPC checkout root inside an allocated interactive CPU.
Use seed 2026120901 for the prior draws and seed 17 for analysis.
The PCA invalid-rate map shows bins with at least 25 observations.
The classifiers use a stratified 80/20 split and training-only scaling.
Both model sizes were fixed before testing.

```bash
env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src' MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-prior-validity-$$" .venv/bin/python -u 'results/releases/20261209T122058Z-vae-prior-validity-01-source/experiments/vae/prior-validity/scripts/compare_prior_validity.py' 'results/releases/20261202T133926Z-vae-vina-contact-01-source/models/dbmol-vae/epoch45-runtime.pt' 'results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01'
```

Source and input digests, results and execution log are under `results/vae/prior-validity/20261209T122058Z-vae-prior-validity-01/`.
Preparation used syntax and input identity checks. No experiment ran then.

Started at 2026-12-09T12:22:32Z in interactive CPU allocation 738171.hnode41 on n-62-30-5.

## Outcome

Verified complete at 2026-12-09T12:37:33Z. All 10,000 draws were logged. RDKit sanitized 3,257 graphs, of which 3,002 were connected. Shared PCA explains approximately 1.0 percent across its first two axes. On 2,000 held-out draws, logistic regression gave AUROC 0.718 and the 32-unit MLP gave 0.674.
