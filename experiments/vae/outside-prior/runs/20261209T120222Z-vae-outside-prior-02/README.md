# 20261209T120222Z-vae-outside-prior-02

Prepared for Codex on 9 December 2026. Authorized scope is 140 additional frozen
VAE decodes with RDKit sanitization. No experiment executed during preparation.
The L2 radii are 4, 8, 16, 32 and 48 for coordinate RMS distances 0.25, 0.5, 1, 2
and 3 prior standard deviations. The new draw uses seed 18. The first 10 samples
at 2 standard deviations and the 20 samples at 5 and 10 come from the
[original attempt](../20261209T115424Z-vae-outside-prior-01/README.md).
The parent JSON SHA-256 is `3c9437f9aa1d9c54c6aa2929cddac1a469b6484fd30d9b0b49d49a69cc36fbc3`.
The epoch-45 checkpoint SHA-256 is
`7ee7f010b62b15ed829f1956c6707ddc4361a1500fea50219d75dd85257291e2`.
The pinned release, CPU environment and decoder are the same as in the original run.

From the HPC checkout root inside one allocated `linuxsh` CPU session:

```bash
release=results/releases/20261126T121135Z-aromatic-vae-01-source
out=results/vae/outside-prior/20261209T120222Z-vae-outside-prior-02
shared="$release/experiments/vae/aspirin-latent-directions/scripts"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD/$release/src:$PWD/$shared" .venv/bin/python -u "$out/source/sample.py" \
  --checkpoint "$release/models/dbmol-vae/epoch45-runtime.pt" \
  --extend results/vae/outside-prior/20261209T115424Z-vae-outside-prior-01/decoded-molecules.json --seed 18 \
  --shell 0.25 30 --shell 0.5 30 --shell 1 30 --shell 2 20 --shell 3 30 \
  --output "$out/decoded-molecules.json" > "$out/decoder.log" 2>&1
```

The combined file is `results/vae/outside-prior/20261209T120222Z-vae-outside-prior-02/decoded-molecules.json`. It will hold 170 decoded
graphs with validity, error fields and SMILES for valid graphs.

## Outcome

The allocated CPU session `738164.hnode41` on `n-62-30-5` ran the sampler
from 2026-12-09T12:03:56Z to 2026-12-09T12:04:10Z, with exit code 0.
No separate batch job was submitted. The verified combined file retains the
original 30 rows field-for-field and adds 140 unique samples.

| Coordinate RMS standard deviations | L2 radius | RDKit valid |
| ---: | ---: | ---: |
| 0.25 | 4 | 26 of 30 |
| 0.5 | 8 | 24 of 30 |
| 1 | 16 | 25 of 30 |
| 2 | 32 | 21 of 30 |
| 3 | 48 | 2 of 30 |
| 5 | 80 | 1 of 10 |
| 10 | 160 | 0 of 10 |

Result SHA-256 `595ed44831892ded2f5a4ed4afb80fdfce284e595ca095aa22db881f67ef5c95`.
Driver SHA-256 `e75e70579853b9fac725b75d5e5525e9b787c5536d2999577df83449be744066`.
The original data, driver and model input digests are recorded in the HPC
attempt's `source.sha256`. The combined JSON was copied to the local workspace.

The repository includes the [verified result JSON](receipts/decoded-molecules.json).
