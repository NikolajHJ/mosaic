# 20261209T115424Z-vae-outside-prior-01

Prepared for Codex on 9 December 2026. Authorized scope is 30 frozen VAE
decodes with RDKit sanitization. No experiment executed during preparation.
The parent release is `results/releases/20261126T121135Z-aromatic-vae-01-source`. Its source manifest SHA-256 is
`85490fe0442d940f5ae94b1f7219d34b189caa5aa295239714d6c4a86a860ef5`.
The epoch-45 checkpoint SHA-256 is
`7ee7f010b62b15ed829f1956c6707ddc4361a1500fea50219d75dd85257291e2`.
The attempt copies the driver into its results directory and records hashes.

From the HPC checkout root inside one allocated `linuxsh` CPU session
with the existing Python 3.12.15 environment:

```bash
release=results/releases/20261126T121135Z-aromatic-vae-01-source
out=results/vae/outside-prior/20261209T115424Z-vae-outside-prior-01
shared="$release/experiments/vae/aspirin-latent-directions/scripts"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD/$release/src:$PWD/$shared" .venv/bin/python -u "$out/source/sample.py" \
  --checkpoint "$release/models/dbmol-vae/epoch45-runtime.pt" \
  --seed 17 --output "$out/decoded-molecules.json" > "$out/decoder.log" 2>&1
```

The result location is `results/vae/outside-prior/20261209T115424Z-vae-outside-prior-01/decoded-molecules.json`.

## Outcome

The interactive CPU allocation `738164.hnode41` on `n-62-30-5` ran from
2026-12-09T11:56:07Z to 2026-12-09T11:58:07Z inside the Mosaic checkout with
its `.venv` active. The decoder exited with code 0. No separate batch job
was submitted. The exported JSON contains 30 unique samples and was
copied into the local workspace with its byte identity verified.

| Coordinate RMS standard deviations | L2 radius | RDKit valid |
| ---: | ---: | ---: |
| 2 | 32 | 7 of 10 |
| 5 | 80 | 1 of 10 |
| 10 | 160 | 0 of 10 |

Result SHA-256 `3c9437f9aa1d9c54c6aa2929cddac1a469b6484fd30d9b0b49d49a69cc36fbc3`.
The driver SHA-256 is `6412cd2e3c2fbf6698ee33f1c3e1fb6a11ab98b9139482a9c800ba0d72ba33e7`.
The HPC output directory includes the source manifest, decoder log and
allocation and timestamp receipts.

The repository includes the [verified result JSON](receipts/decoded-molecules.json).
