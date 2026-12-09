# 20261209T122209Z-vae-saved-rms-01

Prepared for Codex on 9 December 2026. Scope is saved-state sampling and
RMS calculations from the archived VAE studies. No model or optimization ran.
The report records the source of each sample and matching Stage 1 checkpoint.
The prior extension's location is the authorized scratch path recorded
in its original HPC run record.

From the DTU HPC checkout root inside an allocated CPU session:

```bash
out=results/vae/saved-latent-sampling/20261209T122209Z-vae-saved-rms-01
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u "$out/source/collect.py" \
  --extra-prior-root /work3/s235058/mosaic/20261204T113944Z-vae-prior-extra-9000-01 \
  --seed 17 --output "$out/latent-rms-and-validity.json" > "$out/analysis.log" 2>&1
```

The combined report is `results/vae/saved-latent-sampling/20261209T122209Z-vae-saved-rms-01/latent-rms-and-validity.json`.

## Outcome

The collector ran in CPU allocation `738169.hnode41` on `n-62-30-3`
from 2026-12-09T12:23:56Z to 2026-12-09T12:24:07Z with exit code 0.
The combined report has five randomly selected molecules per run across
ten saved runs and 52 matched Stage 1 checkpoint records. Five checkpoint
manifests record status `running`. The report retains that saved status.
All distances and validity flags were verified for presence and type, and
the copied file's SHA-256 matched the HPC file. No model or optimization ran.

- Result SHA-256 `273028bb837ed2683dd78319f7c57fd785ef8fd889123268d0e0da14be86d4ef`
- Collector SHA-256 `70a327f6329b607406c63afc9add5a35d3d6f703d6ba357bca7cef3c744397b4`

The repository includes the [verified result JSON](receipts/latent-rms-and-validity.json).
