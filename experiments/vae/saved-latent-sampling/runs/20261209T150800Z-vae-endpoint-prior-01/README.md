# 20261209T150800Z-vae-endpoint-prior-01

This follow-up compares the radial distances of the best-loss and final
graphs in 47 complete BRD4 VAE trajectories. It uses the frozen epoch-45
encoder posterior mean for the 30 missing best-state latents and also
encodes the other graphs to provide a reference with a common encoding
procedure. Raw argmax graphs retain their saved atom order and neutral atom
and bond labels, including graphs that fail RDKit sanitization. The encoder
may depend on atom order. No optimization is run.

## Preparation

The input is `results/vae/optimized-trajectory-endpoints/vae-optimized-endpoints.csv`,
SHA-256 `f154b794cc7f1c1f8785771a9b7e6b8d5704f97e657deea1e025dfdf614f47ff`.
The script verifies the epoch-45 runtime hash against each endpoint record.
Output will be copied from an existing DTU HPC CPU allocation.

From the Mosaic checkout root on allocated DTU HPC CPU resources:

```bash
out=results/vae/saved-latent-sampling/20261209T150800Z-vae-endpoint-prior-01
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u "$out/source/endpoint_prior_distances.py" \
  --input results/vae/optimized-trajectory-endpoints/vae-optimized-endpoints.csv \
  --output "$out" --checkpoint models/dbmol-vae/epoch45-runtime.pt
```

## Outcome

The script ran from 2026-12-09T15:09:24Z to 2026-12-09T15:10:13Z in
existing CPU allocation `738169.hnode41` on `n-62-30-3`. It exited with
code 0. No new scheduler submission or optimization was needed.

The output contains 94 records and finite posterior means for all 94 saved
graph selections, including the 30 missing best-state latents. It retains
the 47 original final vectors and the 17 matching best-state vectors.
The output directory contains the execution timestamps, exit status, log
and staged source hash. The downloaded output hashes matched HPC.

- Script SHA-256 `557a9e10c405b5981763ae7857f2181684f4f37771dbcedded711b1eadd4b088`
- CSV SHA-256 `ef2403f4a81c97948b04361852025576dcb78f5abc8982a1c4ece80b99c7e65f`
- Summary SHA-256 `409fa5f446029cba50b698d320c7ea015e67c3f8bbf6d84177a871d0d1b5328e`
