# 20261203T133040Z-vae-edit-pairs-01

Prepared for Codex on 3 December 2026. The parent panel is the five known
entries of the slot-allocation test. The frozen provider and epoch-45 model
are from `results/releases/20261126T121135Z-aromatic-vae-01-source`. The checkpoint SHA-256 is
`7ee7f010b62b15ed829f1956c6707ddc4361a1500fea50219d75dd85257291e2`.
The attempt preserves a copy of the input panel and driver with source hashes.
No experiment ran during preparation.

From the Mosaic checkout root on a single allocated `linuxsh` CPU session:

```bash
out=results/vae/encoder-edit-permutations/20261203T133040Z-vae-edit-pairs-01
release=results/releases/20261126T121135Z-aromatic-vae-01-source
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD/$release/src" .venv/bin/python -u "$out/source/measure.py" \
  --checkpoint "$release/models/dbmol-vae/epoch45-runtime.pt" \
  --panel "$out/source/molecules.json" --output "$out" > "$out/encoder.log" 2>&1
```

Started 2026-12-03T13:32:37Z in interactive allocation 736229.hnode41 on n-62-9-42 using Python 3.12.15.

## Outcome

The single interactive PBS allocation `736229.hnode41` on `n-62-9-42`
ran the encoder process from 2026-12-03T13:32:37Z to 2026-12-03T13:32:58Z,
exit code 0. No separate batch job was submitted. All 150 primary vectors
and 100 paired differences were saved, with five identical-input repeat
checks. The source manifest SHA-256 is
`d62b9093012a031e953fb3369dc67afaa007da98c83e872663d8545d0faa4fec9`.
Results were copied to the local workspace. See `results/vae/encoder-edit-permutations/20261203T133040Z-vae-edit-pairs-01/results.sha256`.

Median same-edit cosine ranged from 0.008 to 0.072 for bond-order changes
and from 0.391 to 0.898 for fluorine addition. Fluorine always occupied the
same new slot within a molecule, so the addition result includes that effect.
