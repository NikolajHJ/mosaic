# 20261210T095229Z-compact-dec10-prior-01

Sample 1,000 independent vectors from the 256-dimensional standard-normal
prior using seed 2026121001. Decode each draw once with the published
compact-dec10 50,000-update snapshot and its validated motif readout.
Use the checkpoint's native occupancy and charge categories and its
published raw-argmax validity check. Save the outcome of every draw.
The epoch-45 fixed-25-slot run used another readout.

Bundle copied from upstream commit a1dfd5d. Its published SHA-256 manifest
passed after the copy. The bundle requires the pinned training source and
coordinated assets. From the repository root, an authorized scratch directory
can be populated with:

```bash
git archive a1dfd5d training/vae/experiments/vae training/vae/src models/vae/coordinated_control | tar -xf - -C "$COMPACT_RUNTIME"
```

Inside the allocated CPU shell, let COMPACT_RUNTIME point to that directory
and run:

```bash
COMPACT_ASSETS="$COMPACT_RUNTIME/models/vae/coordinated_control" \
PYTHONPATH="$COMPACT_RUNTIME/training/vae:$COMPACT_RUNTIME/training/vae/src" \
python experiments/vae/prior-validity/scripts/sample_compact_prior.py \
  models/dbmol-vae/compact-dec10/sample.py "$COMPACT_OUTPUT"
```

The output includes per-draw validity, failure reasons and the latent vectors.
No model ran during preparation.

Started at 2026-12-10T09:54:23Z in interactive CPU allocation 738506.hnode41.

## Outcome

Verified at 2026-12-10T10:00:40Z. The compact decoder produced 996 valid graphs from 1,000 unconditional prior draws. Three failed sanitization and one was disconnected. Results are under `results/vae/prior-validity/20261210T095229Z-compact-dec10-prior-01/`.
