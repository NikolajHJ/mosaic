# Output storage on DTU

`run_checkpoint_comparison.sh` checks storage on the worker before it imports the selected workflow. Pass one `--output` under your own home directory or `/work3/$(id -un)`. The launcher resolves symlinks and checks the quota for that destination even when the source and inputs live elsewhere. An unknown filesystem, missing quota report or insufficient space stops the run. The `output_storage_check` log shows the admission decision and byte counts.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `LATENTMOL_OUTPUT_GIB` | `0.5` | Peak additional space for this run, including temporary copies and retained results |
| `LATENTMOL_MARGIN_GIB` | `1` | Shared free-space floor. The largest floor requested by any current reservation applies. |
| `LATENTMOL_WORK3_POOL` | `6` | Storage pool containing your output on work3 |
| `LATENTMOL_VENV` | `.venv` in the working directory, with the historical `/work3/$(id -un)/latentmol/env/boltz311` as fallback | Python environment for the launcher |

The default budget is for small comparisons. **Set the peak explicitly for checkpoint training** and place scheduler logs on a filesystem with headroom. For example, four concurrent runs reserving 2 GiB each need at least 9 GiB of free quota and filesystem space with the default margin.

Jobs share a ledger in `.mosaic-vae-storage` at the account root of the destination filesystem. Each job reserves its full peak, even after some files have been written. Other DTU launchers can cooperate by wrapping their workflow in `with output_reservation(sys.argv[1:])` from `experiments.vae.output_storage`.

Completed reservations count until the next newer `getquota_zhome.sh` update, or for ten minutes on work3 to allow for accounting delays. Home reports older than six hours are rejected. If a worker disappears, a later launch checks `bjobs`. A terminal status or an explicit missing-job reply starts the same grace period. Unknown scheduler states keep the reservation active.

A worker killed during a ledger update may leave a `lock` directory. Contenders time out after two minutes. Pause new launches and verify that the owner recorded in `lock/job` has stopped before clearing only the stale lock. Keep the ledger and outputs intact.

This check estimates byte availability at launch. It cannot limit actual writes, guarantee fresh quota data or cover unrelated writers, other destinations or future inode use. Direct module calls bypass it unless they use the same guard.

## Compressed optimization traces

New `protenix_stability.run` and `run_scaled` trajectories write one lossless `seed-*.jsonl.gz` stream per arm. They preserve every row and flush after each call. Diagnostics and rescoring use `latentmol.trajectory_io.read_trace` for both original and compressed logs. Pass either extension. Readers reject ambiguous pairs and report truncated streams. Forced termination can leave an unfinished gzip stream.

For array traces, pass a batch to `latentmol.trajectory_io.write_states`. Use the original field names and supply static arrays in `metadata`.

```python
from latentmol.trajectory_io import write_states

path = write_states(output / "raw-blocks", steps=steps, latent=latent,
                    atoms=atoms, charges=charges, bonds_upper=bonds_upper,
                    metadata={"upper_left": upper_left, "upper_right": upper_right})
```

Each call writes one compressed `states-FIRST-LAST.npz` block with the original array dtypes. The writer flushes a temporary file and publishes the completed block with a hard link, refusing to replace an existing block. Existing `numpy.load(path, allow_pickle=False)` readers handle either format. Choose disjoint step ranges across batches.

The original sweep's `latentmol.design.latent_protenix` writer is external to this checkout. It must call this helper to opt in. Existing data, sealed jobs and checkpoint formats are unchanged. Savings vary with the data, so budget for the uncompressed size.
