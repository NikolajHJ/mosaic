# 20261223T111914Z-chembl35-threshold-sweep-01

Prepared 2026-12-23 for a count-only threshold sensitivity analysis of the
[published ChEMBL35 selection](../20261223T104433Z-chembl35-controls-01/README.md).
Compare upper Tanimoto limits of 0.70, 0.75, and 0.80 against ChEMBL34 and
within each target, with weak affinity thresholds of 10, 5 and 3 µM.
Strong affinity remains at most 1 µM. Retain proteins with at least one
strong and one weak ligand after within-target diversity selection.
Source supplement files and identities are inherited from the earlier run.
Execute on an allocated DTU interactive Linux node. Results and source hashes
are in `results/binders/chembl35-controls/20261223T111914Z-chembl35-threshold-sweep-01/`.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u 'results/binders/chembl35-controls/20261223T111914Z-chembl35-threshold-sweep-01/sweep_controls.py' 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01' 'results/binders/chembl35-controls/20261223T111914Z-chembl35-threshold-sweep-01/threshold-sweep.tsv'
```

No model evaluation is planned.

Executed on the allocated interactive node from 12:19:39 to 12:20:04
Copenhagen time on 23 December. All nine conditions completed. Counts range
from 128 to 229 matched proteins, 1,560 to 4,891 strong pairs, and 561 to
1,813 weak pairs. Results are in `threshold-sweep.tsv`. No model evaluation ran.
