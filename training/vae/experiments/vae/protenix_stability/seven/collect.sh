#!/usr/bin/env bash
# LSF starts this CPU-only reduction when both native acquisitions finish.
# compare.py requires complete native outputs and refuses partial comparisons.
set -euo pipefail
root=$1
paired=$2
checkpoint_sha=$3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
unset PYTHONHOME
/usr/bin/python3 - <<'PY'
import json
import os
from pathlib import Path
path = Path(os.environ["DBMOL_LAUNCH_READY"])
tmp = path.with_suffix(".tmp")
tmp.write_text(json.dumps(dict(status="models_and_inputs_ready", job_id=os.environ["LSB_JOBID"],
                               nonce=os.environ["DBMOL_LAUNCH_NONCE"])))
tmp.replace(path)
PY
exec /work3/s234818/latentmol/env/boltz311/bin/python -m experiments.vae.protenix_stability.seven.compare \
    --cases "$root/cases.json" --hard "$root/hard-panel.json" --runs "$root/runs" --paired "$paired" \
    --fresh "$root/hard-scoring/fresh" --output "$root/comparison.json" --checkpoint-sha "$checkpoint_sha"
