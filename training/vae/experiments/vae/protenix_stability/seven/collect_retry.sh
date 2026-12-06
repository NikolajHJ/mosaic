#!/usr/bin/env bash
# The launcher owns the temporary source directory and removes this view with it.
set -euo pipefail
original=$1
paired=$2
retry=$3
checkpoint_sha=$4
output=${5:-"$retry/comparison.json"}
source=${DBMOL_LOCAL_SOURCE:?Run the collector through hpc_launch.py}
view=$(mktemp -d "$source/merged-scorers.XXXXXX")
ln -s "$original/runs/boltz_contact" "$view/boltz_contact"
for scorer in mini_default base_v1 mini_esm boltz_affinity; do
    ln -s "$retry/runs/$scorer" "$view/$scorer"
done

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$source/src"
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
    --cases "$original/cases.json" --hard "$original/hard-panel.json" --runs "$view" --paired "$paired" \
    --fresh "$original/hard-scoring/fresh" --output "$output" --checkpoint-sha "$checkpoint_sha"
