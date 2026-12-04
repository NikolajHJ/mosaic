#!/bin/bash
set -eo pipefail
test -n "$LSB_JOBID"
cd "$1"
printf '%s  %s\n' "$3" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
module load python3/3.11.9
unset PYTHONHOME
base=/work3/s234818/mosaic/runs/brd4-baselines-30082565-20261118a/scoring
export PYTHONPATH="$base/lib"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /work3/s234818/latentmol/env/boltz311/bin/python -u vina_check.py "$2" "$1" "$base/vina"
