#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "$1")
python=$2
assets=$3
cohorts=$4
test -n "${LSB_JOBID:-}"
cd -- "$root"
sha256sum --check --quiet SHA256SUMS
module load python3/3.11.9
unset PYTHONHOME
export PYTHONPATH="$root/training/vae/src:$root/training/vae"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$python" -m experiments.vae.reconstruction_continuation \
    --assets "$assets" --cohorts "$cohorts" --output results
