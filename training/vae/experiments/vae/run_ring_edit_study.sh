#!/bin/bash -l
set -eu
module load python3/3.11.9
unset PYTHONHOME
root="$1"
offline="$HOME/dbmol-control/vae-aromatic-specificity-20261129a/offline"
cd "$root"
export PYTHONPATH="$root:$offline:$offline/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec /work3/s234818/latentmol/env/boltz311/bin/python -m experiments.vae.ring_edit_study "$root" "$HOME/dbmol-control/vae-motif-refresh-20261128a"
