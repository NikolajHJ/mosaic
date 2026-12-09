#!/bin/bash
set -euo pipefail

out="$PWD/results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01"
runtime="/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01"
prior="$PWD/results/releases/20261202T133926Z-vae-vina-contact-01-source"
worker="$PWD/results/releases/20261204T113642Z-vae-seed41-matrix-01-source/experiments/brd4/vae-prior-vina-contact/scripts/score_archived_molecule.py"
target="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/residue-50/stage1/target.json"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-mpl-${LSB_JOBID:?Run on HPC}"
export PYTHONPATH="$prior/src:$prior/experiments/brd4/vae-prior-vina-contact/scripts:$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source:$PWD/results/releases/20261203T100206Z-vae-prior-affinity-ipae-01-source/experiments/brd4/vae-prior-vina-contact/scripts"

.venv/bin/python -u "$worker" protenix "$out" "$target" "$prior/cache/protenix"
"$runtime/venv/bin/boltz" predict "$out/inputs" --cache "$runtime/cache" --out_dir "$out/boltz" \
  --accelerator gpu --devices 1 --no_kernels --seed 1717 \
  --recycling_steps 3 --sampling_steps 100 --diffusion_samples 1 \
  --sampling_steps_affinity 100 --diffusion_samples_affinity 3 \
  --num_workers 1 --preprocessing-threads 2
.venv/bin/python -u "$worker" collect "$out" "$PWD/results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/all-scores.csv"
