#!/bin/bash
set -euo pipefail

mode=${1:?Use dock or plot}
release="$PWD/results/releases/20261203T095228Z-vae-vina-highlights-01-source"
prior="$PWD/results/releases/20261202T133926Z-vae-vina-contact-01-source"
attempt="$PWD/results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01"
background="$PWD/results/brd4/vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01"
resources="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01"
scripts="$release/experiments/brd4/vae-prior-vina-contact/scripts"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$prior/src:$prior/experiments/brd4/vae-prior-vina-contact/scripts:$resources/readout-deps:$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source"

case "$mode" in
  dock)
    export JAX_PLATFORMS=cpu
    exec .venv/bin/python -u "$scripts/rank_and_dock_highlights.py" \
      "$attempt" "$attempt/sources.txt" "$background" "$resources/vina-pocket"
    ;;
  plot)
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-mpl-${LSB_JOBID:?Run on HPC}"
    exec .venv/bin/python -u "$scripts/plot_highlights.py" "$attempt" "$background" \
      "$prior/experiments/brd4/vae-stage1-pocket-lr-sweep/configs/lr-1.yaml" \
      "$prior/tests/data/brd4_3mxf/3MXF.pdb" "$prior/cache/protenix"
    ;;
  *) exit 2 ;;
esac
