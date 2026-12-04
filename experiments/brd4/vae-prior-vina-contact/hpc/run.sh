#!/bin/bash
set -euo pipefail

kind=${1:?Use sample, contact or plot}
release="$PWD/results/releases/20261202T133926Z-vae-vina-contact-01-source"
attempt="$PWD/results/brd4/vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01"
pocket_source="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01"
scripts="$release/experiments/brd4/vae-prior-vina-contact/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$release/src:$pocket_source/readout-deps:$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source"
case "$kind" in
  sample)
    export JAX_PLATFORMS=cpu
    shard=$(printf '%02d' "${LSB_JOBINDEX:?Run as the declared sample array}")
    exec .venv/bin/python -u "$scripts/sample_dock.py" --shard "$LSB_JOBINDEX" \
      --checkpoint "$release/models/dbmol-vae/epoch45-runtime.pt" \
      --pocket "$pocket_source/vina-pocket" --output "$attempt/samples/shard-$shard"
    ;;
  contact)
    group=${LSB_JOBINDEX:?Run as the declared contact array}
    exec .venv/bin/python -u "$scripts/score_contact.py" --group "$group" \
      --config "$release/experiments/brd4/vae-stage1-pocket-lr-sweep/configs/lr-1.yaml" \
      --structure "$release/tests/data/brd4_3mxf/3MXF.pdb" \
      --cache "$release/cache/protenix" --samples "$attempt/samples" \
      --output "$attempt/contacts/group-$group.jsonl"
    ;;
  plot)
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-mpl-${LSB_JOBID:?Run on HPC}"
    exec .venv/bin/python -u "$scripts/plot_pairs.py" "$attempt"
    ;;
  *) exit 2 ;;
esac

