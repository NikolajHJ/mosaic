#!/bin/bash
set -euo pipefail

mode=${1:?Use inputs, ipae, affinity or matrix}
release="$PWD/results/releases/20261203T100206Z-vae-prior-affinity-ipae-01-source"
prior="$PWD/results/releases/20261202T133926Z-vae-vina-contact-01-source"
attempt="$PWD/results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01"
background="$PWD/results/brd4/vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01"
target="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/residue-50/stage1/target.json"
runtime='/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01'
scripts="$release/experiments/brd4/vae-prior-vina-contact/scripts"

export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

case "$mode" in
  inputs)
    exec .venv/bin/python -u "$scripts/build_score_inputs.py" "$attempt" "$background" \
      "$PWD/results/brd4/vae-prior-vina-contact/20261203T095637Z-vae-vina-highlights-over-04-01/highlights.json" "$target"
    ;;
  ipae)
    export PYTHONPATH="$prior/src:$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source"
    exec .venv/bin/python -u "$scripts/score_prior_ipae.py" \
      --group "${2:-${LSB_JOBINDEX:?Pass a group or run as an array}}" --attempt "$attempt" \
      --target "$target" --cache "$prior/cache/protenix"
    ;;
  affinity)
    group=$(printf 'group-%02d' "${2:-${LSB_JOBINDEX:?Pass a group or run as an array}}")
    mkdir -p "$attempt/boltz/$group"
    exec "$runtime/venv/bin/boltz" predict "$attempt/inputs/$group" \
      --cache "$runtime/cache" --out_dir "$attempt/boltz/$group" \
      --accelerator gpu --devices 1 --no_kernels --seed 1717 \
      --recycling_steps 3 --sampling_steps 100 --diffusion_samples 1 \
      --sampling_steps_affinity 100 --diffusion_samples_affinity 3 \
      --num_workers 1 --preprocessing-threads 2
    ;;
  matrix)
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-mpl-${LSB_JOBID:?Run on HPC}"
    exec .venv/bin/python -u "$scripts/build_score_matrix.py" "$attempt"
    ;;
  *) exit 2 ;;
esac
