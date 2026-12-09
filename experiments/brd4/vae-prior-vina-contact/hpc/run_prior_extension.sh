#!/bin/bash
set -euo pipefail

mode=${1:?Use dock, predict or matrix}
out="$PWD/results/brd4/vae-prior-vina-contact/20261204T113944Z-vae-prior-extra-9000-01"
work="/work3/s235058/mosaic/20261204T113944Z-vae-prior-extra-9000-01"
prior="$PWD/results/releases/20261202T133926Z-vae-vina-contact-01-source"
scripts="$PWD/results/releases/20261204T113944Z-vae-prior-extra-9000-01-source/experiments/brd4/vae-prior-vina-contact/scripts"
runtime="/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01"
target="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/residue-50/stage1/target.json"
resources="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$prior/src:$prior/experiments/brd4/vae-prior-vina-contact/scripts:$resources/readout-deps:$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source"

if [ "$mode" = matrix ]; then
  export MPLCONFIGDIR="${TMPDIR:-/tmp}/mosaic-mpl-${LSB_JOBID:?Run on HPC}"
  exec .venv/bin/python -u "$scripts/score_prior_extension.py" matrix "$work" "$out" "$PWD/results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01/all-scores.csv"
fi

index=${2:-${LSB_JOBINDEX:?Run the scoring array or pass a shard}}
(( index >= 51 && index <= 500 ))
shard=$(printf 'shard-%03d' "$index")
folder="$work/$shard"
mkdir -p "$folder"

case "$mode" in
  dock)
    export JAX_PLATFORMS=cpu
    exec .venv/bin/python -u "$prior/experiments/brd4/vae-prior-vina-contact/scripts/sample_dock.py" \
      --shard "$index" --checkpoint "$prior/models/dbmol-vae/epoch45-runtime.pt" \
      --pocket "$resources/vina-pocket" --output "$folder/samples"
    ;;
  predict)
    result="$folder/scores"
    if [ -s "$result/scores.json" ]; then
      exit 0
    fi
    mkdir -p "$result"
    if [ ! -s "$result/protenix.json" ]; then
      .venv/bin/python -u "$scripts/score_prior_extension.py" protenix "$folder" "$result" "$target" "$prior/cache/protenix"
    fi
    mkdir -p "$result/boltz"
    "$runtime/venv/bin/boltz" predict "$result/inputs" --cache "$runtime/cache" --out_dir "$result/boltz" \
      --accelerator gpu --devices 1 --no_kernels --seed 1717 \
      --recycling_steps 3 --sampling_steps 100 --diffusion_samples 1 \
      --sampling_steps_affinity 100 --diffusion_samples_affinity 3 \
      --num_workers 1 --preprocessing-threads 2
    exec .venv/bin/python -u "$scripts/score_prior_extension.py" shard "$result"
    ;;
  *) exit 2 ;;
esac
