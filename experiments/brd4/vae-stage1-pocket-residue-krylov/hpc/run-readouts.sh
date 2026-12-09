#!/bin/bash
set -euo pipefail
kind=${1:?Use vina or pae}
checkout="$PWD"
release="$checkout/results/releases/20261204T122416Z-vae-residue-krylov-v100-01-source"
out="$checkout/results/brd4/vae-stage1-pocket-residue-krylov/20261204T122416Z-vae-residue-krylov-v100-01"
old="$checkout/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01"
readout="$checkout/results/releases/20261202T104400Z-vae-residue-readouts-01-source"
arm=$(sed -n "${LSB_JOBINDEX:?Run as the declared LSF array}p" "$out/arms.txt")
test -n "$arm"
stage="$out/$arm/stage1"
test "$(wc -l < "$stage/hard_readouts.jsonl")" -eq 101
export OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
case "$kind" in
  vina)
    export PYTHONPATH="$old/readout-deps"
    exec .venv/bin/python -u "$readout/score_vina.py" --stage "$stage" --pocket "$old/vina-pocket" --output "$out/$arm/vina"
    ;;
  pae)
    export PYTHONPATH="$release/src"
    exec .venv/bin/python -u "$readout/score_pae.py" --stage "$stage" --cache "$release/cache/protenix" --output "$out/$arm/pae"
    ;;
  *) exit 2 ;;
esac
