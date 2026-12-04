#!/bin/bash
set -euo pipefail

kind=${1:?Use vina or pae}
source_root="$PWD/results/releases/20261202T103840Z-vae-residue-sweep-01-source"
attempt="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01"
output="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T104400Z-vae-residue-readouts-01"
scripts="$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source"
if [[ ${2:-} == smoke ]]; then
  stage="$PWD/results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/stage1"
  dest="$output/$kind-smoke"
  limit=(--limit 1)
else
  rates=(0 25 50 75 100)
  percent=${rates[$((LSB_JOBINDEX - 1))]}
  stage="$attempt/residue-$percent/stage1"
  dest="$output/residue-$percent/$kind"
  limit=()
  test "$(wc -l < "$stage/hard_readouts.jsonl")" -eq 101
fi
export OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
case "$kind" in
  vina)
    export PYTHONPATH="$attempt/readout-deps"
    exec .venv/bin/python -u "$scripts/score_vina.py" --stage "$stage" \
      --pocket "$attempt/vina-pocket" --output "$dest" "${limit[@]}"
    ;;
  pae)
    export PYTHONPATH="$source_root/src"
    exec .venv/bin/python -u "$scripts/score_pae.py" --stage "$stage" \
      --cache "$source_root/cache/protenix" --output "$dest" "${limit[@]}"
    ;;
  *) exit 2 ;;
esac

