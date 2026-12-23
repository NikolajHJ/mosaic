#!/usr/bin/env bash
set -euo pipefail
out=${1:?output directory required}
release=results/releases/20261202T133926Z-vae-vina-contact-01-source
deps=results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps
export PYTHONPATH="$release/src:$deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export MOSAIC_CACHE_DIR="/work3/$USER/mosaic/cache"
export HF_HOME="$MOSAIC_CACHE_DIR/huggingface" XDG_CACHE_HOME="$MOSAIC_CACHE_DIR/xdg"
model="$MOSAIC_CACHE_DIR/protenix/81a257b61a82a17c41a7c20638460c04c29d97ad/protenix_base_default_v1.0.0"
highlights=results/brd4/vae-prior-vina-contact/20261203T095637Z-vae-vina-highlights-over-04-01/highlights.json
date -u
hostname
sha256sum -c "$out/source-inputs.sha256"
sha256sum -c "$out/checkpoint.sha256"
exec .venv/bin/python -u "$out/source/score_padding.py" "$out" "$release" "$highlights" "$model" --axis "${2:-protein}"
