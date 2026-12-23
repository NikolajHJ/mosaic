#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "${1:?output directory required}")
stage=${2:?stage required}
prior=${3:-}
release=results/releases/20261202T133926Z-vae-vina-contact-01-source
deps=results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps
export PYTHONPATH="$release/src:$deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export MOSAIC_CACHE_DIR="/work3/$USER/mosaic/cache"
export HF_HOME="$MOSAIC_CACHE_DIR/huggingface" XDG_CACHE_HOME="$MOSAIC_CACHE_DIR/xdg"
if [[ "$stage" != protenix ]]; then export JAX_PLATFORMS=cpu; fi
model="$MOSAIC_CACHE_DIR/protenix/81a257b61a82a17c41a7c20638460c04c29d97ad/protenix_base_default_v1.0.0"
data=results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01
boltz="/work3/$USER/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01"
if [[ "$stage" == protenix ]]; then sha256sum -c "$out/checkpoint.sha256"; fi
(cd "$out" && sha256sum -c source.sha256)
sha256sum -c "$out/inputs.sha256"
if [[ "$stage" == plan && -n "$prior" && ! -d "$out/targets" ]]; then
  cp -a "$prior/targets" "$out/targets"
fi
date -u
hostname
exec .venv/bin/python -u -c 'import sys, pathlib, runpy, mosaic; script=sys.argv.pop(1); source=pathlib.Path(script).parent; sys.path.insert(0,str(source)); mosaic.__path__.insert(0,str(source / "overlay" / "mosaic")); runpy.run_path(script,run_name="__main__")' \
  "$out/source/score.py" "$stage" --output "$out" --data "$data" \
  --msa-cache "$MOSAIC_CACHE_DIR/msa/ligand-scoring" --assets "$release/cache/protenix" \
  --checkpoint "$model" --boltz-runtime "$boltz"
