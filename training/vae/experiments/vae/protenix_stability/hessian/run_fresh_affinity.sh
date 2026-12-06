#!/bin/bash
set -eu
test -n "$LSB_JOBID"
cd "$1"
printf '%s  %s\n' "$3" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
seven=$HOME/dbmol-control/protenix-vae-seven-replay-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
echo "3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc  $study/source.tar.gz" | sha256sum -c -
echo "f9732f23f68483423e4059f80f56753a63dbf28b14f1a5d1ea65229be6aafaf4  $seven/source.tar.gz" | sha256sum -c -
stage=$(mktemp -d "${TMPDIR:-/tmp}/cross-$LSB_JOBID.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
export COMBINED_NESSO_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
tar xzf "$study/source.tar.gz" -C "$stage"
tar xzf "$seven/source.tar.gz" -C "$stage" nesso_runtime experiments/vae/protenix_stability/ensemble_replay.py
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
bash scripts/hpc/protenix_latent_run.sh /usr/bin/env \
  LD_LIBRARY_PATH="$COMBINED_NESSO_LD_LIBRARY_PATH" \
  PYTHONPATH="$stage/nesso_runtime/experiments/latent-design/direct-jump:$stage/nesso_runtime/src" \
  /work3/s234818/latentmol/assets/nesso1-brd4-20261120a/env/bin/python -u "$1/fresh_affinity.py" \
  --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
  --control "$1" --output "$2" --manifest "$3"
