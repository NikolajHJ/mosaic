#!/bin/bash
set -eu
test -n "$LSB_JOBID"
cd "$1"
printf '%s  %s\n' "$3" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
echo "3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc  $study/source.tar.gz" | sha256sum -c -
stage=$(mktemp -d "${TMPDIR:-/tmp}/cross-$LSB_JOBID.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tar xzf "$study/source.tar.gz" -C "$stage"
package=$stage/experiments/vae/protenix_stability/hessian
mkdir "$package"
cp ./*.py "$package/"
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1
bash scripts/hpc/protenix_latent_run.sh /work3/s234818/latentmol/env/boltz311/bin/python \
    -m experiments.vae.protenix_stability.hessian.base_assay_panel \
    --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
    --checkpoint "$sweep/checkpoint-000633116.pt" --control "$1" --output "$2" --manifest "$3"
