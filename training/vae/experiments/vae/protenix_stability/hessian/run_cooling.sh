#!/bin/bash
set -euo pipefail
test -n "$LSB_JOBID"
cd -- "$1"
out=$2
seed=${3:-}
control=$PWD
if [[ "$seed" == blend ]]; then
    printf '%s  %s\n' "$5" sources.sha256 | sha256sum -c -
fi
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
sha256sum -c sources.sha256
stage="$PWD/runtime-$LSB_JOBID${LSB_JOBINDEX:+-$LSB_JOBINDEX}"
mkdir -- "$stage"
tar -xzf "$study/source.tar.gz" -C "$stage"
package=$stage/experiments/vae/protenix_stability/hessian
mkdir -- "$package"
cp -- ./*.py "$package/"
cd -- "$stage"
export PYTHONDONTWRITEBYTECODE=1
reference=/work3/s234818/mosaic/runs/20261129-vae-krylov16b4-seed17-01
if [[ "$seed" == blend ]]; then
    experiment=argmax_blend
    initial=(--case "$4" --runs "$(dirname "$reference")" --founders "$control/founders"
             --manifest "$5" --block "$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz")
    if [[ "${6:-}" == base || "${6:-}" == tiny ]]; then initial+=(--gap "$6"); fi
    if [[ "${6:-}" == cheap ]]; then initial+=(--gap base --cheap-pilot); fi
    if [[ "${6:-}" == nearby ]]; then initial+=(--gap base --nearby-pilot); fi
    if [[ "${6:-}" == trust ]]; then initial+=(--gap base --trust-pilot); fi
    if [[ "${6:-}" == vina ]]; then initial+=(--vina-labels "$control/labels.json"); fi
elif [[ -n "$seed" ]]; then
    experiment=prior_cooling
    initial=(--seed "$seed" --reference "$reference/contract.json")
else
    experiment=cooling_pilot
    initial=(--reference "$reference" --block "$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz")
fi
exec bash scripts/hpc/protenix_latent_run.sh /work3/s234818/latentmol/env/boltz311/bin/python \
    -m "experiments.vae.protenix_stability.hessian.$experiment" \
    --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
    --checkpoint "$sweep/checkpoint-000633116.pt" --native experiments/latent-design/protenix-vae/native-dtu.json \
    "${initial[@]}" --output "$out"
