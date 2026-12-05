#!/bin/bash
set -euo pipefail
: "${LSB_JOBID:?}" "${LSB_JOBINDEX:?}"
cd "$1"
control=$PWD
out=$2
manifest=$3
gate=${4:-}
printf '%s  %s\n' "$manifest" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
if [[ "$gate" == gated && "$LSB_JOBINDEX" != 1 ]]; then
    python3 "$control/cohort_gate.py" check "$control" "$out" "$manifest"
fi
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
stage=$(mktemp -d "${TMPDIR:-/tmp}/cohort-$LSB_JOBID-$LSB_JOBINDEX.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tar -xzf "$study/source.tar.gz" -C "$stage"
package=$stage/experiments/vae/protenix_stability/hessian
mkdir "$package"
cp -- ./*.py "$package/"
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1
bash scripts/hpc/protenix_latent_run.sh /work3/s234818/latentmol/env/boltz311/bin/python \
    -m experiments.vae.protenix_stability.hessian.cohort_worker \
    --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
    --checkpoint "$sweep/checkpoint-000633116.pt" \
    --reference /work3/s234818/mosaic/runs/20261129-vae-krylov16b4-seed17-01/contract.json \
    --native experiments/latent-design/protenix-vae/native-dtu.json \
    --manifest "$manifest" --config "$control/cohort.json" --output "$out"
if [[ "$gate" == gated && "$LSB_JOBINDEX" == 1 ]]; then
    python3 "$control/cohort_gate.py" verify "$control" "$out" "$manifest"
fi
