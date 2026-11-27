#!/usr/bin/env bash
# Launch under LSF in a new run directory containing the two Python files and their checksum list.
set -euo pipefail
: "${LSB_JOBID:?An allocated exclusive GPU is required}"
root=$1
manifest_sha=$2
base=$HOME/dbmol-control
study=$base/protenix-vae-stability-20261126a
sweep=$base/protenix-vae-lr-sweep-20261126a
package=experiments/vae/protenix_stability/hessian
export PYTHONDONTWRITEBYTECODE=1
cd "$root"
printf '%s  %s\n' "$manifest_sha" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
# An exclusive directory creation guards against duplicate launch or output writers.
mkdir runtime
date +%s.%N > worker-start-seconds
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
tar -xzf "$study/source.tar.gz" -C runtime
cd runtime
mkdir -p "$package"
cp "$root/one_update.py" "$root/curvature.py" "$package/"
plan_sha=89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b
wrapper=scripts/hpc/protenix_latent_run.sh
py=/work3/s234818/latentmol/env/boltz311/bin/python
bash "$wrapper" "$py" -m experiments.vae.protenix_stability.hessian.one_update \
    --plan "$study/plan.json" --plan-sha256 "$plan_sha" \
    --block "$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz" \
    --checkpoint "$sweep/checkpoint-000633116.pt" \
    --design experiments/vae/protenix_stability/config.json \
    --native experiments/latent-design/protenix-vae/native-dtu.json --output "$root/run"
date +%s.%N > "$root/worker-core-finish-seconds"
