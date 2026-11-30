#!/usr/bin/env bash
set -euo pipefail
: "${LSB_JOBID:?Requires an allocated GPU}"
root=$1
output=$2
manifest=$3
profile=$4
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
cd "$root"
printf '%s  %s\n' "$manifest" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
exec 9>"$output/writer.lock"
flock -n 9 || { echo "Another job owns this study" >&2; exit 1; }
stage=$root/runtime-$LSB_JOBID
mkdir "$stage"
tar -xzf "$study/source.tar.gz" -C "$stage"
package=$stage/experiments/vae/protenix_stability/hessian
mkdir -p "$package"
cp approximate.py batch_native.py curvature.py ligand_recovery.py one_update.py trajectory.py "$package/"
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1
exec bash scripts/hpc/protenix_latent_run.sh /work3/s234818/latentmol/env/boltz311/bin/python \
    -m experiments.vae.protenix_stability.hessian.ligand_recovery \
    --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
    --source-sha256 "$manifest" --checkpoint "$sweep/checkpoint-000633116.pt" \
    --settings "$root/ligand-recovery.json" --rate-plan "$root/backtracked-rate-plan.json" \
    --design experiments/vae/protenix_stability/config.json --native experiments/latent-design/protenix-vae/native-dtu.json \
    --gpu-profile "$profile" --output "$output/study"
