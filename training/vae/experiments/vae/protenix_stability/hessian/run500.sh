#!/usr/bin/env bash
# One exclusive GPU owner. A reconciled successor can resume the same committed step files.
set -euo pipefail
: "${LSB_JOBID:?Requires an allocation}"
root=$1
output=$2
source_sha=$3
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
seven=$HOME/dbmol-control/protenix-vae-seven-replay-20261126a
package=experiments/vae/protenix_stability/hessian
export PYTHONDONTWRITEBYTECODE=1
cd "$root"
exec 9>"$root/writer.lock"
flock -n 9 || { echo "Another job owns this trajectory" >&2; exit 1; }
printf '%s  %s\n' "$source_sha" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
printf '%s  %s\n' f9732f23f68483423e4059f80f56753a63dbf28b14f1a5d1ea65229be6aafaf4 "$seven/source.tar.gz" | sha256sum -c -
stage=$root/runtime-$LSB_JOBID
mkdir "$stage"
tar -xzf "$study/source.tar.gz" -C "$stage"
cd "$stage"
mkdir -p "$package"
cp "$root/one_update.py" "$root/curvature.py" "$root/trajectory.py" "$package/"
options=()
if [[ $# == 4 ]]; then
    cp "$root/paired.py" "$root/paired_search.py" "$root/direction_panel.py" "$package/"
    options=(--equal-length-panel "$root/panel.json" --panel-matrices "$4")
fi
plan_sha=89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b
wrapper=scripts/hpc/protenix_latent_run.sh
py=/work3/s234818/latentmol/env/boltz311/bin/python
bash "$wrapper" "$py" -m experiments.vae.protenix_stability.hessian.trajectory \
    --plan "$study/plan.json" --plan-sha256 "$plan_sha" --source-sha256 "$source_sha" \
    --block "$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz" \
    --checkpoint "$sweep/checkpoint-000633116.pt" --design experiments/vae/protenix_stability/config.json \
    --native experiments/latent-design/protenix-vae/native-dtu.json --output "$output" "${options[@]}"

mkdir "$stage/fresh-source"
tar -xzf "$seven/source.tar.gz" -C "$stage/fresh-source"
cd "$stage/fresh-source"
assets=/work3/s234818/latentmol/protenix_occupancy
bash "$wrapper" /usr/bin/env "PYTHONPATH=$PWD/src:$assets/environment-attempt003/deps" \
    "PROTENIX_ROOT_DIR=$assets/data" LAYERNORM_TYPE=torch "$py" -m latentmol.design.temperature_fresh \
    --config experiments/latent-design/protenix-vae/restart-followup-fresh-dtu.json \
    --run "$output/segments/$LSB_JOBID" --plan "$study/plan.json" --plan-sha256 "$plan_sha"
