#!/usr/bin/env bash
set -euo pipefail
: "${LSB_JOBID:?Requires a DTU allocation}"
root=$1
results=$2
mode=$3
cd "$root"
sha256sum -c sources.sha256
py=/work3/s234818/latentmol/env/boltz311/bin/python
matrices=/work3/s234818/mosaic/runs/20261127-vae-hessian500-01/segments/30414167
if [[ "$mode" == screen ]]; then
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    exec "$py" -m benchmark_source.approximate "$matrices" "$results/screen.json"
fi
[[ "$mode" == native ]]
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
stage=$root/runtime-$LSB_JOBID
mkdir "$stage"
tar -xzf "$study/source.tar.gz" -C "$stage"
package=$stage/experiments/vae/protenix_stability/hessian
mkdir -p "$package"
cp benchmark_source/*.py "$package/"
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1
exec bash scripts/hpc/protenix_latent_run.sh "$py" \
    -m experiments.vae.protenix_stability.hessian.benchmark \
    --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
    --block "$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz" \
    --checkpoint "$sweep/checkpoint-000633116.pt" --design experiments/vae/protenix_stability/config.json \
    --native experiments/latent-design/protenix-vae/native-dtu.json --output "$results/native" --matrices "$matrices"
