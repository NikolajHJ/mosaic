#!/usr/bin/env bash
set -euo pipefail
: "${LSB_JOBID:?Run founder preparation on allocated CPUs}"
root=$1
manifest=$2
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
clean=/work3/s234818/mosaic/runs/20261128-vae-backtrack60-01
cd "$root"
printf '%s  %s\n' "$manifest" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
stage=$root/prep-$LSB_JOBID
mkdir "$stage"
tar -xzf "$study/source.tar.gz" -C "$stage"
cd "$stage"
package=experiments/vae/protenix_stability/hessian
mkdir -p "$package"
cp "$root/initialization_noise.py" "$root/one_update.py" "$root/curvature.py" "$package/"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec /work3/s234818/latentmol/env/boltz311/bin/python -m experiments.vae.protenix_stability.hessian.initialization_noise prepare \
    --plan "$study/plan.json" --checkpoint "$sweep/checkpoint-000633116.pt" \
    --block "$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz" \
    --clean "$clean" --rate-plan "$root/backtracked-rate-plan.json" --output "$root/founders"
