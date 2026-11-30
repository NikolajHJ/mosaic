#!/usr/bin/env bash
set -euo pipefail
: "${LSB_JOBID:?Requires an allocated GPU}"
root=$1
results=$2
manifest=$3
lengths=(0.001 0.01 0.05 0.20 0.75)
mode=${4:-}
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
block=$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz
if [[ "$mode" == "backtracked" || "$mode" == "backtracked-multistart" ]]; then
    options=(--backtracked-rate-plan "$root/backtracked-rate-plan.json")
    output=$results
    worker=$LSB_JOBID
    if [[ "$mode" == "backtracked" && $# == 5 ]]; then
        case "$5" in
            block-krylov16) options+=(--hessian-proposal "$5");;
            sgd-batch4) options+=(--gradient-only-batch-four);;
            *) echo "Unexpected backtracked worker mode: $5" >&2; exit 1;;
        esac
    fi
    if [[ "$mode" == "backtracked-multistart" ]]; then
        : "${LSB_JOBINDEX:?Requires one index per initialization}"
        [[ "$LSB_JOBINDEX" =~ ^[1-9][0-9]*$ ]]
        block=$root/founders/initial-$LSB_JOBINDEX.npz
        options+=(--initialization-panel "$root/founders/founders.json" --initialization-index "$LSB_JOBINDEX")
        output=$results/initial-$LSB_JOBINDEX
        worker=$LSB_JOBID-$LSB_JOBINDEX
        if [[ $# == 5 ]]; then
            case "$5" in
                saddle-free|trust-region) options+=(--hessian-proposal "$5");;
                block-krylov16) options+=(--hessian-proposal "$5" --pair-block-sgd);;
                *) echo "Unexpected multistart proposal: $5" >&2; exit 1;;
            esac
            output=$output/$5
        fi
    fi
else
    : "${LSB_JOBINDEX:?Requires one index per level}"
    [[ "$LSB_JOBINDEX" =~ ^[1-9][0-9]*$ ]]
    if [[ $# == 4 ]]; then
        [[ "$4" == "proportional" ]]
        options=(--rate-plan "$root/rate-plan.json")
    else
        [[ $# == 3 && "$LSB_JOBINDEX" -le ${#lengths[@]} ]]
        options=(--fixed-length "${lengths[LSB_JOBINDEX-1]}")
    fi
    output=$results/level-$LSB_JOBINDEX
    worker=$LSB_JOBID-$LSB_JOBINDEX
fi
cd "$root"
printf '%s  %s\n' "$manifest" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
mkdir -p "$output"
exec 9>"$output/writer.lock"
flock -n 9 || { echo "Another job owns this length" >&2; exit 1; }
stage=$root/runtime-$worker
mkdir "$stage"
tar -xzf "$study/source.tar.gz" -C "$stage"
package=$stage/experiments/vae/protenix_stability/hessian
mkdir -p "$package"
cp curvature.py trajectory.py fixed_length.py one_update.py "$package/"
if [[ "${5:-}" == "block-krylov16" ]]; then
    cp approximate.py "$package/"
fi
if [[ "${5:-}" == "block-krylov16" || "${5:-}" == "sgd-batch4" ]]; then
    cp batch_native.py "$package/"
fi
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1
echo "Starting ${options[*]} on $(hostname), worker $worker"
exec bash scripts/hpc/protenix_latent_run.sh /work3/s234818/latentmol/env/boltz311/bin/python \
    -m experiments.vae.protenix_stability.hessian.trajectory \
    --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
    --source-sha256 "$manifest" --block "$block" \
    --checkpoint "$sweep/checkpoint-000633116.pt" --design experiments/vae/protenix_stability/config.json \
    --native experiments/latent-design/protenix-vae/native-dtu.json --output "$output" "${options[@]}"
