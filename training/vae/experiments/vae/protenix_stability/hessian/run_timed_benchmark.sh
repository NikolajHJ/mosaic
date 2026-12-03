#!/usr/bin/env bash
set -euo pipefail
: "${LSB_JOBID:?Requires an allocated GPU}"
: "${LSB_JOBINDEX:?Requires a method index}"
root=$1
output=$2
manifest=$3
scorer=$4
mode=${5:-comparison}
study=$HOME/dbmol-control/protenix-vae-stability-20261126a
sweep=$HOME/dbmol-control/protenix-vae-lr-sweep-20261126a
seven=$HOME/dbmol-control/protenix-vae-seven-replay-20261126a
methods=(rank16 dense sgd)
[[ "$LSB_JOBINDEX" =~ ^[1-3]$ ]]
method=${methods[$LSB_JOBINDEX-1]}
block=$sweep/run/arm-07/arms/latent/raw-blocks/states-000000-000099.npz
reference=/work3/s234818/mosaic/runs/20261128-vae-backtrack60-01
options=(--updates 100)
if [[ "$mode" == "alternatives" ]]; then
    [[ "$scorer" == "protenix" && "$LSB_JOBINDEX" =~ ^[12]$ ]]
    methods=(lbfgs rank16-reuse)
    method=${methods[$LSB_JOBINDEX-1]}
    output=$output/$method
elif [[ "$mode" == "serial" ]]; then
    [[ "$scorer" == "nesso" && "$LSB_JOBINDEX" =~ ^[12]$ ]]
    output=$output/$method
    options+=(--batch-width 1)
elif [[ "$mode" == "replication" || "$mode" == "joint" ]]; then
    seeds=(18 23 29)
    index=$LSB_JOBINDEX
    seed=${seeds[$index-1]}
    method=$6
    width=$7
    if [[ "$mode" == "joint" ]]; then
        [[ "$scorer" == "joint" && "$method" == "paired" && "$width" == 1 ]]
    else
        [[ "$scorer" == "nesso" ]]
        [[ "$method" == "rank16" && "$width" =~ ^[12]$ || "$method" == "sgd" && "$width" == 1 ]]
    fi
    block=$root/founders/initial-$index.npz
    reference=/work3/s234818/mosaic/runs/20261129-vae-backtrack60-multistart-01/initial-$index
    output=$output/seed-$seed/$method
    options+=(--batch-width "$width" --founders "$root/founders/founders.json" --founder-index "$index")
    if [[ "$width" == 2 ]]; then
        options+=(--serial-on-batch-oom)
    fi
elif [[ "$mode" == "standard" ]]; then
    seeds=(17 18 29)
    seed=${seeds[$LSB_JOBINDEX-1]}
    method=$6
    [[ "$method" =~ ^(sgd|dense|rank16)$ ]]
    [[ "$scorer" == "nesso" ]]
    output=$output/nesso100/seed-$seed/$method
    options=(--updates 100 --batch-width 2)
    if [[ "$seed" != 17 ]]; then
        index=1
        [[ "$seed" == 18 ]] || index=3
        block=$root/founders/initial-$index.npz
        reference=/work3/s234818/mosaic/runs/20261129-vae-backtrack60-multistart-01/initial-$index
        options+=(--founders "$root/founders/founders.json" --founder-index "$index")
    fi
else
    [[ "$mode" == "comparison" || "$mode" == "timed" ]]
    output=$output/$scorer/$method
fi
cd "$root"
printf '%s  %s\n' "$manifest" sources.sha256 | sha256sum -c -
sha256sum -c sources.sha256
printf '%s  %s\n' 3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc "$study/source.tar.gz" | sha256sum -c -
exec 9>"$root/$scorer-$mode-$method-$LSB_JOBINDEX.lock"
flock -n 9 || { echo "Another job owns this optimizer" >&2; exit 1; }
stage=$root/runtime-$LSB_JOBID-$LSB_JOBINDEX
mkdir "$stage"
tar -xzf "$study/source.tar.gz" -C "$stage"
package=$stage/experiments/vae/protenix_stability/hessian
mkdir -p "$package"
cp approximate.py batch_native.py curvature.py one_update.py timed_benchmark.py trajectory.py "$package/"
if [[ "$mode" == "alternatives" ]]; then
    cp timed_directions.py "$package/"
fi
extra=()
if [[ "$scorer" == "nesso" || "$scorer" == "joint" ]]; then
    export COMBINED_NESSO_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    printf '%s  %s\n' f9732f23f68483423e4059f80f56753a63dbf28b14f1a5d1ea65229be6aafaf4 "$seven/source.tar.gz" | sha256sum -c -
    tar -xzf "$seven/source.tar.gz" -C "$stage" nesso_runtime experiments/vae/protenix_stability/ensemble_replay.py
    cp timed_nesso.py "$package/"
    if [[ "$scorer" == "joint" ]]; then
        cp joint_benchmark.py "$package/"
    fi
    nesso=$stage/nesso_runtime/experiments/latent-design/direct-jump
    mv "$nesso/combined_nesso_worker.py" "$nesso/_archived_nesso_worker.py"
    cp timed_nesso_native.py "$nesso/combined_nesso_worker.py"
    extra=(--nesso-runtime "$stage/nesso_runtime" --nesso-plan "$root/nesso-plan.json" --reference "$reference")
fi
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1
exec bash scripts/hpc/protenix_latent_run.sh /work3/s234818/latentmol/env/boltz311/bin/python \
    -m experiments.vae.protenix_stability.hessian.timed_benchmark \
    --plan "$study/plan.json" --plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b \
    --source-sha256 "$manifest" --checkpoint "$sweep/checkpoint-000633116.pt" \
    --block "$block" --rate-plan "$root/backtracked-rate-plan.json" \
    --design experiments/vae/protenix_stability/config.json --native experiments/latent-design/protenix-vae/native-dtu.json \
    --output "$output" --scorer "$scorer" --method "$method" "${options[@]}" "${extra[@]}"
