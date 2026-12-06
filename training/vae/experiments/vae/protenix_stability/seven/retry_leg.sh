#!/usr/bin/env bash
# Acquire only scorers without results from the first allocation.
set -euo pipefail
original=$1
retry=$2
plan_sha=$3
checkpoint=$4
python=/work3/s234818/latentmol/env/boltz311/bin/python
runroot=$retry/runs
mkdir -p "$runroot"
failed=0
for model in mini_default base_v1 mini_esm boltz_affinity; do
    printf 'Starting %s\n' "$model"
    if ! bash scripts/hpc/protenix_latent_run.sh "$python" \
           -m experiments.vae.protenix_stability.seven.run_panel \
           --model "$model" --plan "$original/plan.json" --plan-sha256 "$plan_sha" \
           --cases "$original/cases.json" --checkpoint "$checkpoint" \
           --native experiments/latent-design/protenix-vae/native-dtu.json \
           --output "$runroot/$model" > "$runroot/$model.stdout" 2> "$runroot/$model.stderr"; then
        printf 'Scorer %s failed. See its receipt and stderr.\n' "$model" >&2
        failed=1
    fi
done
exit "$failed"
