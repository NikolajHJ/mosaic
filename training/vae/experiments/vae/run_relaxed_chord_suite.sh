#!/usr/bin/env bash
# One allocated GPU runs both frozen-search replay and decoder-only training.
set -euo pipefail
root=$1
checkpoint=$2
launcher=experiments/vae/run_checkpoint_comparison.sh
config=experiments/vae/epoch48-seven-round-generated-roundtrip.json

cd "$DBMOL_LOCAL_SOURCE"
export LATENTMOL_CPU_THREADS=2
LATENTMOL_EVALUATION_MODULE=experiments.vae.relaxed_chord_pilot bash "$launcher" \
    --config "$config" --checkpoint "$checkpoint" \
    --heldout "$root/heldout.json" --cases "$root/cases.json" \
    --independent "$root/seed42.jsonl" --output "$root/chord" --updates 64
LATENTMOL_EVALUATION_MODULE=experiments.vae.relaxed_step_projection bash "$launcher" \
    --config "$config" --checkpoint "$checkpoint" \
    --cases "$root/cases.json" --momentum-log "$root/seed42.jsonl" \
    --output "$root/projection.json" --prior-count 128
