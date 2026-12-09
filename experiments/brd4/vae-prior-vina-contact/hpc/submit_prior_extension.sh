#!/bin/bash
set -euo pipefail

out="$PWD/results/brd4/vae-prior-vina-contact/20261204T113944Z-vae-prior-extra-9000-01"
worker="$PWD/results/releases/20261204T113944Z-vae-prior-extra-9000-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_prior_extension.sh"
previous="$PWD/results/brd4/vae-prior-vina-contact/20261204T113642Z-vae-seed41-matrix-01"
test -s "$previous/score-matrix.png" && test -s "$previous/all-scores.csv"
test ! -e "$out/jobs.txt"
sha256sum "$previous/score-matrix.png" "$previous/all-scores.csv" >> "$out/source-and-inputs.sha256"

submit() {
  local name=$1
  shift
  local job
  printf '%q ' bsub "$@" > "$out/$name.command"
  printf '\n' >> "$out/$name.command"
  bsub "$@" > "$out/$name.submission" 2>&1 || { cat "$out/$name.submission" >&2; return 1; }
  cat "$out/$name.submission" >&2
  job=$(sed -n 's/^Job <\([0-9][0-9]*\)>.*/\1/p' "$out/$name.submission")
  test -n "$job"
  printf '%s=%s\n' "$name" "$job" >> "$out/jobs.txt"
  printf '%s\n' "$job"
}

queue_group() {
  local label=$1 range=$2 accelerator=$3
  local dock
  dock=$(submit "dock_$label" -q hpc -J "mosaic-prior9k-dock-$label[$range]%40" \
    -W 1:00 -n 1 -R 'rusage[mem=4GB]' -o "$out/dock.%J.%I.out" -e "$out/dock.%J.%I.err" bash "$worker" dock)
  submit "predict_$label" -q "$accelerator" -J "mosaic-prior9k-predict-$label[$range]%8" \
    -w "done(${dock}[*])" -W 0:20 -n 4 -gpu 'num=1:mode=exclusive_process' \
    -R 'span[hosts=1] rusage[mem=10GB]' -o "$out/predict.%J.%I.out" -e "$out/predict.%J.%I.err" bash "$worker" predict
}

first=$(queue_group a 51-275 gpua100)
second=$(queue_group b 276-500 gpul40s)
submit matrix -q hpc -J mosaic-prior10k-matrix -W 0:12 -n 1 -R 'rusage[mem=5GB]' \
  -w "done($first) && done($second)" -o "$out/matrix.%J.out" -e "$out/matrix.%J.err" bash "$worker" matrix
