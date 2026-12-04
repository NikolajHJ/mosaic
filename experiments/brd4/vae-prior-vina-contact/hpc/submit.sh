#!/bin/bash
set -euo pipefail

output="$PWD/results/brd4/vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01"
launcher="$PWD/results/releases/20261202T133926Z-vae-vina-contact-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run.sh"
set -o noclobber
submit() {
  local name=$1
  shift
  (set -x; bsub -cwd "$PWD" "$@") > "$output/$name-submission.txt" 2>&1 || {
    cat "$output/$name-submission.txt" >&2
    return 1
  }
  sed -n 's/^Job <\([0-9][0-9]*\)> is submitted.*/\1/p' "$output/$name-submission.txt"
}
sample=$(submit sample -q hpc -n 1 -R 'rusage[mem=4GB]' -W 01:00 \
  -J 'mosaic-vae-prior-vina[1-50]%32' -oo "$output/sample.%J.%I.out" -eo "$output/sample.%J.%I.err" bash "$launcher" sample)
test -n "$sample"
contact=$(submit contact -q gpuv100 -n 4 -R 'span[hosts=1] rusage[mem=12GB]' -gpu 'num=1:mode=exclusive_process' -W 00:25 \
  -w "done($sample)" -J 'mosaic-vae-prior-contact[1-5]' -oo "$output/contact.%J.%I.out" -eo "$output/contact.%J.%I.err" bash "$launcher" contact)
test -n "$contact"
plot=$(submit plot -q hpc -n 1 -R 'rusage[mem=2GB]' -W 00:10 \
  -w "done($contact)" -J mosaic-vae-prior-plots -oo "$output/plot.%J.out" -eo "$output/plot.%J.err" bash "$launcher" plot)
test -n "$plot"
printf 'sample %s\ncontact %s\nplot %s\n' "$sample" "$contact" "$plot" | tee "$output/jobs.txt"
date -u +%FT%TZ > "$output/submit-observed-utc.txt"

