#!/usr/bin/env bash
set -euo pipefail
out=${1:?output directory required}
prior=${2:-}
prep=${3:-}
submit() {
  local response
  response=$(bsub "$@")
  printf '%s\n' "$response" | tee -a "$out/submission.txt" >&2
  sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' <<< "$response"
}
if [[ -z "$prep" ]]; then
  prep=$(submit -q hpc -J 'chembl35-prep[1-19]%4' -n 1 -R 'rusage[mem=6GB]' -W 2:00 \
    -o "$out/prep.%J.%I.out" -e "$out/prep.%J.%I.err" bash "$out/source/run.sh" "$out" prepare)
fi
[[ -n "$prep" ]]
plan=$(submit -q hpc -J chembl35-padded-plan -n 1 -R 'rusage[mem=3GB]' -W 0:10 \
  -w "numended($prep, == 19)" -o "$out/plan.%J.out" -e "$out/plan.%J.err" bash "$out/source/run.sh" "$out" plan "$prior")
[[ -n "$plan" ]]
protenix=$(submit -q gpua100 -J 'chembl35-padded-base[1-5]' -n 4 -gpu 'num=1:mode=exclusive_process' \
  -R 'span[hosts=1] rusage[mem=12GB]' -W 4:00 -w "done($plan)" \
  -o "$out/protenix.%J.%I.out" -e "$out/protenix.%J.%I.err" bash "$out/source/run.sh" "$out" protenix)
[[ -n "$protenix" ]]
boltz=$(submit -q gpua100 -J 'chembl35-padded-boltz[1-5]' -n 4 -gpu 'num=1:mode=exclusive_process' \
  -R 'span[hosts=1] rusage[mem=8GB]' -W 3:00 -w "done($plan)" \
  -o "$out/boltz.%J.%I.out" -e "$out/boltz.%J.%I.err" bash "$out/source/run.sh" "$out" boltz)
[[ -n "$boltz" ]]
collect=$(submit -q hpc -J chembl35-padded-collect -n 1 -R 'rusage[mem=4GB]' -W 0:15 \
  -w "numended($protenix, == 5) && numended($boltz, == 5)" \
  -o "$out/collect.%J.out" -e "$out/collect.%J.err" bash "$out/source/run.sh" "$out" collect)
[[ -n "$collect" ]]
printf 'prep=%s\nplan=%s\nprotenix=%s\nboltz=%s\ncollect=%s\n' "$prep" "$plan" "$protenix" "$boltz" "$collect" | tee "$out/jobs.txt"
