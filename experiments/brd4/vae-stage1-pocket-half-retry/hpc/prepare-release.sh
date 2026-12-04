#!/bin/bash
# Stage a new source tree from the immutable fixed-rate comparison.
set -euo pipefail

run_id=${1:?Usage: bash prepare-release.sh RUN_ID from the DTU HPC checkout root}
if [[ ! "$run_id" =~ ^[0-9]{8}T[0-9]{6}Z-vae-half-retry-[0-9]+$ ]]; then
  printf 'Invalid run ID: %s\n' "$run_id" >&2
  exit 2
fi
experiment="experiments/brd4/vae-stage1-pocket-half-retry"
parent_id="20261126T102010Z-vae-lr-sweep-01"
parent_home="experiments/brd4/vae-stage1-pocket-lr-sweep"
parent="results/releases/$parent_id-source"
release="results/releases/$run_id-source"
attempt="results/brd4/vae-stage1-pocket-half-retry/$run_id"
parent_manifest="351b029909af97072f3804e5756cffd21410dae7dd501b0fdc10819a82af5f40"

test -f "$experiment/runs/$run_id/README.md"
test ! -e "$attempt"
printf '%s  %s\n' "$parent_manifest" "$parent/SOURCE.sha256" | sha256sum --check
mkdir "$release"
cp -a "$parent/." "$release/"
(cd "$release" && sha256sum --check --quiet SOURCE.sha256)

mkdir -p "$release/$experiment/configs" "$release/$experiment/hpc"
cp "$experiment/hpc/run-array.lsf" "$release/$experiment/hpc/"
cp "$experiment/configs/VAE.yaml" "$release/$experiment/configs/"
cp "$experiment/scripts/stage1-half-retry.patch" "$release/$experiment/"
patch --batch --forward --fuzz=0 -p1 -d "$release" < "$experiment/scripts/stage1-half-retry.patch"

"$release/.venv/bin/python" - "$release" "$parent_id" "$parent_home" "$experiment" "$attempt" <<'PY'
from pathlib import Path
import sys

import yaml

release = Path(sys.argv[1])
parent_id, parent_home, experiment, attempt = sys.argv[2:]
for arm, rate in (("lr-10", 10), ("lr-1", 1), ("lr-0p1", 0.1)):
    relative = Path("configs") / f"{arm}.yaml"
    original = yaml.safe_load((release / parent_home / relative).read_text(encoding="utf-8"))
    expected_output = f"../../../../results/brd4/vae-stage1-pocket-lr-sweep/{parent_id}/{arm}/stage1"
    if original["learning_rate"] != rate or original["output_dir"] != expected_output:
        raise ValueError(f"{arm}: sealed rate or output path differs from the fixed-rate sweep")
    original["output_dir"] = f"../../../../{attempt}/{arm}/stage1"
    path = release / experiment / relative
    path.write_text(yaml.safe_dump(original, sort_keys=False), encoding="utf-8")
    if (path.parent / original["output_dir"]).resolve() != (Path(attempt) / arm / "stage1").resolve():
        raise ValueError(f"{arm}: output does not resolve to the new attempt")
PY

bash -n "$release/$experiment/hpc/run-array.lsf"
(
  cd "$release"
  find src configs models tests experiments -type f -print0 | sort -z | xargs -0 sha256sum > SOURCE.sha256
)
archive="$release.tar.gz"
test ! -e "$archive"
tar --exclude='./.venv' --exclude='./cache' --exclude='./results' -czf "$archive" -C "$release" .
mkdir -p "$(dirname "$attempt")"
mkdir "$attempt"
sha256sum "$archive" "$release/SOURCE.sha256" > "$attempt/source.sha256"
cat "$attempt/source.sha256"
