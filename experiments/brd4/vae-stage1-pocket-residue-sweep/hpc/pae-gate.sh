#!/bin/bash
set -euo pipefail
out="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T104400Z-vae-residue-readouts-01"
scripts="$PWD/results/releases/20261202T104400Z-vae-residue-readouts-01-source"
grep -qF '"pae_status": "ok"' "$out/pae-smoke/pae.jsonl"
exec bash "$scripts/run-readouts.sh" pae
