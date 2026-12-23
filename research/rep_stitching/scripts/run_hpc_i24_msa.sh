#!/usr/bin/env bash
set -euo pipefail
TARGET="${1:?target required (e.g. 2p15 or 36en)}"
ARMS_JSON="${2:?arms json path required}"

export APTS_ROOT=/work3/s224177/stitching_mol_20261219/v2
export APTS_COATI_DIR=/work3/s224177/stitching_mol_20261219/v2/coati_assets
export APTS_FIXTURES=/work3/s224177/stitching_mol_20261219/v2/fixtures
export APTS_BOLTZ_BIN=/work3/s224177/overnight_20261217/scoring/envs/boltz/bin/boltz
export APTS_BOLTZ_PY=/work3/s224177/overnight_20261217/scoring/envs/boltz/bin/python
export APTS_BOLTZ_CACHE=/work3/s224177/overnight_20261217/scoring/cache/boltz
export APTS_MSA_DIR=/work3/s224177/stitching_mol_20261219/v2/msas
export OMP_NUM_THREADS=4

PY=/work3/s224177/overnight_20261217/scoring/envs/boltz/bin/python
cd "$APTS_ROOT"

BANK=data/coati_bank_50k/coati_unpaired_50k.pt
SMIS=data/coati_bank_50k/anchor_union_smiles.json
WT=data/wide_trunks
TRUNK_PT="$WT/wide_trunks_${TARGET}_pocket_ml3_msa.pt"
OUT="results/v2_iter24_${TARGET}_msa"
mkdir -p "$OUT"

if [ ! -f "$TRUNK_PT" ]; then
  echo "=== [I24-MSA ${TARGET}] Step 1: Extract 1,500-mol MSA ML3 [21,42,63] trunks ==="
  $PY -u scripts/v2_extract_multilayer_trunks.py \
    --mode extract-gpu --target "$TARGET" --trunk-mode pocket --layers 21 42 63 \
    --msa-dir msas --smiles-json "$SMIS" --max-rand 1000 \
    --preproc-dir "/tmp/preproc_ml3_msa_${TARGET}_$$" --out-dir "$WT" \
    --chunk-size 500 --threads 4 --num-workers 2 --on-the-fly --cleanup-preproc
  $PY -u scripts/v2_extract_multilayer_trunks.py \
    --mode merge --target "$TARGET" --trunk-mode pocket --layers 21 42 63 \
    --msa-dir msas --smiles-json "$SMIS" --max-rand 1000 \
    --preproc-dir "/tmp/preproc_ml3_msa_${TARGET}_$$" --out-dir "$WT" --chunk-size 500
fi

echo "=== [I24-MSA ${TARGET}] Step 2: Held-out Bridge Diag (MSA vs NoMSA) ==="
$PY -u scripts/v2_iter23_fullsoft_diag.py \
  --bank-pt "$BANK" \
  --targets "${TARGET}_msa:${TRUNK_PT}" \
  --n-list 256 1000 \
  --output-json "$OUT/iter24_msa_diag_${TARGET}.json"

echo "=== [I24-MSA ${TARGET}] Step 3: Prefit-GPU + Active 3-Arm MSA Closed Loop ==="
$PY -u scripts/v2_iter17_v3_active.py \
  --mode prefit-gpu --target "$TARGET" --trunk-mode pocket \
  --bank-pt "$BANK" --trunks-pt "$TRUNK_PT" \
  --arms-json "$ARMS_JSON" --out-dir "$OUT" --tag "${TARGET}_i24_msa" --boltz-msa-dir msas

$PY -u scripts/v2_iter17_v3_active.py \
  --mode active --target "$TARGET" --trunk-mode pocket \
  --bank-pt "$BANK" --trunks-pt "$TRUNK_PT" \
  --arms-json "$ARMS_JSON" --out-dir "$OUT" --tag "${TARGET}_i24_msa" \
  --boltz-msa-dir msas --rounds 3 --per-round 10

echo "ALL_I24_MSA_${TARGET}_COMPLETE"
