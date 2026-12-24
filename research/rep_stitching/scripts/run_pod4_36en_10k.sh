#!/usr/bin/env bash
set -euo pipefail
mkdir -p /workspace/v2/results/v2_iter30a_36en_10k_msa /workspace/v2/data/wide_trunks /tmp/boltz_cache
exec > /workspace/v2/iter30a_pod4_36en_10k.log 2>&1

export APTS_ROOT=/workspace/v2
export APTS_COATI_DIR=/workspace/v2/coati_assets
export APTS_BOLTZ_BIN=$(which boltz)
export APTS_BOLTZ_PY=$(which python3)
export APTS_BOLTZ_CACHE=/tmp/boltz_cache
export APTS_FIXTURES=/workspace/v2/fixtures
export APTS_MSA_DIR=/workspace/v2/msas
export OMP_NUM_THREADS=4

BANK=/workspace/v2/data/coati_bank_50k/coati_unpaired_50k.pt
SMIS=/workspace/v2/data/coati_bank_50k/anchor_union_smiles.json
WT=/workspace/v2/data/wide_trunks
SCR=/workspace/v2/scripts
OUT=/workspace/v2/results/v2_iter30a_36en_10k_msa

echo "=== [POD4] Part 1: Extract 10,500-mol MSA ML3 [21,42,63] trunks on Post-Cutoff Flexible 36EN (KRas Switch-II) ==="
date
python3 -u "$SCR/v2_extract_multilayer_trunks.py" \
  --mode extract-gpu --target 36en --trunk-mode pocket --layers 21 42 63 \
  --smiles-json "$SMIS" --max-rand 10000 \
  --preproc-dir /tmp/preproc_36en_10k_msa --out-dir "$WT" \
  --chunk-size 500 --threads 16 --num-workers 4 \
  --on-the-fly --cleanup-preproc --msa-dir /workspace/v2/msas

python3 -u "$SCR/v2_extract_multilayer_trunks.py" \
  --mode merge --target 36en --trunk-mode pocket --layers 21 42 63 \
  --smiles-json "$SMIS" --max-rand 10000 \
  --preproc-dir /tmp/preproc_36en_10k_msa --out-dir "$WT" \
  --chunk-size 500 --msa-dir /workspace/v2/msas
echo "POD4_I30A_36EN_10K_TRUNKS_DONE"
date

echo "=== [POD4] Part 2: 36EN 10k MSA Scaling Diagnostic (N=256, 1000, 3000, 10000) ==="
python3 -u "$SCR/v2_iter23_fullsoft_diag.py" \
  --bank-pt "$BANK" \
  --targets "36en_msa:$WT/wide_trunks_36en_pocket_ml3_msa.pt" \
  --n-list 256 1000 3000 10000 \
  --output-json "$OUT/iter30a_36en_10k_msa_diag.json"

echo "=== [POD4] Part 3: Prefit-GPU + 4-Arm Active MSA PktSAE Closed-Loop (N=3,000 & 10,000) ==="
python3 -u "$SCR/v2_iter17_v3_active.py" \
  --mode prefit-gpu --target 36en --trunk-mode pocket \
  --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_36en_pocket_ml3_msa.pt" \
  --arms-json "$SCR/arms_36en_i30a_10k_msa.json" \
  --out-dir "$OUT" --tag 36en_i30a_10k_msa

python3 -u "$SCR/v2_iter17_v3_active.py" \
  --mode active --target 36en --trunk-mode pocket \
  --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_36en_pocket_ml3_msa.pt" \
  --arms-json "$SCR/arms_36en_i30a_10k_msa.json" \
  --boltz-msa-dir /workspace/v2/msas \
  --out-dir "$OUT" --tag 36en_i30a_10k_msa --rounds 3 --per-round 10

echo "ALL_POD4_ITER30A_COMPLETE"
date
