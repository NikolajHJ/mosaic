#!/usr/bin/env bash
set -euo pipefail
mkdir -p /workspace/v2/results/v2_iter25a_21er_10k_msa /workspace/v2/data/wide_trunks /tmp/boltz_cache
exec > /workspace/v2/iter25a_pod3_l40s.log 2>&1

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
OUT=/workspace/v2/results/v2_iter25a_21er_10k_msa

echo "=== [POD3-L40S] Part 1: Extract 10,500-mol MSA ML3 [21,42,63] trunks on Post-Cutoff 21ER ==="
date
python3 -u "$SCR/v2_extract_multilayer_trunks.py" \
  --mode extract-gpu --target 21er --trunk-mode blind --layers 21 42 63 \
  --smiles-json "$SMIS" --max-rand 10000 \
  --preproc-dir /tmp/preproc_21er_10k_msa --out-dir "$WT" \
  --chunk-size 500 --threads 14 --num-workers 4 \
  --on-the-fly --cleanup-preproc --msa-dir /workspace/v2/msas

python3 -u "$SCR/v2_extract_multilayer_trunks.py" \
  --mode merge --target 21er --trunk-mode blind --layers 21 42 63 \
  --smiles-json "$SMIS" --max-rand 10000 \
  --preproc-dir /tmp/preproc_21er_10k_msa --out-dir "$WT" \
  --chunk-size 500 --msa-dir /workspace/v2/msas
echo "POD3_I25A_21ER_10K_TRUNKS_DONE"
date

echo "=== [POD3-L40S] Part 2: 21ER 10k MSA Scaling Diagnostic (N=256, 1000, 3000, 10000) ==="
python3 -u "$SCR/v2_iter23_fullsoft_diag.py" \
  --bank-pt "$BANK" \
  --targets "21er_msa:$WT/wide_trunks_21er_blind_ml3_msa.pt" \
  --n-list 256 1000 3000 10000 \
  --output-json "$OUT/iter25a_21er_10k_msa_diag.json"

echo "=== [POD3-L40S] Part 3: Prefit-GPU + 8-Arm Active MSA Closed-Loop (N=256..10,000) ==="
python3 -u "$SCR/v2_iter17_v3_active.py" \
  --mode prefit-gpu --target 21er --trunk-mode blind \
  --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_21er_blind_ml3_msa.pt" \
  --arms-json "$SCR/arms_21er_i25a_10k_msa.json" \
  --cold-seeds-json /workspace/v2/data/cold_seeds_21er.json \
  --out-dir "$OUT" --tag 21er_i25a_10k_msa

python3 -u "$SCR/v2_iter17_v3_active.py" \
  --mode active --target 21er --trunk-mode blind \
  --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_21er_blind_ml3_msa.pt" \
  --arms-json "$SCR/arms_21er_i25a_10k_msa.json" \
  --cold-seeds-json /workspace/v2/data/cold_seeds_21er.json \
  --boltz-msa-dir /workspace/v2/msas \
  --out-dir "$OUT" --tag 21er_i25a_10k_msa --rounds 3 --per-round 10

echo "ALL_POD3_ITER25A_COMPLETE"
date
