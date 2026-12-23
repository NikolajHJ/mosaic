#!/usr/bin/env bash
set -euo pipefail
mkdir -p /workspace/v2/results/v2_iter25b_36en_pktsae /workspace/v2/results/v2_iter25b_4zzn_msa /workspace/v2/data/wide_trunks
exec > /workspace/v2/iter25b_pod2_a40.log 2>&1

export APTS_ROOT=/workspace/v2
export APTS_COATI_DIR=/workspace/v2/coati_assets
export APTS_BOLTZ_BIN=$(which boltz)
export APTS_BOLTZ_PY=$(which python3)
export APTS_BOLTZ_CACHE=/tmp/boltz_cache
export APTS_FIXTURES=/workspace/v2/fixtures
export APTS_MSA_DIR=/workspace/v2/msas
export OMP_NUM_THREADS=4

BANK=/workspace/v2/data/coati_bank_50k/coati_unpaired_50k.pt
SMIS=/workspace/v2/scripts/anchor_union_smiles.json
[ -f "$SMIS" ] || SMIS=/workspace/v2/data/coati_bank_50k/anchor_union_smiles.json
WT=/workspace/v2/data/wide_trunks
SCR=/workspace/v2/scripts

echo "=== [POD2-A40 I25B] Part 1: 36EN KRas Switch-II MSA + Target-Pocket pkt_ipsae (3 arms) ==="
date
OUT36=/workspace/v2/results/v2_iter25b_36en_pktsae
python3 -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 36en --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_36en_pocket_ml3_msa.pt" --arms-json "$SCR/arms_36en_i25b_pktipsae.json" --out-dir "$OUT36" --tag 36en_i25b_pktsae
python3 -u "$SCR/v2_iter17_v3_active.py" --mode active --target 36en --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_36en_pocket_ml3_msa.pt" --arms-json "$SCR/arms_36en_i25b_pktipsae.json" --boltz-msa-dir /workspace/v2/msas --out-dir "$OUT36" --tag 36en_i25b_pktsae --rounds 3 --per-round 10
echo "POD2_I25B_36EN_PKTSAE_DONE"
date

echo "=== [POD2-A40 I25B] Part 2: Extract 1,500-mol MSA ML3 [21,42,63] trunks for 4ZZN ==="
python3 -u "$SCR/v2_extract_multilayer_trunks.py" \
  --mode extract-gpu --target 4zzn --trunk-mode pocket --layers 21 42 63 \
  --smiles-json "$SMIS" --max-rand 1000 \
  --preproc-dir /tmp/preproc_4zzn_ml3_msa --out-dir "$WT" \
  --chunk-size 500 --threads 8 --num-workers 2 \
  --on-the-fly --cleanup-preproc --msa-dir /workspace/v2/msas

python3 -u "$SCR/v2_extract_multilayer_trunks.py" \
  --mode merge --target 4zzn --trunk-mode pocket --layers 21 42 63 \
  --smiles-json "$SMIS" --max-rand 1000 \
  --preproc-dir /tmp/preproc_4zzn_ml3_msa --out-dir "$WT" \
  --chunk-size 500 --msa-dir /workspace/v2/msas
echo "POD2_I25B_4ZZN_MSA_TRUNKS_DONE"
date

echo "=== [POD2-A40 I25B] Part 3: 4ZZN Kinase MSA Active Closed-Loop (3 arms: LocDel, FullSoftDiv h=0.3, BankKalmanDiv16) ==="
OUT4Z=/workspace/v2/results/v2_iter25b_4zzn_msa
python3 -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 4zzn --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_4zzn_pocket_ml3_msa.pt" --arms-json "$SCR/arms_4zzn_i25b_msa.json" --out-dir "$OUT4Z" --tag 4zzn_i25b_msa
python3 -u "$SCR/v2_iter17_v3_active.py" --mode active --target 4zzn --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_4zzn_pocket_ml3_msa.pt" --arms-json "$SCR/arms_4zzn_i25b_msa.json" --boltz-msa-dir /workspace/v2/msas --out-dir "$OUT4Z" --tag 4zzn_i25b_msa --rounds 3 --per-round 10
echo "ALL_POD2_ITER25B_COMPLETE"
date
