#!/usr/bin/env bash
set -euo pipefail
mkdir -p /workspace/v2/results/v2_iter23_36en /workspace/v2/results/v2_iter23_2p15 /workspace/v2/results/v2_iter23_21er
exec > /workspace/v2/iter23_pod2_a40.log 2>&1

export APTS_ROOT=/workspace/v2
export APTS_COATI_DIR=/workspace/v2/coati_assets
export APTS_BOLTZ_BIN=$(which boltz)
export APTS_BOLTZ_PY=$(which python3)
export APTS_BOLTZ_CACHE=/tmp/boltz_cache
export APTS_FIXTURES=/workspace/v2/fixtures
export APTS_MSA_DIR=/workspace/v2/msas
export OMP_NUM_THREADS=4

BANK=/workspace/v2/data/coati_bank_50k/coati_unpaired_50k.pt
WT=/workspace/v2/data/wide_trunks
SCR=/workspace/v2/scripts

echo "=== [POD2-A40] Part 1: Iter 23 36EN KRas Switch-II (6 arms: FullSoft a=0/0.3_lin/h0.3_bayes/1.0 + OwnKDE h0.7 + LocDel) ==="
OUT36=/workspace/v2/results/v2_iter23_36en
python3 -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 36en --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_36en_pocket_ml3.pt" --arms-json "$SCR/arms_36en_i23_fullsoft.json" --out-dir "$OUT36" --tag 36en_i23
python3 -u "$SCR/v2_iter17_v3_active.py" --mode active --target 36en --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_36en_pocket_ml3.pt" --arms-json "$SCR/arms_36en_i23_fullsoft.json" --out-dir "$OUT36" --tag 36en_i23 --rounds 3 --per-round 10
echo "POD2_I23_36EN_COMPLETE"

echo "=== [POD2-A40] Part 2A: Extract 1,500-mol ML3 [21,42,63] trunks for 2P15 + Diag ==="
python3 -u "$SCR/v2_extract_multilayer_trunks.py" --mode extract-gpu --target 2p15 --trunk-mode pocket --layers 21 42 63 --smiles-json "$SCR/anchor_union_smiles.json" --max-rand 1000 --preproc-dir /tmp/preproc_ml3_2p15 --out-dir "$WT" --chunk-size 500 --threads 8 --num-workers 2 --on-the-fly --cleanup-preproc
python3 -u "$SCR/v2_extract_multilayer_trunks.py" --mode merge --target 2p15 --trunk-mode pocket --layers 21 42 63 --smiles-json "$SCR/anchor_union_smiles.json" --max-rand 1000 --preproc-dir /tmp/preproc_ml3_2p15 --out-dir "$WT" --chunk-size 500
python3 -u "$SCR/v2_iter23_fullsoft_diag.py" --bank-pt "$BANK" --targets "2p15:$WT/wide_trunks_2p15_pocket_ml3.pt" --n-list 256 1000 --output-json /workspace/v2/results/iter23_fullsoft_diag_2p15.json

echo "=== [POD2-A40] Part 2B: Iter 23 2P15 Flexible Pocket (7 arms) ==="
OUT2P=/workspace/v2/results/v2_iter23_2p15
python3 -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 2p15 --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_2p15_pocket_ml3.pt" --arms-json "$SCR/arms_2p15_i23_fullsoft.json" --out-dir "$OUT2P" --tag 2p15_i23
python3 -u "$SCR/v2_iter17_v3_active.py" --mode active --target 2p15 --trunk-mode pocket --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_2p15_pocket_ml3.pt" --arms-json "$SCR/arms_2p15_i23_fullsoft.json" --out-dir "$OUT2P" --tag 2p15_i23 --rounds 3 --per-round 10
echo "POD2_I23_2P15_COMPLETE"

echo "=== [POD2-A40] Part 3: Iter 23 21ER Post-Cutoff Rigid Pocket (5 arms) ==="
OUT21=/workspace/v2/results/v2_iter23_21er
python3 -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 21er --trunk-mode blind --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_21er_blind_ml3.pt" --arms-json "$SCR/arms_21er_i23_fullsoft.json" --cold-seeds-json /workspace/v2/data/cold_seeds_21er.json --out-dir "$OUT21" --tag 21er_i23
python3 -u "$SCR/v2_iter17_v3_active.py" --mode active --target 21er --trunk-mode blind --bank-pt "$BANK" --trunks-pt "$WT/wide_trunks_21er_blind_ml3.pt" --arms-json "$SCR/arms_21er_i23_fullsoft.json" --cold-seeds-json /workspace/v2/data/cold_seeds_21er.json --out-dir "$OUT21" --tag 21er_i23 --rounds 3 --per-round 10
echo "ALL_POD2_ITER23_COMPLETE"
