#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter28a_2p15_mk12 /opt/rep_stitching_20261220/results/v2_iter28a_9tht_mk12 /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_i28a_mk12.log 2>&1

export APTS_ROOT=/opt/rep_stitching_20261220
export APTS_COATI_DIR=/opt/rep_stitching_20261220/coati_assets
export APTS_BOLTZ_BIN=/opt/bachelor-research-20261022/venv-boltz/bin/boltz
export APTS_BOLTZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
export APTS_BOLTZ_CACHE=/opt/bachelor-research-20261022/assets/boltz-cache
export APTS_FIXTURES=/opt/rep_stitching_20261220/fixtures
export APTS_MSA_DIR=/opt/rep_stitching_20261220/msas
export OMP_NUM_THREADS=4

BZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
PX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
SCR=/opt/rep_stitching_20261220/scripts
WT=/opt/rep_stitching_20261220/wide_trunks
RES=/opt/rep_stitching_20261220/results/px3d_catchup

echo "=== [MYPC I28A] Part 1: 2P15 MSA PktSAE min_keff=12 + alpha<=1 (Glued vs StackedBlocks) $(date -u) ==="
OUT2=/opt/rep_stitching_20261220/results/v2_iter28a_2p15_mk12
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 2p15 --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_2p15_pocket_ml3_msa.pt" --arms-json "$SCR/arms_2p15_i28a_mk12.json" --out-dir "$OUT2" --tag 2p15_i28a_mk12
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode active --target 2p15 --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_2p15_pocket_ml3_msa.pt" --arms-json "$SCR/arms_2p15_i28a_mk12.json" --boltz-msa-dir /opt/rep_stitching_20261220/msas --out-dir "$OUT2" --tag 2p15_i28a_mk12 --rounds 3 --per-round 10
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py --panel-json "$OUT2/v3_panel_2p15_i28a_mk12.json" --output-json "$RES/px3d_2p15_i28a_mk12.json" --n-cycle 4 --n-step 50 --seed 17
echo "MYPC_I28A_2P15_DONE $(date -u)"

echo "=== [MYPC I28A] Part 2: 9THT MSA PktSAE min_keff=12 + alpha<=1 (Glued vs StackedBlocks) $(date -u) ==="
OUT9=/opt/rep_stitching_20261220/results/v2_iter28a_9tht_mk12
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 9tht --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_9tht_pocket_ml3_msa.pt" --arms-json "$SCR/arms_9tht_i28a_mk12.json" --out-dir "$OUT9" --tag 9tht_i28a_mk12
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode active --target 9tht --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_9tht_pocket_ml3_msa.pt" --arms-json "$SCR/arms_9tht_i28a_mk12.json" --boltz-msa-dir /opt/rep_stitching_20261220/msas --out-dir "$OUT9" --tag 9tht_i28a_mk12 --rounds 3 --per-round 10
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py --panel-json "$OUT9/v3_panel_9tht_i28a_mk12.json" --output-json "$RES/px3d_9tht_i28a_mk12.json" --n-cycle 4 --n-step 50 --seed 17
echo "MYPC_I28A_ALL_DONE $(date -u)"
