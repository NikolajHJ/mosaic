#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter26b_2p15_step /opt/rep_stitching_20261220/results/v2_iter26b_9tht_step /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_i26b_step.log 2>&1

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

echo "=== [MYPC I26B] Part 1: 2P15 MSA PktSAE FullSoftDiv (a=0.3_Lin vs a=0.0) $(date -u) ==="
OUT2=/opt/rep_stitching_20261220/results/v2_iter26b_2p15_step
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 2p15 --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_2p15_pocket_ml3_msa.pt" --arms-json "$SCR/arms_2p15_i26b_step.json" --out-dir "$OUT2" --tag 2p15_i26b_step
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode active --target 2p15 --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_2p15_pocket_ml3_msa.pt" --arms-json "$SCR/arms_2p15_i26b_step.json" --boltz-msa-dir /opt/rep_stitching_20261220/msas --out-dir "$OUT2" --tag 2p15_i26b_step --rounds 3 --per-round 10
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py --panel-json "$OUT2/v3_panel_2p15_i26b_step.json" --output-json "$RES/px3d_2p15_i26b_step.json" --n-cycle 4 --n-step 50 --seed 17
echo "MYPC_I26B_2P15_DONE $(date -u)"

echo "=== [MYPC I26B] Part 2: 9THT MSA PktSAE FullSoftDiv (a=0.3_Lin vs a=0.0) $(date -u) ==="
OUT9=/opt/rep_stitching_20261220/results/v2_iter26b_9tht_step
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 9tht --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_9tht_pocket_ml3_msa.pt" --arms-json "$SCR/arms_9tht_i26b_step.json" --out-dir "$OUT9" --tag 9tht_i26b_step
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode active --target 9tht --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_9tht_pocket_ml3_msa.pt" --arms-json "$SCR/arms_9tht_i26b_step.json" --boltz-msa-dir /opt/rep_stitching_20261220/msas --out-dir "$OUT9" --tag 9tht_i26b_step --rounds 3 --per-round 10
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py --panel-json "$OUT9/v3_panel_9tht_i26b_step.json" --output-json "$RES/px3d_9tht_i26b_step.json" --n-cycle 4 --n-step 50 --seed 17
echo "MYPC_I26B_ALL_DONE $(date -u)"
