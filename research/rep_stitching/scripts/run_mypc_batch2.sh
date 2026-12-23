#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/results/v2_iter25c_21er_dual /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_batch2_px3d_dual.log 2>&1

export APTS_ROOT=/opt/rep_stitching_20261220
export APTS_COATI_DIR=/opt/rep_stitching_20261220/coati_assets
export APTS_BOLTZ_BIN=/opt/bachelor-research-20261022/venv-boltz/bin/boltz
export APTS_BOLTZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
export APTS_PROTENIX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
export APTS_BOLTZ_CACHE=/root/.boltz
export APTS_FIXTURES=/opt/rep_stitching_20261220/fixtures
export APTS_MSA_DIR=/opt/rep_stitching_20261220/msas
export OMP_NUM_THREADS=4

PX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
BZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
SCR=/opt/rep_stitching_20261220/scripts
RES=/opt/rep_stitching_20261220/results/px3d_catchup

echo "=== [MYPC BATCH 2] Phase 1: Protenix-3D Base v1.0.0 on 2P15 I23 & 21ER I23 $(date -u) ==="
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
  --panel-json "$RES/v3_panel_2p15_i23.json" \
  --output-json "$RES/px3d_2p15_i23.json" \
  --n-cycle 4 --n-step 50 --seed 17

"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
  --panel-json "$RES/v3_panel_21er_i23.json" \
  --output-json "$RES/px3d_21er_i23.json" \
  --n-cycle 4 --n-step 50 --seed 17
echo "MYPC_BATCH2_PHASE1_PX3D_DONE $(date -u)"

echo "=== [MYPC BATCH 2] Phase 2: Iter 25C Dual-Oracle Side-by-Side (Boltz-2 ML3 + Protenix Base MSA) on 21ER $(date -u) ==="
OUTD=/opt/rep_stitching_20261220/results/v2_iter25c_21er_dual
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" \
  --mode prefit-gpu --target 21er --trunk-mode blind \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_blind_ml3.pt \
  --trunks-px-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_protenix_base.pt \
  --arms-json "$SCR/arms_21er_i25c_dual_ml3_px.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUTD" --tag 21er_i25c_dual

"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" \
  --mode active --target 21er --trunk-mode blind \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_blind_ml3.pt \
  --trunks-px-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_protenix_base.pt \
  --arms-json "$SCR/arms_21er_i25c_dual_ml3_px.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUTD" --tag 21er_i25c_dual --rounds 3 --per-round 10
echo "MYPC_BATCH2_PHASE2_DUAL_DONE $(date -u)"

echo "=== [MYPC BATCH 2] Phase 3: Protenix-3D Audit on Iter 25C Dual-Oracle 21ER $(date -u) ==="
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
  --panel-json "$OUTD/v3_panel_21er_i25c_dual.json" \
  --output-json "$RES/px3d_21er_i25c_dual.json" \
  --n-cycle 4 --n-step 50 --seed 17
echo "MYPC_BATCH2_ALL_COMPLETE $(date -u)"
