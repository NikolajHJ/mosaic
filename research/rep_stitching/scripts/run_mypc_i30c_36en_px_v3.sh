#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter30c_36en_px_v3 /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_i30c_36en_px_v3.log 2>&1

export APTS_ROOT=/opt/rep_stitching_20261220
export APTS_COATI_DIR=/opt/rep_stitching_20261220/coati_assets
export APTS_PROTENIX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
export APTS_FIXTURES=/opt/rep_stitching_20261220/fixtures
export APTS_MSA_DIR=/opt/rep_stitching_20261220/msas
export OMP_NUM_THREADS=4

BZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
PX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
SCR=/opt/rep_stitching_20261220/scripts
WT=/opt/rep_stitching_20261220/wide_trunks
RES=/opt/rep_stitching_20261220/results/px3d_catchup
OUT=/opt/rep_stitching_20261220/results/v2_iter30c_36en_px_v3

echo "=== [MYPC] Step A: Protenix-3D on 21ER I29C 10kP $(date -u) ==="
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
  --panel-json "$RES/v3_panel_21er_i29c_10kp.json" \
  --output-json "$RES/px3d_21er_i29c_10kp.json" --n-cycle 4 --n-step 50 --seed 17

echo "=== [MYPC I30C] 2nd-Protein Reverse Cross-Oracle: ZERO-Boltz-2 Protenix Base MSA StitchV3 on Hard Flexible 36EN $(date -u) ==="
"$BZ_PY" -u "$SCR/v2_iter30b_protenix_v3_active.py" \
  --mode prefit-gpu --target 36en \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt "$WT/wide_trunks_36en_protenix_base.pt" \
  --arms-json "$SCR/arms_36en_i30c_px_v3.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUT" --tag 36en_i30c_px_v3

"$BZ_PY" -u "$SCR/v2_iter30b_protenix_v3_active.py" \
  --mode active --target 36en \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt "$WT/wide_trunks_36en_protenix_base.pt" \
  --arms-json "$SCR/arms_36en_i30c_px_v3.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUT" --tag 36en_i30c_px_v3 --rounds 3 --per-round 10

"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
  --panel-json "$OUT/v3_panel_36en_i30c_px_v3.json" \
  --output-json "$RES/px3d_36en_i30c_px_v3.json" --n-cycle 4 --n-step 50 --seed 17

echo "MYPC_I30C_36EN_PX_V3_DONE $(date -u)"
