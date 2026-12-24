#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter30b_21er_px_v3 /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_i30b_21er_px_v3.log 2>&1

export APTS_ROOT=/opt/rep_stitching_20261220
export APTS_COATI_DIR=/opt/rep_stitching_20261220/coati_assets
export APTS_PROTENIX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
export APTS_FIXTURES=/opt/rep_stitching_20261220/fixtures
export APTS_MSA_DIR=/opt/rep_stitching_20261220/msas
export OMP_NUM_THREADS=4

BZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
SCR=/opt/rep_stitching_20261220/scripts
WT=/opt/rep_stitching_20261220/wide_trunks
OUT=/opt/rep_stitching_20261220/results/v2_iter30b_21er_px_v3

echo "=== [MYPC I30B] Reverse Cross-Oracle: ZERO-Boltz-2 Protenix Base MSA StitchV3 on 21ER $(date -u) ==="
"$BZ_PY" -u "$SCR/v2_iter30b_protenix_v3_active.py" \
  --mode prefit-gpu --target 21er \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt "$WT/wide_trunks_21er_protenix_base.pt" \
  --arms-json "$SCR/arms_21er_i30b_px_v3.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUT" --tag 21er_i30b_px_v3

"$BZ_PY" -u "$SCR/v2_iter30b_protenix_v3_active.py" \
  --mode active --target 21er \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt "$WT/wide_trunks_21er_protenix_base.pt" \
  --arms-json "$SCR/arms_21er_i30b_px_v3.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUT" --tag 21er_i30b_px_v3 --rounds 3 --per-round 10

echo "MYPC_I30B_21ER_PX_V3_DONE $(date -u)"
