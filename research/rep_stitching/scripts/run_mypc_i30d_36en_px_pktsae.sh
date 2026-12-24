#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter30d_36en_px_pktsae /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_i30d_36en_px_pktsae.log 2>&1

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
OUT=/opt/rep_stitching_20261220/results/v2_iter30d_36en_px_pktsae

echo "=== [MYPC I30D] 36EN Reverse Cross-Oracle WITH Protenix PktSAE (ZERO Boltz-2!) $(date -u) ==="
"$BZ_PY" -u "$SCR/v2_iter30b_protenix_v3_active.py" \
  --mode prefit-gpu --target 36en \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt "$WT/wide_trunks_36en_protenix_base.pt" \
  --arms-json "$SCR/arms_36en_i30d_px_pktsae.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUT" --tag 36en_i30d_px_pktsae

"$BZ_PY" -u "$SCR/v2_iter30b_protenix_v3_active.py" \
  --mode active --target 36en \
  --bank-pt "$SCR/coati_unpaired_50k.pt" \
  --trunks-pt "$WT/wide_trunks_36en_protenix_base.pt" \
  --arms-json "$SCR/arms_36en_i30d_px_pktsae.json" \
  --cold-seeds-json "$SCR/cold_seeds_21er.json" \
  --out-dir "$OUT" --tag 36en_i30d_px_pktsae --rounds 3 --per-round 10

"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
  --panel-json "$OUT/v3_panel_36en_i30d_px_pktsae.json" \
  --output-json "$RES/px3d_36en_i30d_px_pktsae.json" --n-cycle 4 --n-step 50 --seed 17

echo "=== [MYPC] Bonus: Extract 1,500-anchor MSA Protenix Base trunks on 2P15 (Nuclear Receptor) $(date -u) ==="
"$PX_PY" -u "$SCR/v2_extract_wide_protenix_trunks.py" \
  --mode extract-wide --target 2p15 --n-cycle 1 --seed 17 \
  --msa-dir /opt/rep_stitching_20261220/msas \
  --smiles-json "$SCR/anchor_union_smiles.json" \
  --out-dir "$WT" --n-train 1000 --chunk-size 250
ls -lh "$WT/wide_trunks_2p15_protenix_base.pt"
echo "MYPC_I30D_AND_2P15_PX_DONE $(date -u)"
