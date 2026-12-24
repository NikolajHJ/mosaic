#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter29b_4zzn_pktsae /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_i29b_4zzn.log 2>&1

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
OUT=/opt/rep_stitching_20261220/results/v2_iter29b_4zzn_pktsae

echo "=== [MYPC I29B] 4ZZN Kinase MSA PktSAE (FullSoftDiv_h0.3 vs LocDel_MagPres) $(date -u) ==="
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode prefit-gpu --target 4zzn --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_4zzn_pocket_ml3_msa.pt" --arms-json "$SCR/arms_4zzn_i29b_pktsae.json" --out-dir "$OUT" --tag 4zzn_i29b_pktsae
"$BZ_PY" -u "$SCR/v2_iter17_v3_active.py" --mode active --target 4zzn --trunk-mode pocket --bank-pt "$SCR/coati_unpaired_50k.pt" --trunks-pt "$WT/wide_trunks_4zzn_pocket_ml3_msa.pt" --arms-json "$SCR/arms_4zzn_i29b_pktsae.json" --boltz-msa-dir /opt/rep_stitching_20261220/msas --out-dir "$OUT" --tag 4zzn_i29b_pktsae --rounds 3 --per-round 10
"$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py --panel-json "$OUT/v3_panel_4zzn_i29b_pktsae.json" --output-json "$RES/px3d_4zzn_i29b_pktsae.json" --n-cycle 4 --n-step 50 --seed 17
echo "MYPC_I29B_4ZZN_DONE $(date -u)"
