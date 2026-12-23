#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_px3d_wave3.log 2>&1

PX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
RES=/opt/rep_stitching_20261220/results/px3d_catchup

for tag in 36en_i25b_pktsae 9tht_i24_msa 2p15_i24_msa; do
  echo "=== [MYPC PX3D WAVE 3] $tag $(date -u) ==="
  "$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
    --panel-json "$RES/v3_panel_${tag}.json" \
    --output-json "$RES/px3d_${tag}.json" \
    --n-cycle 4 --n-step 50 --seed 17
done
echo "MYPC_PX3D_WAVE3_ALL_DONE $(date -u)"
