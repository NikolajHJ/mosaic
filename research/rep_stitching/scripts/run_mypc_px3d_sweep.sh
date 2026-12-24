#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/px3d_catchup /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_px3d_sweep.log 2>&1

export APTS_ROOT=/opt/rep_stitching_20261220
export APTS_FIXTURES=/opt/rep_stitching_20261220/fixtures
export APTS_MSA_DIR=/opt/rep_stitching_20261220/msas
export OMP_NUM_THREADS=4

PX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
Q=/opt/rep_stitching_20261220/results/px3d_queue
RES=/opt/rep_stitching_20261220/results/px3d_catchup

for pair in \
  "v3_panel_4zzn_i25b_msa.json:px3d_4zzn_i25b_msa.json" \
  "v3_panel_21er_i25a_10k_msa.json:px3d_21er_i25a_10k_msa.json" \
  "v3_panel_36en_i26_xprot.json:px3d_36en_i26_xprot.json"
do
  IN="${pair%%:*}"
  OUT="${pair##*:}"
  if [ -f "$Q/$IN" ]; then
    echo "=== PX3D $IN -> $OUT $(date -u) ==="
    "$PX_PY" -u /opt/rep_stitching_20261220/mypc_protenix_full3d_audit.py \
      --panel-json "$Q/$IN" --output-json "$RES/$OUT" --n-cycle 4 --n-step 50 --seed 17
  fi
done
echo "MYPC_PX3D_SWEEP_DONE $(date -u)"
