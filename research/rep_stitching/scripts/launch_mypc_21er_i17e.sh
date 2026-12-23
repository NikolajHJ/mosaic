#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter17e_21er /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_21er_i17e.log 2>&1

export APTS_ROOT=/opt/rep_stitching_20261220
export APTS_COATI_DIR=/opt/rep_stitching_20261220/coati_assets
export APTS_BOLTZ_BIN=/opt/bachelor-research-20261022/venv-boltz/bin/boltz
export APTS_BOLTZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
export APTS_BOLTZ_CACHE=/opt/bachelor-research-20261022/assets/boltz-cache
export APTS_FIXTURES=/opt/bachelor-latent-study-20261217
export APTS_PROTENIX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
export APTS_MSA_DIR=/opt/rep_stitching_20261220/msas
export OMP_NUM_THREADS=4

PY_BOLTZ=/opt/bachelor-research-20261022/venv-boltz/bin/python
OUT=/opt/rep_stitching_20261220/results/v2_iter17e_21er

# Reuse existing blind fold & trunk caches!
cp --update=none /opt/rep_stitching_20261220/results/v2_iter17a_21er/fold_cache_21er.json "$OUT/fold_cache_21er.json" || true
cp --update=none /opt/rep_stitching_20261220/results/v2_iter17a_21er/active_trunks_21er_blind.pt "$OUT/active_trunks_21er_blind.pt" || true
cp --update=none /opt/rep_stitching_20261220/results/v2_iter17a_21er/active_trunks_21er_protenix_base.pt "$OUT/active_trunks_21er_protenix_base.pt" || true

echo "=== [MYPC-21ER-I17E] Step 1: GPU Prefit all 10 fixed-decode Ellip/R11 StitchV3 bridges ==="
$PY_BOLTZ -u /opt/rep_stitching_20261220/scripts/v2_iter17_v3_active.py \
  --mode prefit-gpu --target 21er --trunk-mode blind \
  --bank-pt /opt/rep_stitching_20261220/scripts/coati_unpaired_50k.pt \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_blind.pt \
  --trunks-px-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_protenix_base.pt \
  --helper-trunks 2p15:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_2p15_pocket.pt:8000 4zzn:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_4zzn_pocket_3k.pt:2500 \
  --arms-json /opt/rep_stitching_20261220/scripts/arms_21er_i17a_ellip.json \
  --out-dir "$OUT" --tag 21er_i17e

echo "=== [MYPC-21ER-I17E] Step 2: Active 3-Round Closed-Loop Design (10 arms) ==="
$PY_BOLTZ -u /opt/rep_stitching_20261220/scripts/v2_iter17_v3_active.py \
  --mode active --target 21er --trunk-mode blind \
  --bank-pt /opt/rep_stitching_20261220/scripts/coati_unpaired_50k.pt \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_blind.pt \
  --trunks-px-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_protenix_base.pt \
  --helper-trunks 2p15:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_2p15_pocket.pt:8000 4zzn:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_4zzn_pocket_3k.pt:2500 \
  --arms-json /opt/rep_stitching_20261220/scripts/arms_21er_i17a_ellip.json \
  --cold-seeds-json /opt/rep_stitching_20261220/results/v2_iter12_21er/cold_seeds_21er.json \
  --out-dir "$OUT" --tag 21er_i17e --rounds 3 --per-round 10

echo "MYPC_21ER_I17E_COMPLETE"
