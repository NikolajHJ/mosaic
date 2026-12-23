#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/rep_stitching_20261220/results/v2_iter17b_2p15 /opt/rep_stitching_20261220/results/v2_iter17b_4zzn /opt/rep_stitching_20261220/logs
exec > /opt/rep_stitching_20261220/logs/mypc_i17b_2p15_4zzn.log 2>&1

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

# --- 1) 2P15 Flexible Pocket (6 arms: BankKalman16 vs MultiAnc16 vs Gain2 vs LocDel + 1k vs 10k) ---
OUT2=/opt/rep_stitching_20261220/results/v2_iter17b_2p15
cp --update=none /opt/rep_stitching_20261220/results/v2_iter11_2p15/fold_cache_2p15.json "$OUT2/fold_cache_2p15.json" || true
cp --update=none /opt/rep_stitching_20261220/results/v2_iter11_2p15/active_trunks_2p15_pocket.pt "$OUT2/active_trunks_2p15_pocket.pt" || true

echo "=== [MYPC-I17B-2P15] Step 1: GPU Prefit ==="
$PY_BOLTZ -u /opt/rep_stitching_20261220/scripts/v2_iter17_v3_active.py \
  --mode prefit-gpu --target 2p15 --trunk-mode pocket \
  --bank-pt /opt/rep_stitching_20261220/scripts/coati_unpaired_50k.pt \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_2p15_pocket.pt \
  --arms-json /opt/rep_stitching_20261220/scripts/arms_2p15_i17b.json \
  --out-dir "$OUT2" --tag 2p15_i17b

echo "=== [MYPC-I17B-2P15] Step 2: Active 3-Round Closed-Loop Design (6 arms) ==="
$PY_BOLTZ -u /opt/rep_stitching_20261220/scripts/v2_iter17_v3_active.py \
  --mode active --target 2p15 --trunk-mode pocket \
  --bank-pt /opt/rep_stitching_20261220/scripts/coati_unpaired_50k.pt \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_2p15_pocket.pt \
  --arms-json /opt/rep_stitching_20261220/scripts/arms_2p15_i17b.json \
  --cold-seeds-json /opt/rep_stitching_20261220/results/v2_iter11_2p15/cold_seeds_2p15.json \
  --out-dir "$OUT2" --tag 2p15_i17b --rounds 3 --per-round 10

# --- 2) 4ZZN Kinase (7 arms: BankKalman16 vs MultiAnc16 vs LocDel + 2-Prot AddedK N=64 & Hour11 N=256/1000) ---
OUT4=/opt/rep_stitching_20261220/results/v2_iter17b_4zzn
cp --update=none /opt/rep_stitching_20261220/results/v2_wave2_4zzn/fold_cache_4zzn.json "$OUT4/fold_cache_4zzn.json" || true
cp --update=none /opt/rep_stitching_20261220/results/v2_wave2_4zzn/active_trunks_4zzn_pocket.pt "$OUT4/active_trunks_4zzn_pocket.pt" || true

echo "=== [MYPC-I17B-4ZZN] Step 1: GPU Prefit ==="
$PY_BOLTZ -u /opt/rep_stitching_20261220/scripts/v2_iter17_v3_active.py \
  --mode prefit-gpu --target 4zzn --trunk-mode pocket \
  --bank-pt /opt/rep_stitching_20261220/scripts/coati_unpaired_50k.pt \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_4zzn_pocket_3k.pt \
  --helper-trunks 2p15:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_2p15_pocket.pt:8000 21er:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_blind.pt:8000 \
  --arms-json /opt/rep_stitching_20261220/scripts/arms_4zzn_i17b.json \
  --out-dir "$OUT4" --tag 4zzn_i17b

echo "=== [MYPC-I17B-4ZZN] Step 2: Active 3-Round Closed-Loop Design (7 arms) ==="
$PY_BOLTZ -u /opt/rep_stitching_20261220/scripts/v2_iter17_v3_active.py \
  --mode active --target 4zzn --trunk-mode pocket \
  --bank-pt /opt/rep_stitching_20261220/scripts/coati_unpaired_50k.pt \
  --trunks-pt /opt/rep_stitching_20261220/wide_trunks/wide_trunks_4zzn_pocket_3k.pt \
  --helper-trunks 2p15:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_2p15_pocket.pt:8000 21er:/opt/rep_stitching_20261220/wide_trunks/wide_trunks_21er_blind.pt:8000 \
  --arms-json /opt/rep_stitching_20261220/scripts/arms_4zzn_i17b.json \
  --out-dir "$OUT4" --tag 4zzn_i17b --rounds 3 --per-round 10

echo "MYPC_I17B_2P15_4ZZN_COMPLETE"
