#!/usr/bin/env bash
set -euo pipefail

ROOT=/work3/s224177/stitching_mol_20261219
PY=/work3/s224177/overnight_20261217/scoring/envs/protenix/bin/python
LOGS=$ROOT/logs
mkdir -p "$LOGS"

# 1. Train Holistic Continuous SELFIES VAE (z_dim=128) on GPU
bsub -J st_vae_selfies -q gpul40s -n 4 -R "span[hosts=1]" -R "rusage[mem=6GB]" -gpu "num=1:mode=exclusive_process" -W 2:00 \
  -oo "$LOGS/st_vae_selfies.%J.out" -eo "$LOGS/st_vae_selfies.%J.err" \
  "export OMP_NUM_THREADS=4; $PY $ROOT/scripts/train_selfies_vae.py"

# 2. Extract Protenix Base v1.0.0 multi-view embeddings + conformer noise repeats on BRD4
bsub -J st_px_brd4 -q gpua100 -n 4 -R "span[hosts=1]" -R "rusage[mem=8GB]" -gpu "num=1:mode=exclusive_process" -W 3:00 \
  -oo "$LOGS/st_px_brd4.%J.out" -eo "$LOGS/st_px_brd4.%J.err" \
  "export LAYERNORM_TYPE=torch FUSED_DROPOUT_RESIDUAL=False PROTENIX_ROOT_DIR=/work3/s224177/overnight_20261217/scoring/cache/protenix OMP_NUM_THREADS=4; $PY $ROOT/scripts/extract_protenix_pilot1.py --target brd4 --n-cycle 4 --n-noise 512"

# 3. Extract Protenix Base v1.0.0 multi-view embeddings + conformer noise repeats on DBMol target 2P15
bsub -J st_px_2p15 -q gpul40s -n 4 -R "span[hosts=1]" -R "rusage[mem=8GB]" -gpu "num=1:mode=exclusive_process" -W 3:00 \
  -oo "$LOGS/st_px_2p15.%J.out" -eo "$LOGS/st_px_2p15.%J.err" \
  "export LAYERNORM_TYPE=torch FUSED_DROPOUT_RESIDUAL=False PROTENIX_ROOT_DIR=/work3/s224177/overnight_20261217/scoring/cache/protenix OMP_NUM_THREADS=4; $PY $ROOT/scripts/extract_protenix_pilot1.py --target 2p15 --n-cycle 4 --n-noise 512"

# 4. Dock Pilot 1 molecules on BRD4 (16-core CPU)
bsub -J st_vina_brd4 -q hpc -n 16 -R "span[hosts=1]" -R "rusage[mem=2GB]" -W 2:00 \
  -oo "$LOGS/st_vina_brd4.%J.out" -eo "$LOGS/st_vina_brd4.%J.err" \
  "$PY $ROOT/scripts/dock_pilot1_vina.py --target brd4 --workers 16"

# 5. Dock Pilot 1 molecules on 2P15 (16-core CPU)
bsub -J st_vina_2p15 -q hpc -n 16 -R "span[hosts=1]" -R "rusage[mem=2GB]" -W 2:00 \
  -oo "$LOGS/st_vina_2p15.%J.out" -eo "$LOGS/st_vina_2p15.%J.err" \
  "$PY $ROOT/scripts/dock_pilot1_vina.py --target 2p15 --workers 16"
