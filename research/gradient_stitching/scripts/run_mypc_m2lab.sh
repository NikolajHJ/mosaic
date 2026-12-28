#!/usr/bin/env bash
# Launch a Pure Method 2 Lab job in the background on mypc's RTX 4080 (Ubuntu-24.04 WSL).
# Usage:
#   bash run_mypc_m2lab.sh <tag> <target> <objective> <rounds> <seed> <max_pre> <do_audit:0|1> <arm1> [arm2 ...]
set -euo pipefail
TAG="${1:?tag}"
TARGET="${2:?target e.g. 21er or 9tht}"
OBJECTIVE="${3:?objective balanced|affinity|interface}"
ROUNDS="${4:?rounds e.g. 8}"
SEED="${5:?seed e.g. 0}"
MAX_PRE="${6:?max_pre e.g. 0 or 1500}"
DO_AUDIT="${7:?do_audit 0 or 1}"
shift 7
ARMS="$*"

LOCAL_SCR="/Users/bumblebee/.gemini/antigravity/brain/9dbdf359-0c09-4128-b977-aa7604687525/scratch"
MYPC_ROOT="/opt/rep_stitching_20261220/grad_stitch_m2"

# Sync latest scripts cleanly to mypc
cat "$LOCAL_SCR/grad_stitch_m2_lab.py" | ssh mypc "wsl -d Ubuntu-24.04 bash -c \"mkdir -p ${MYPC_ROOT}/scripts ${MYPC_ROOT}/logs && cat > ${MYPC_ROOT}/scripts/grad_stitch_m2_lab.py\""
cat "$LOCAL_SCR/load_anchors.py" | ssh mypc "wsl -d Ubuntu-24.04 bash -c \"cat > ${MYPC_ROOT}/scripts/load_anchors.py\""

PRE_FLAG=""
HOP2_CAP="${M2_HOP2_CAP:-256}"
if [ "$MAX_PRE" -gt 0 ]; then
  PRE_FLAG="--post-anchors-dir ${M2_ANC_DIR:-${MYPC_ROOT}/anchors_${TARGET}_1500} --max-pre-anchors ${MAX_PRE}"
  if [ -z "${M2_HOP2_CAP:-}" ]; then
    if [ "$MAX_PRE" -ge 900 ]; then
      HOP2_CAP=0
    elif [ "$MAX_PRE" -ge 250 ]; then
      HOP2_CAP=512
    fi
  fi
fi

cat <<EOF | ssh mypc "wsl -d Ubuntu-24.04 bash -s"
set -euo pipefail
cat <<'RUNEOF' > ${MYPC_ROOT}/run_${TAG}.sh
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export APTS_ROOT=/opt/rep_stitching_20261220
export APTS_FIXTURES=/opt/rep_stitching_20261220/fixtures
export APTS_MSA_DIR=/opt/rep_stitching_20261220/msas
export APTS_CHAI_MSA_DIR=/opt/rep_stitching_20261220/msas_chai
export APTS_COATI_DIR=/opt/rep_stitching_20261220/coati_assets
export APTS_BOLTZ_CACHE=/opt/bachelor-research-20261022/assets/boltz-cache
export APTS_BOLTZ_BIN=/opt/bachelor-research-20261022/venv-boltz/bin/boltz
export APTS_BOLTZ_PY=/opt/bachelor-research-20261022/venv-boltz/bin/python
export APTS_PROTENIX_PY=/opt/bachelor-latent-study-20261217/official-px/venv/bin/python
export APTS_PROTENIX_ROOT=/opt/bachelor-latent-study-20261217/official-px
export APTS_CHAI1_PY=/opt/venv-chai1/bin/python
export CHAI_DOWNLOADS_DIR=/opt/rep_stitching_20261220/caches/chai1
export OPENFOLD_CACHE=/opt/rep_stitching_20261220/caches/openfold3
export OPENFOLD3_CKPT=/opt/rep_stitching_20261220/caches/openfold3/of3-ob-2025-06-30-174k.pt
export OPENFOLD3_BIN=/opt/venv-of3/bin/run_openfold
export PYTHONPATH=/opt/rep_stitching_20261220/scripts:/opt/rep_stitching_20261220:/opt/rep_stitching_20261220/coati_assets/COATI:${MYPC_ROOT}/scripts:\${PYTHONPATH:-}

OUT="${MYPC_ROOT}/results_${TAG}"
SCR="/opt/rep_stitching_20261220/scripts"
mkdir -p "\$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=== MYPC M2 LAB (${TAG} tgt=${TARGET} obj=${OBJECTIVE} R=${ROUNDS} s=${SEED} pre=${MAX_PRE} cap=${HOP2_CAP}) \$(date) ==="
"\$APTS_BOLTZ_PY" -u "${MYPC_ROOT}/scripts/grad_stitch_m2_lab.py" \
  --target "${TARGET}" --objective "${OBJECTIVE}" --rounds "${ROUNDS}" --per-round 10 --n-cold 30 \
  --seed "${SEED}" --hop2-cap "${HOP2_CAP}" ${PRE_FLAG} --out-dir "\$OUT" --tag "${TAG}" --arms ${ARMS}

if [ "${DO_AUDIT}" = "1" ]; then
  PANEL="\$OUT/m2lab_panel_${TAG}.json"
  echo "=== [MYPC AUDIT 1/5] 3-SEED BOLTZ-2 + MSA \$(date) ==="
  "\$APTS_BOLTZ_PY" -u "\${SCR}/mypc_3seed_boltz_capstone.py" \
    --panel-json "\$PANEL" --output-json "\$OUT/boltz3s_msa_${TAG}.json" \
    --msa-dir "\$APTS_MSA_DIR" --seeds 42 43 44 --batch-size 64 --resident-workers

  echo "=== [MYPC AUDIT 2/5] UNSEEN PROTENIX-BASE + MSA \$(date) ==="
  "\$APTS_PROTENIX_PY" -u "\${SCR}/mypc_protenix_full3d_audit.py" \
    --panel-json "\$PANEL" --output-json "\$OUT/px3d_${TAG}.json" \
    --n-cycle 4 --n-step 50 --seed 17

  echo "=== [MYPC AUDIT 3/5] UNSEEN CHAI-1 + MSA \$(date) ==="
  "\$APTS_CHAI1_PY" -u "\${SCR}/v2_chai1_audit.py" \
    --panel-json "\$PANEL" --output-json "\$OUT/chai1_${TAG}.json" \
    --msa-dir "\$APTS_CHAI_MSA_DIR" --n-recycles 3 --n-timesteps 100 --seed 42

  echo "=== [MYPC AUDIT 4/5] UNSEEN OPENFOLD3 + MSA \$(date) ==="
  "\$OPENFOLD3_BIN" --version >/dev/null 2>&1 || true
  /opt/venv-of3/bin/python -u "\${SCR}/v2_openfold3_audit.py" \
    --panel-json "\$PANEL" --output-json "\$OUT/of3_${TAG}.json" \
    --msa-dir "\$APTS_MSA_DIR" --ckpt-path "\$OPENFOLD3_CKPT" --of3-bin "\$OPENFOLD3_BIN" --seed 42 --batch-size 64

  echo "=== [MYPC AUDIT 5/5] CROSS-MODEL POSE + PB75 + MMFF94 + GNINA \$(date) ==="
  "\$APTS_BOLTZ_PY" -u "\${SCR}/v2_cross_model_pose_audit.py" \
    --panel-json "\$PANEL" --output-json "\$OUT/pose_pb75_mmff_${TAG}.json" \
    --msa-dir "\$APTS_MSA_DIR" --batch-size 64 --save-pdb-dir "\$OUT/pose_pdbs"
  "\$APTS_BOLTZ_PY" -u "\${SCR}/v2_cofolded_gnina_audit.py" \
    --panel-json "\$PANEL" --pdb-dir "\$OUT/pose_pdbs" \
    --output-json "\$OUT/cofolded_gnina_${TAG}.json" --workers 8 || true
fi
echo "=== MYPC_M2_LAB_DONE (${TAG}) \$(date) ==="
RUNEOF
chmod +x ${MYPC_ROOT}/run_${TAG}.sh
nohup bash ${MYPC_ROOT}/run_${TAG}.sh > ${MYPC_ROOT}/logs/${TAG}.log 2>&1 < /dev/null &
PID=\$!
echo "Launched mypc job ${TAG} (PID=\$PID, log=${MYPC_ROOT}/logs/${TAG}.log)"
EOF
