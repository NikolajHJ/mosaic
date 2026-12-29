#!/usr/bin/env bash
# Submit a focused Pure Method 2 Lab job (optionally with full unseen-3D + chained CPU GNINA audit).
# Usage:
#   bash submit_m2_lab.sh <tag> <queue> <wall> <target> <objective> <rounds> <seed> <max_pre> <do_audit:0|1> <arm1> [arm2 ...]
set -euo pipefail
TAG="${1:?tag}"
QUEUE="${2:?queue}"
WALL="${3:?wall e.g. 2:00}"
TARGET="${4:?target e.g. 21er}"
OBJECTIVE="${5:?objective balanced|affinity|interface}"
ROUNDS="${6:?rounds e.g. 8}"
SEED="${7:?seed e.g. 0}"
MAX_PRE="${8:?max_pre e.g. 0 or 1500}"
DO_AUDIT="${9:?do_audit 0 or 1}"
shift 9
ARMS="$*"

ROOT="/work3/s224177/grad_stitch_pilot_20261227"
OUT="${ROOT}/results_m2lab_${TAG}"
GPU_BSUB="${ROOT}/job_m2lab_${TAG}_${QUEUE}.bsub"
if [ -n "${M2_ANC_DIR:-}" ]; then
  ANC_DIR="${M2_ANC_DIR}"
elif [ "$TARGET" = "21er" ]; then
  ANC_DIR="${ROOT}/anchors_21er_1500"
else
  ANC_DIR="${ROOT}/anchors_${TARGET}_300"
fi
EXTRA_SELECT=""
if [ "$QUEUE" = "gpuv100" ] && [ "$DO_AUDIT" = "1" ]; then
  EXTRA_SELECT='#BSUB -R "select[gpu32gb]"'
fi
DEP_LINE=""
if [ -n "${M2_DEP_JID:-}" ]; then
  DEP_LINE="#BSUB -w \"done(${M2_DEP_JID})\""
fi

PRE_FLAG=""
if [ -n "${M2_TRUNKS_PT:-}" ]; then
  PRE_FLAG="--trunks-pt ${M2_TRUNKS_PT}"
fi
if [ -n "${M2_HOP1_MAX:-}" ]; then
  PRE_FLAG="${PRE_FLAG} --hop1-max-anchors ${M2_HOP1_MAX}"
fi
HOP2_CAP="${M2_HOP2_CAP:-512}"
if [ "$MAX_PRE" -gt 0 ]; then
  PRE_FLAG="${PRE_FLAG} --post-anchors-dir ${ANC_DIR} --max-pre-anchors ${MAX_PRE}"
fi
if [ -n "${M2_EXTRA_ARGS:-}" ]; then
  PRE_FLAG="${PRE_FLAG} ${M2_EXTRA_ARGS}"
fi

cat <<EOF > /tmp/m2lab_gpu.bsub
#!/bin/sh
#BSUB -J ${TAG}
#BSUB -q ${QUEUE}
#BSUB -gpu "num=1:mode=exclusive_process"
${EXTRA_SELECT}
${DEP_LINE}
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W ${WALL}
#BSUB -o ${ROOT}/logs/${TAG}-%J.out
#BSUB -e ${ROOT}/logs/${TAG}-%J.err
set -euo pipefail
source /work3/s224177/stitching_mol_20261219/v2/scripts/hpc_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="\$APTS_ROOT/scripts:\$APTS_COATI_DIR/COATI:${ROOT}/scripts:\${PYTHONPATH:-}"
export APTS_CHAI1_PY="/work3/s224177/research_v4_20261222/extra_models/envs/chai1/bin/python"
export CHAI_DOWNLOADS_DIR="/work3/s224177/research_v4_20261222/extra_models/cache/chai1"
export APTS_CHAI_MSA_DIR="\$APTS_ROOT/msas_chai"
export APTS_OF3_PY="/work3/s224177/stitching_mol_20261219/envs/venv-of3/bin/python"
export OPENFOLD_CACHE="/work3/s224177/research_v4_20261222/extra_models/cache/openfold3"
export OPENFOLD3_BIN="/work3/s224177/stitching_mol_20261219/envs/venv-of3/bin/run_openfold"
export OPENFOLD3_CKPT="/work3/s224177/research_v4_20261222/extra_models/cache/openfold3/of3-ob-2025-06-30-174k.pt"

OUT="${OUT}"
SCR="\$APTS_ROOT/scripts"
mkdir -p "\$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=== M2 LAB (${TAG} tgt=${TARGET} obj=${OBJECTIVE} R=${ROUNDS} s=${SEED} pre=${MAX_PRE} cap=${HOP2_CAP}) \$(date) ==="
"\$APTS_BOLTZ_PY" -u "${ROOT}/scripts/grad_stitch_m2_lab.py" \\
  --target "${TARGET}" --objective "${OBJECTIVE}" --rounds "${ROUNDS}" --per-round 10 --n-cold 30 \\
  --seed "${SEED}" --hop2-cap "${HOP2_CAP}" ${PRE_FLAG} --out-dir "\$OUT" --tag "${TAG}" --arms ${ARMS}
EOF

if [ "$DO_AUDIT" = "1" ]; then
cat <<EOF >> /tmp/m2lab_gpu.bsub

PANEL="\$OUT/m2lab_panel_${TAG}.json"
echo "=== [AUDIT 1/5] 3-SEED BOLTZ-2 + MSA \$(date) ==="
"\$APTS_BOLTZ_PY" -u "\${SCR}/mypc_3seed_boltz_capstone.py" \\
  --panel-json "\$PANEL" --output-json "\$OUT/boltz3s_msa_${TAG}.json" \\
  --msa-dir "\$APTS_MSA_DIR" --seeds 42 43 44 --batch-size 64 --resident-workers

echo "=== [AUDIT 2/5] UNSEEN PROTENIX-BASE + MSA \$(date) ==="
"\$APTS_PROTENIX_PY" -u "\${SCR}/mypc_protenix_full3d_audit.py" \\
  --panel-json "\$PANEL" --output-json "\$OUT/px3d_${TAG}.json" \\
  --n-cycle 4 --n-step 50 --seed 17

echo "=== [AUDIT 3/5] UNSEEN CHAI-1 + MSA \$(date) ==="
"\$APTS_CHAI1_PY" -u "\${SCR}/v2_chai1_audit.py" \\
  --panel-json "\$PANEL" --output-json "\$OUT/chai1_${TAG}.json" \\
  --msa-dir "\$APTS_CHAI_MSA_DIR" --n-recycles 3 --n-timesteps 100 --seed 42

echo "=== [AUDIT 4/5] UNSEEN OPENFOLD3 + MSA \$(date) ==="
"\$APTS_OF3_PY" -u "\${SCR}/v2_openfold3_audit.py" \\
  --panel-json "\$PANEL" --output-json "\$OUT/of3_${TAG}.json" \\
  --msa-dir "\$APTS_MSA_DIR" --ckpt-path "\$OPENFOLD3_CKPT" --of3-bin "\$OPENFOLD3_BIN" --seed 42 --batch-size 64

echo "=== [AUDIT 5/5] CROSS-MODEL POSE + PB75 + MMFF94 \$(date) ==="
"\$APTS_BOLTZ_PY" -u "\${SCR}/v2_cross_model_pose_audit.py" \\
  --panel-json "\$PANEL" --output-json "\$OUT/pose_pb75_mmff_${TAG}.json" \\
  --msa-dir "\$APTS_MSA_DIR" --batch-size 64 --save-pdb-dir "\$OUT/pose_pdbs"
EOF
fi

echo 'echo "=== M2_LAB_GPU_DONE $(date) ==="' >> /tmp/m2lab_gpu.bsub

scp -q /tmp/m2lab_gpu.bsub "hpc:${GPU_BSUB}"
GPU_JID=$(ssh hpc "bash -lc 'bsub < ${GPU_BSUB}'" | sed -n 's/.*Job <\([0-9]*\)>.*/\1/p')
echo "Submitted M2 Lab GPU job ${TAG} (${QUEUE}): ${GPU_JID}"

if [ "$DO_AUDIT" = "1" ]; then
  CPU_BSUB="${ROOT}/job_m2lab_${TAG}_gnina.bsub"
  cat <<EOF > /tmp/m2lab_cpu.bsub
#!/bin/sh
#BSUB -J ${TAG}_gnina
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=3GB]"
#BSUB -W 0:30
#BSUB -w "done(${GPU_JID})"
#BSUB -o ${ROOT}/logs/${TAG}_gnina-%J.out
#BSUB -e ${ROOT}/logs/${TAG}_gnina-%J.err
set -euo pipefail
source /work3/s224177/stitching_mol_20261219/v2/scripts/hpc_env.sh
export PYTHONPATH="\$APTS_ROOT/scripts:\$APTS_COATI_DIR/COATI:\${PYTHONPATH:-}"
OUT="${OUT}"
"\$APTS_BOLTZ_PY" -u "\$APTS_ROOT/scripts/v2_cofolded_gnina_audit.py" \\
  --panel-json "\$OUT/m2lab_panel_${TAG}.json" \\
  --pdb-dir "\$OUT/pose_pdbs" \\
  --output-json "\$OUT/cofolded_gnina_${TAG}.json" \\
  --workers 8
echo "=== M2_LAB_GNINA_DONE \$(date) ==="
EOF
  scp -q /tmp/m2lab_cpu.bsub "hpc:${CPU_BSUB}"
  CPU_JID=$(ssh hpc "bash -lc 'bsub < ${CPU_BSUB}'" | sed -n 's/.*Job <\([0-9]*\)>.*/\1/p')
  echo "Submitted chained CPU GNINA job ${TAG}_gnina: ${CPU_JID} (after done(${GPU_JID}))"
fi
