#!/bin/bash
# Stage 10 (Phase 2 – Pure-GPU on 1 GPU): Unseen 3rd Orthogonal Oracle — Protenix Base v1.0.0.
# Loads `protenix_base_default_v1.0.0.pt` ONCE and evaluates all ~40-50 complexes back-to-back
# in a single persistent Python invocation (zero GNINA, zero RDKit prep, ~90%+ GPU utilization).

set -euo pipefail

STAGE10="/work3/s224177/research_v3_20261218/stage10_protenix_base"
SCORING="/work3/s224177/overnight_20261217/scoring"
GPU_LOG="${STAGE10}/gpu_util.csv"
INPUT_JSON="${STAGE10}/protenix_inputs.json"
OUT_DIR="${STAGE10}/px_out"

cd "${SCORING}"
module load python3/3.11.9 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export LAYERNORM_TYPE=torch
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PROTENIX_ROOT_DIR="${SCORING}/cache/protenix"
export TORCH_HOME="${SCORING}/cache/torch"
export XDG_CACHE_HOME="${SCORING}/cache/xdg"
export HF_HOME="${SCORING}/cache/hf"

GPU_ID="${CUDA_VISIBLE_DEVICES%%,*}"
GPU_ID="${GPU_ID:-0}"
echo "[STAGE 10 PROTENIX BASE] Host=$(hostname) GPU_ID=${GPU_ID}"
nvidia-smi -i "${GPU_ID}" --query-gpu=name,memory.total --format=csv,noheader || true
mkdir -p "${OUT_DIR}"

# Lightweight nvidia-smi telemetry every 2s on OUR assigned GPU
nvidia-smi -i "${GPU_ID}" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv -l 2 > "${GPU_LOG}" 2>/dev/null &
MON_PID=$!
cleanup() {
    kill "${MON_PID}" 2>/dev/null || true
    wait "${MON_PID}" 2>/dev/null || true
}
trap cleanup EXIT

T0=$(date +%s)
"${SCORING}/envs/protenix/bin/python" -u "${SCORING}/protenix_readout.py" pred \
    -i "${INPUT_JSON}" \
    -o "${OUT_DIR}" \
    -n protenix_base_default_v1.0.0 \
    -s 17 -c 4 -p 25 -e 1 \
    --use_msa false \
    --use_template false \
    --use_default_params false \
    --need_atom_confidence true \
    --triatt_kernel torch \
    --trimul_kernel torch \
    --enable_fusion false \
    --dtype fp32
T1=$(date +%s)

cleanup
echo "[STAGE 10 PROTENIX BASE DONE] Elapsed=$((T1 - T0))s"

"${SCORING}/envs/boltz/bin/python" - "${GPU_LOG}" <<'PYEOF'
import csv, statistics, sys
rows = list(csv.reader(open(sys.argv[1])))[1:]
utils = [float(r[1].replace("%","").strip()) for r in rows if len(r) >= 5]
pows  = [float(r[4].replace("W","").strip()) for r in rows if len(r) >= 5]
mems  = [float(r[3].replace("MiB","").strip()) for r in rows if len(r) >= 5]
if utils:
    active = [u for u in utils if u > 0]
    hi70 = sum(1 for u in utils if u >= 70) / len(utils) * 100.0
    hi50 = sum(1 for u in utils if u >= 50) / len(utils) * 100.0
    print(f"[GPU UTIL SUMMARY] samples={len(utils)} | mean={statistics.mean(utils):.1f}% | "
          f"median={statistics.median(utils):.1f}% | max={max(utils):.0f}% | "
          f">=50%: {hi50:.1f}% | >=70%: {hi70:.1f}% | active_mean={statistics.mean(active):.1f}% | "
          f"mean_power={statistics.mean(pows):.1f}W | peak_mem={max(mems):.0f} MiB")
PYEOF
