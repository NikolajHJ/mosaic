#!/bin/bash
# Pure-GPU Batched Boltz-2 runner for Stage 4 Held-Out Verification.
# ZERO GNINA docking, ZERO RDKit prep, ONE single `boltz predict <yaml_dir>/`
# call so the structure and affinity checkpoints load ONCE for the entire batch.
#
# Usage (via bsub):
#   bsub -J v33_s4_gpu -q gpuv100 -gpu "num=1:mode=exclusive_process" \
#        -n 4 -R "span[hosts=1]" -R "rusage[mem=8GB]" -W 0:45 \
#        -o <batch_dir>/gpu_boltz.out -e <batch_dir>/gpu_boltz.err \
#        bash /work3/s224177/research_v3_20261218/hpc_stage4_gpu_boltz.sh <batch_dir>

set -euo pipefail

BATCH_DIR="${1:?Usage: hpc_stage4_gpu_boltz.sh <batch_dir>}"
YAML_DIR="${BATCH_DIR}/yamls"
OUT_DIR="${BATCH_DIR}/boltz_out"
GPU_LOG="${BATCH_DIR}/gpu_util.csv"
BOLTZ_BIN="/work3/s224177/overnight_20261217/scoring/envs/boltz/bin/boltz"
BOLTZ_CACHE="/work3/s224177/overnight_20261217/scoring/cache/boltz"

N_YAMLS=$(find "${YAML_DIR}" -maxdepth 1 -name '*.yaml' | wc -l | tr -d ' ')
GPU_ID="${CUDA_VISIBLE_DEVICES%%,*}"
GPU_ID="${GPU_ID:-0}"
echo "[GPU BATCH] Host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} GPU_ID=${GPU_ID} N_YAMLS=${N_YAMLS}"
nvidia-smi -i "${GPU_ID}" --query-gpu=name,memory.total --format=csv,noheader || true

if [ "${N_YAMLS}" -eq 0 ]; then
    echo "[GPU BATCH] 0 uncached YAMLs — exiting immediately without wasting GPU."
    exit 0
fi

mkdir -p "${OUT_DIR}"

# Background lightweight nvidia-smi telemetry (every 2s) on OUR assigned GPU
nvidia-smi -i "${GPU_ID}" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv -l 2 > "${GPU_LOG}" 2>/dev/null &
MON_PID=$!
cleanup() {
    kill "${MON_PID}" 2>/dev/null || true
    wait "${MON_PID}" 2>/dev/null || true
}
trap cleanup EXIT

T0=$(date +%s)
"${BOLTZ_BIN}" predict "${YAML_DIR}" \
    --cache "${BOLTZ_CACHE}" \
    --out_dir "${OUT_DIR}" \
    --accelerator gpu \
    --model boltz2 \
    --recycling_steps 3 \
    --sampling_steps 50 \
    --diffusion_samples 1 \
    --sampling_steps_affinity 50 \
    --diffusion_samples_affinity 1 \
    --affinity_mw_correction \
    --seed 42 \
    --no_kernels \
    --output_format pdb \
    --num_workers 2 \
    --preprocessing-threads 4 \
    --write_full_pae \
    --override
T1=$(date +%s)

cleanup
echo "[GPU BATCH DONE] ${N_YAMLS} complexes finished in $((T1 - T0))s"

# Print concise GPU utilization summary from telemetry CSV
/work3/s224177/overnight_20261217/scoring/envs/boltz/bin/python - "${GPU_LOG}" <<'PYEOF'
import csv, statistics, sys
p = sys.argv[1]
utils, mems = [], []
with open(p) as f:
    r = csv.reader(f)
    next(r, None)
    for row in r:
        if len(row) >= 4:
            try:
                u = float(row[1].replace("%", "").strip())
                m = float(row[3].replace("MiB", "").strip())
                utils.append(u)
                mems.append(m)
            except ValueError:
                pass
if utils:
    active = [u for u in utils if u > 0]
    hi70 = sum(1 for u in utils if u >= 70) / len(utils) * 100.0
    hi50 = sum(1 for u in utils if u >= 50) / len(utils) * 100.0
    print(f"[GPU UTIL SUMMARY] samples={len(utils)} | mean={statistics.mean(utils):.1f}% | "
          f"median={statistics.median(utils):.1f}% | max={max(utils):.0f}% | "
          f">=50%: {hi50:.1f}% | >=70%: {hi70:.1f}% | active_mean={statistics.mean(active):.1f}% | "
          f"peak_mem={max(mems):.0f} MiB")
PYEOF
