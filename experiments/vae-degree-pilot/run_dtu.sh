#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "$1")
native_python=$2
model_cache=$3
torch_deps=${4:-"$root/torch-deps"}
if (( $# >= 4 )); then shift 4; else shift 3; fi
test -n "${LSB_JOBID:-}"
cd -- "$root"
sha256sum --check SHA256SUMS

module load python3/3.12.11
module load cuda/12.9.1 cudnn/v9.13.0.50-prod-cuda-12.X
unset PYTHONHOME
export PYTHONPATH="$torch_deps:$root/src"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda,cpu
export JAX_ENABLE_COMPILATION_CACHE=false JAX_ENABLE_X64=0
export XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops=true'
CUDA_VISIBLE_DEVICES=$(/usr/bin/python3 - <<'PY'
import os
import runpy

routing = runpy.run_path("training/vae/experiments/vae/cuda_ownership.py")
print(routing["resolve_visibility"](os.environ)["selected_cuda_visible_devices"])
PY
)
export CUDA_VISIBLE_DEVICES

exec "$native_python" experiments/vae-degree-pilot/pilot.py \
    --config experiments/vae-degree-pilot/config.json \
    --motifs motifs.pt --degree motifs-degree.pt \
    --cache "$model_cache" --output results "$@"
