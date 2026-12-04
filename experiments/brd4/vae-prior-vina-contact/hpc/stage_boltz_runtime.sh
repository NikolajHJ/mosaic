#!/bin/bash
set -euo pipefail

runtime=${1:?Pass the authorized experiment scratch directory}
mkdir -p "$runtime/cache"
export UV_CACHE_DIR="$runtime/uv-cache"
uv venv --python "$PWD/.venv/bin/python" "$runtime/venv"
uv pip install --python "$runtime/venv/bin/python" --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
uv pip install --python "$runtime/venv/bin/python" 'boltz==2.2.1'
uv pip check --python "$runtime/venv/bin/python"
uv pip freeze --python "$runtime/venv/bin/python" > "$runtime/packages.txt"
"$runtime/venv/bin/python" - "$runtime/cache" <<'PY'
from pathlib import Path
import sys
from boltz.main import download_boltz2

download_boltz2(Path(sys.argv[1]))
PY
sha256sum "$runtime/cache/"{mols.tar,boltz2_conf.ckpt,boltz2_aff.ckpt} > "$runtime/assets.sha256"
