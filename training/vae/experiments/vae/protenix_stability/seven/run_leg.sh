#!/usr/bin/env bash
# One allocated GPU, one native model at a time. Preserve outputs of successful
# siblings when another scorer fails its parity or finite-difference checks.
set -eu -o pipefail
root=$1
plan_sha=$2
checkpoint=$3
panel=$root/cases.json
plan=$root/plan.json
python=/work3/s234818/latentmol/env/boltz311/bin/python
wrapper=scripts/hpc/protenix_latent_run.sh
runroot=$root/runs
/usr/bin/python3 - "$root" "$plan_sha" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
raw = (root / "plan.json").read_bytes()
if hashlib.sha256(raw).hexdigest() != sys.argv[2]:
    raise ValueError("Changed experiment plan")
plan = json.loads(raw)
hard = (root / "hard-panel.json").read_bytes()
if (hashlib.sha256(hard).hexdigest() != plan["hard_panel_sha256"]
        or len(json.loads(hard)["candidates"]) != plan["fresh_candidates"]):
    raise ValueError("Changed hard-molecule panel")
PY
mkdir -p "$runroot"
failed=0
for model in boltz_contact boltz_affinity mini_default base_v1 mini_esm; do
    printf 'Starting %s\n' "$model"
    if ! bash "$wrapper" "$python" -m experiments.vae.protenix_stability.seven.run_panel \
           --model "$model" --plan "$plan" --plan-sha256 "$plan_sha" --cases "$panel" \
           --checkpoint "$checkpoint" --native experiments/latent-design/protenix-vae/native-dtu.json \
           --output "$runroot/$model" > "$runroot/$model.stdout" 2> "$runroot/$model.stderr"; then
        printf 'Scorer %s failed (see its summary and stderr)\n' "$model" >&2
        failed=1
    fi
done

# A fresh, independently featurized contact readout for all distinct valid
# endpoints. It uses the established native FILE scorer and a fixed geometry seed.
assets=/work3/s234818/latentmol/protenix_occupancy
mkdir "$root/hard-scoring"
cp "$root/hard-panel.json" "$root/hard-scoring/fresh-candidates.json"
if ! bash "$wrapper" /usr/bin/env "PYTHONPATH=$PWD/src:$assets/environment-attempt003/deps" \
        "PROTENIX_ROOT_DIR=$assets/data" LAYERNORM_TYPE=torch \
        "$python" -m latentmol.design.temperature_fresh \
        --config experiments/latent-design/protenix-vae/restart-followup-fresh-dtu.json \
        --run "$root/hard-scoring" --plan "$plan" --plan-sha256 "$plan_sha" \
        > "$runroot/fresh.stdout" 2> "$runroot/fresh.stderr"; then
    failed=1
fi
exit "$failed"
