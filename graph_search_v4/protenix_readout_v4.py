"""Target-agnostic Protenix readout preserving full-precision pocket contact probabilities.

Reads `pocket.json` from any fixture directory listed in `V4_FIX_DIRS` (colon-separated)
or `V4_FIX`, falling back to the legacy `/work3/s224177/overnight_20261217/scoring/fixtures`
directory so both legacy targets and new post-cutoff targets (e.g. `9o0z`, `21er`) work seamlessly.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from runner.batch_inference import protenix_cli
from runner.dumper import DataDumper

_ORIG_SAVE_CONF = DataDumper._save_confidence


def _find_pocket_json(pocket_key: str) -> Path:
    candidates: list[Path] = []
    fix_dirs = os.environ.get("V4_FIX_DIRS", "")
    if fix_dirs:
        for d in fix_dirs.split(":"):
            if d.strip():
                candidates.append(Path(d.strip()) / pocket_key / "pocket.json")
    v4_fix = os.environ.get("V4_FIX", "")
    if v4_fix:
        candidates.append(Path(v4_fix) / pocket_key / "pocket.json")
    candidates.append(Path(__file__).parent / "fixtures" / pocket_key / "pocket.json")
    candidates.append(Path("/work3/s224177/research_v4_20261222/fixtures") / pocket_key / "pocket.json")
    candidates.append(Path("/work3/s224177/overnight_20261217/scoring/fixtures") / pocket_key / "pocket.json")
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not locate pocket.json for target '{pocket_key}' in {candidates}")


def _save_confidence_v4(self, data, prediction_save_dir, sample_name, seed, sorted_indices):
    pocket_key = sample_name.split("_", 1)[0]
    pjson = json.loads(_find_pocket_json(pocket_key).read_text())
    n = len(pjson["protein_sequence"])
    positions = [int(r["sequence_position"]) - 1 for r in pjson["residues"]]
    sample, = data["full_data"]
    chains = sample["token_asym_id"].detach().cpu().numpy()
    assert len(set(chains[:n])) == 1 and len(set(chains[n:])) == 1 and chains[0] != chains[-1]
    matrix = sample["contact_probs"].detach().float().cpu().numpy()
    if matrix.ndim == 3 and matrix.shape[0] == 1:
        matrix = matrix[0]
    assert matrix.shape == (len(chains), len(chains))
    raw = matrix[positions, n:]
    np.save(Path(prediction_save_dir) / "pocket_probabilities.npy", raw, allow_pickle=False)
    return _ORIG_SAVE_CONF(self, data, prediction_save_dir, sample_name, seed, sorted_indices)


if __name__ == "__main__":
    if os.environ.get("V4_PX_WORKERS"):
        from configs import configs_inference as _px_cfg_inf
        _px_cfg_inf.inference_configs["num_workers"] = int(os.environ["V4_PX_WORKERS"])
    with patch.object(DataDumper, "_save_confidence", _save_confidence_v4):
        protenix_cli()
