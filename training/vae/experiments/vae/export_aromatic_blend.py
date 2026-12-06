"""Export the selected inference candidate only after its independent panel passes."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import torch

from experiments.vae.aromatic_blend import endpoint, interpolate
from latentmol.evaluation.evaluate import load_model


def export(study, experiment):
    results = json.loads((experiment / "blend-confirmation.json").read_bytes())
    paired = results["paired"]
    deltas = [paired[key]["difference"] for key in ("categorical", "argmax", "reconstruction")]
    m = results["metrics"]
    if (any(x < -tol for x,tol in zip(deltas,(0.02,0.02,0.005),strict=True))
            or m["quarter"]["aromatic"] <= m["fixed"]["aromatic"]):
        print("Candidate missed the independent evaluation thresholds")
        return
    fixed = endpoint(study,"fixed")
    interpolate(fixed,endpoint(study,"refresh"),0.25)
    weights = fixed.state_dict()
    sources = {a: json.loads((study / a / "latest.json").read_bytes())["sha256"] for a in ("fixed","refresh")}
    path = experiment / "quarter-blend-inference.pt"
    tmp = path.with_suffix(".partial")
    torch.save(dict(format_version=1,graph_spec=fixed.spec.to_dict(),model_config=asdict(fixed.config),
                    model_state=weights,diagnostic_only=True,inference_only=True,
                    blend=dict(refreshed_fraction=0.25,sources=sources)),tmp)
    restored,_ = load_model(tmp,"cpu",expected_spec=fixed.spec)
    if not all(torch.equal(v, restored.state_dict()[k]) for k,v in weights.items()):
        raise ValueError("Export failed its state-dict round trip")
    tmp.replace(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle,"sha256").hexdigest()
    (experiment / "quarter-blend-inference.json").write_text(json.dumps(dict(file=path.name,sha256=digest,sources=sources)))


if __name__ == "__main__":
    export(*(Path(x) for x in sys.argv[1:]))
