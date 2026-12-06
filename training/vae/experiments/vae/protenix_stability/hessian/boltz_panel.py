"""Fresh pose and affinity pilot with stock Boltz-2. No optimization inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# 3MXF construct from the archived Nesso scoring setup.
SEQUENCE = (
    "SMNPPPPETSNPNKPKRQTNQLQYLLRVVLKTLWKHQFAWPFQQPVDAVKLNLPDYYKIIKTPMDMGTI"
    "KKRLENNYYWNAQECIQDFNTMFTNCYIYNKPGDDIVLMAEALEKLFLQKINELPTEE"
)


def main(args):
    root = Path("/work3/s234818/latentmol")
    cache = root / "cache/boltz2"
    for name in ("mols.tar", "mols", "boltz2_aff.ckpt", "boltz2_conf.ckpt"):
        assert (cache / name).exists()
    digests = {}
    for name in ("boltz2_aff.ckpt", "boltz2_conf.ckpt"):
        with (cache / name).open("rb") as f:
            digests[name] = hashlib.file_digest(f, "sha256").hexdigest()
    panel = json.loads((args.control / "panel.json").read_bytes())
    out = args.output / "boltz"
    out.mkdir()
    inputs = out / "inputs"
    inputs.mkdir()
    chosen = []
    for r in panel:
        if not any(x["group"] in ("finalist", "CHEMBL4836631") for x in r["labels"]):
            continue
        chosen.append(r["id"])
        spec = dict(
            version=1,
            sequences=[
                {"protein": {"id": "A", "sequence": SEQUENCE, "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": r["smiles"]}},
            ],
            properties=[{"affinity": {"binder": "B"}}],
        )
        (inputs / (r["id"] + ".yaml")).write_text(json.dumps(spec))
    command = [
        sys.executable,
        "-m",
        "boltz.main",
        "predict",
        str(inputs),
        "--out_dir",
        str(out),
        "--cache",
        str(cache),
        "--model",
        "boltz2",
        "--no_kernels",
        "--num_workers",
        "0",
        "--preprocessing-threads",
        "2",
        "--seed",
        "101",
        "--recycling_steps",
        "3",
        "--sampling_steps",
        "64",
        "--sampling_steps_affinity",
        "64",
        "--diffusion_samples",
        "1",
        "--diffusion_samples_affinity",
        "1",
    ]
    (out / "config.json").write_text(
        json.dumps(
            dict(
                argv=command,
                weights=digests,
                selected=chosen,
                job=os.environ["LSB_JOBID"],
                manifest=args.manifest,
            )
        )
    )
    subprocess.run(command, check=True)
    results = {p.parent.name: json.loads(p.read_bytes()) for p in out.rglob("affinity_*.json")}
    if not results:
        raise RuntimeError("No affinity outputs")
    (out / "scores.json").write_text(json.dumps(results, allow_nan=False))
    (out / "finished.json").write_text(
        json.dumps(dict(n=len(results), missing=sorted(set(chosen) - results.keys())))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "output", "plan"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest", "plan-sha256"):
        p.add_argument("--" + key, required=True)
    main(p.parse_args())
