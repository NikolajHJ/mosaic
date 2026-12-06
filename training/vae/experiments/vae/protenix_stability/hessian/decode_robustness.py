"""Test local decoding robustness without optimizing or calling a protein model."""

import hashlib
from pathlib import Path
import os
import sys

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from latentmol.evaluation.evaluate import load_model
from latentmol.design.latent_protenix import _model_identity
from .argmax_blend import read_state, decode, graph_id, write_json, file_sha256
from .trajectory import _observe, check_model


def run(out, checkpoint, source):
    torch.set_num_threads(2)
    model, _ = load_model(checkpoint, "cpu")
    model.eval().requires_grad_(False)
    identity = _model_identity(model)
    digest = file_sha256(checkpoint)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def printmol(s):
        return fp.GetFingerprint(Chem.MolFromSmiles(s))

    rng = np.random.default_rng(60610)
    directions = rng.normal(size=(16, 256))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.concatenate([directions, -directions])
    dest = out / "decode"
    dest.mkdir()
    cases = []
    checked = {}
    for seed in (17, 18, 29):
        base = out.parent / "20261204-base-gap-01" / f"base-{seed}"
        contract = read_state(base / "contract.json")
        assert contract["vae"] == identity and contract["checkpoint"] == digest
        active = torch.zeros(model.spec.max_nodes, dtype=torch.bool)
        active[contract["active_slots"]] = True
        states = [("founder", base / "founder.json")]
        for arm, target in read_state(base / "finished.json")["arms"].items():
            states.extend(
                [
                    (arm + "-best", base / arm / f"step-{target['best_step']:04d}.json"),
                    (arm + "-end", base / arm / "step-0030.json"),
                ]
            )
        for name, path in states:
            r = read_state(path)
            z = np.asarray(r["latent"], dtype=np.float32)
            key = hashlib.sha256(z.tobytes() + active.numpy().tobytes()).hexdigest()
            cases.append(dict(seed=seed, name=name, key=key, source=file_sha256(path)))
            if key in checked:
                continue
            g = decode(model, active, z)
            gid = graph_id(g)
            assert _observe(g, None, active, model.spec)["smiles"] == r["smiles"]
            ref = printmol(r["smiles"]) if r["valid"] else None
            draws = []
            for radius in (0.025, 0.1, 0.5):
                for j, vec in enumerate(directions):
                    altered = decode(model, active, (z + radius * vec).astype(np.float32))
                    k = _observe(altered, g, active, model.spec)
                    sim = (
                        DataStructs.TanimotoSimilarity(ref, printmol(k["smiles"]))
                        if k["valid"] and ref is not None
                        else None
                    )
                    draws.append(
                        dict(
                            j=j,
                            radius=radius,
                            valid=k["valid"],
                            similarity=sim,
                            same_labels=graph_id(altered) == gid,
                            smiles=k["smiles"],
                            changes=k["hard_changes_from_previous"],
                        )
                    )
            checked[key] = dict(valid=r["valid"], smiles=r["smiles"], draws=draws)
    check_model(model, identity)
    write_json(dest / "readouts.json", dict(cases=cases, checked=checked))
    write_json(
        dest / "finished.json",
        dict(
            checkpoint=digest,
            source=source,
            nstates=len(checked),
            job=os.environ["LSB_JOBID"],
            samples=sum(len(r["draws"]) for r in checked.values()),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
