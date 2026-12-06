"""Native Nesso inference with a new ligand conformer and crop per identity."""

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
import tempfile

from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from nesso.data.inference import InferenceDataset, inference_collate, load_standard_aa_mols
from nesso.data.featurizer import NessoFeaturizer
from nesso.data.types import Manifest
from nesso.data.yaml_input import parse_schema
from nesso.model.models.nesso1 import Nesso1

from nesso_inputs import BRD4_SEQUENCE
from nesso_pilot import native_readout


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as src:
        for b in iter(lambda: src.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def features(smi, seed, standard, featurizer):
    mol = Chem.MolFromSmiles(smi)
    explicit = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    if AllChem.EmbedMolecule(explicit, params) < 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(explicit, params) < 0:
            raise ValueError("No conformer")
    conf = Chem.RemoveHs(explicit, sanitize=False)
    if Chem.MolToSmiles(conf) != Chem.MolToSmiles(mol):
        raise ValueError("Conformer identity changed")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        p = folder / "ligand.pkl"
        p.write_bytes(pickle.dumps(conf))
        schema = dict(
            version=1,
            sequences=[
                {"protein": {"id": "A", "sequence": BRD4_SEQUENCE}},
                {"ligand": {"id": "B", "smiles": smi, "conformer": str(p)}},
            ],
            properties=[{"affinity": {"binder": "B"}}],
        )
        struct, record, _, _ = parse_schema(schema, folder, ccd_dict=standard, record_id="brd4")
        (folder / "structures").mkdir()
        struct.dump(folder / "structures" / f"{record.id}.npz")
        ds = InferenceDataset(Manifest([record]), folder, featurizer, folder)
        ds._standard_aa_mols = standard
        row = ds[0]
        if "exception" in row:
            raise ValueError("Native featurization failed")
        batch = {k: v.cuda() for k, v in inference_collate([row]).items() if torch.is_tensor(v)}
    if int(batch["affinity_token_mask"][0].sum()) != mol.GetNumHeavyAtoms():
        raise ValueError("Ligand token mismatch")
    return batch


def main(args):
    assert torch.cuda.device_count() == 1 and os.environ.get("LSB_JOBID")
    cfg = json.loads((args.control / "nesso-plan.json").read_bytes())
    assets = Path(cfg["assets_dir"])
    for f, h in cfg["asset_sha256"].items():
        if sha(assets / f) != h:
            raise ValueError(f)
    dest = args.output / "fresh"
    dest.mkdir()
    standard = load_standard_aa_mols(assets / "ccd.pkl")
    esm = assets / "smoke01/result/esm"
    feat = NessoFeaturizer(esm_emb_dir=esm, esm_emb_dim=1280, esm_num_layers=33)
    model = Nesso1.from_pretrained(str(assets / "checkpoint")).eval().requires_grad_(False).cuda()
    model.use_kernels = False
    model.predict_args = dict(
        model.predict_args or {},
        recycling_steps=5,
        refine_protein_inference=True,
        refine_protein_tokens_budget=256,
        refine_protein_cutoff=22.0,
        affinity_protein_cutoff=15.0,
        pose_protein_cutoff=15.0,
        save_metadata=False,
    )
    panel = json.loads((args.control / "panel.json").read_bytes())
    config = dict(
        model=cfg["asset_sha256"],
        sequence=BRD4_SEQUENCE,
        panel=sha(args.control / "panel.json"),
        esm={p.name: sha(p) for p in esm.glob("*.safetensors")},
        gpu=torch.cuda.get_device_name(),
        recycles=5,
        manifest=args.manifest,
        job=os.environ["LSB_JOBID"],
    )
    (dest / "config.json").write_text(json.dumps(config))
    n = failed = 0
    with (dest / "scores.jsonl").open("x") as f:
        for item in panel:
            repeats = (
                (101, 202, 303) if any(k["group"] == "finalist" for k in item["labels"]) else (101,)
            )
            for seed in repeats:
                row = dict(id=item["id"], seed=seed)
                try:
                    torch.manual_seed(seed)
                    batch = features(item["smiles"], seed, standard, feat)
                    row.update(native_readout(model, batch))
                except (ValueError, RuntimeError) as e:
                    row.update(error=str(e))
                    failed += 1
                n += 1
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if failed == n and n >= 5:
                    raise RuntimeError("First five scores failed")
    (dest / "finished.json").write_text(json.dumps(dict(n=n, failed=failed)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "output", "plan"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest", "plan-sha256"):
        p.add_argument("--" + key, required=True)
    main(p.parse_args())
