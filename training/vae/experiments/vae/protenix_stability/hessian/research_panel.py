"""Freeze a score-blind BRD4 assay panel and the already selected optimization graphs."""

from pathlib import Path
import json
import sys
from rdkit import Chem


def read(path):
    return json.loads(path.read_bytes())


def build(root):
    items = {}

    def add(smi, **tags):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError(smi)
        smi = Chem.MolToSmiles(mol)
        entry = items.setdefault(smi, dict(smiles=smi, heavy=mol.GetNumHeavyAtoms(), labels=[]))
        entry["labels"].append(tags)

    indices = next((root / "history").glob("*/dock-101/plan.json"))
    for k, v in read(indices)["selected"].items():
        add(v, group="finalist", name=k)
        if k == "JQ1":
            assert v.count("@@") == 1
            add(v.replace("@@", "@"), group="finalist", name="JQ1-inverted")
    for seed in (17, 18, 29):
        d = root / "history" / "20261204-base-gap-01" / f"base-{seed}"
        for v in sorted({s["smiles"] for t in d.glob("*/step-*.json") if (s := read(t))["valid"]}):
            add(v, group="base", seed=seed)
    assays = {"CHEMBL4836631": (22, 30, 28), "CHEMBL5732833": (25, 25, 29)}
    counts = dict.fromkeys(assays, 0)
    for path in sorted((root / "chembl").glob("page-*.json")):
        for row in read(path)["activities"]:
            a = row["assay_chembl_id"]
            smi = row["canonical_smiles"]
            if (
                a not in assays
                or not smi
                or "." in smi
                or row["data_validity_comment"]
                or row["potential_duplicate"]
                or row["standard_relation"] != "="
                or not row["standard_value"]
            ):
                continue
            mol = Chem.MolFromSmiles(smi)
            lo, hi, _ = assays[a]
            if mol is None or not lo <= mol.GetNumHeavyAtoms() <= hi:
                continue
            if row["standard_units"] != "nM" or row["standard_type"] != "IC50":
                raise ValueError(a)
            add(
                smi,
                group=a,
                nm=float(row["standard_value"]),
                document=row["document_chembl_id"],
                compound=row["molecule_chembl_id"],
                activity=row["activity_id"],
            )
            counts[a] += 1
    assert counts == {a: spec[2] for a, spec in assays.items()}
    records = sorted(items.values(), key=lambda t: t["smiles"])
    for i, r in enumerate(records):
        r["id"] = f"lig{i:03d}"
    with (root / "panel.json").open("x") as f:
        json.dump(records, f, indent=2)
    print(len(records), counts)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
