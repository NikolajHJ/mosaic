"""Dock each distinct valid argmax decode from the saved trajectory cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile

from rdkit import Chem, rdBase

from molecules import saved_decodes
from source import atomic, read


def saved_smiles(cache):
    runs = read(cache / "capture.json")["runs"]
    for key in sorted(runs, key=lambda k: not k.startswith("block-krylov16")):
        info = runs[key]
        root = cache / key
        files = [root / "founder.json"]
        for arm in info["observed"]:
            files.extend(root / arm / f"step-{i:04d}.json" for i in range(1, info["n"] + 1))
        for path in files:
            if path.exists():
                state = read(path)
                for row in state.get("arms", {"single": state}).values():
                    if row.get("valid") and row.get("smiles"):
                        yield row["smiles"]
    for row in saved_decodes(cache, read(cache / "original/contract.json")).values():
        if row.get("smiles"):
            yield row["smiles"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "docking-module", "vina", "receptor", "box"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("mosaic_docking", args.docking_module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = {"docking": {"box": read(args.box), "receptor_pdbqt": str(args.receptor)}}
    output = args.records / "vina.json"
    with tempfile.TemporaryDirectory(prefix="vina-saved-") as work:
        evaluator = module.Docking(target, Path(work), executable=args.vina, exhaustiveness=1,
                                   num_modes=3, timeout=90)
        protocol = {**evaluator.metadata, "rdkit": rdBase.rdkitVersion,
                    "receptor_sha256": hashlib.sha256(args.receptor.read_bytes()).hexdigest()}
        protocol.pop("receptor_pdbqt")
        cache = read(output) if output.is_file() else {"protocol": protocol, "molecules": {}}
        if cache["protocol"] != protocol:
            raise ValueError("Docking settings differ from the saved scores")
        found = cache["molecules"]
        remaining = list(dict.fromkeys(smiles for smiles in saved_smiles(args.records) if smiles not in found))
        print(f"{len(remaining)} distinct molecules to dock", flush=True)

        def score(item):
            index, smiles = item
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                    raise ValueError("Argmax decode does not contain one sanitizable component")
                metrics, _ = evaluator.evaluate(mol, index)
                value = float(metrics["vina"])
                if not math.isfinite(value):
                    raise ValueError("Nonfinite Vina score")
                return smiles, {"score": value}
            except (RuntimeError, ValueError) as error:
                return smiles, {"score": None, "failure": str(error)}

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, (smiles, result) in enumerate(pool.map(score, enumerate(remaining)), 1):
                found[smiles] = result
                if i % 10 == 0 or i == len(remaining):
                    atomic(output, json.dumps(cache, allow_nan=False).encode())
                    print(f"{i}/{len(remaining)} attempted", flush=True)


if __name__ == "__main__":
    main()
