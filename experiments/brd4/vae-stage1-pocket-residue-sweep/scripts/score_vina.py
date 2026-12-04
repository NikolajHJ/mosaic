"""Dock each distinct sanitized Stage 1 graph and log one row per saved state."""

import argparse
import json
from pathlib import Path

from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem
from vina import Vina


def dock(smiles, receptor, box, pose):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        raise ValueError("Expected a sanitized radical-free molecule")
    molecule = Chem.AddHs(molecule)
    settings = AllChem.ETKDGv3()
    settings.randomSeed = 17
    if AllChem.EmbedMolecule(molecule, settings) != 0:
        raise ValueError("ETKDG did not produce a conformer")
    setup, = MoleculePreparation().prepare(molecule)
    ligand, ok, reason = PDBQTWriterLegacy.write_string(setup)
    if not ok:
        raise ValueError(reason)
    engine = Vina(sf_name="vina", cpu=1, seed=17, verbosity=0)
    engine.set_receptor(str(receptor))
    engine.set_ligand_from_string(ligand)
    engine.compute_vina_maps(center=box["center"], box_size=box["size"])
    engine.dock(exhaustiveness=4, n_poses=1)
    affinity = float(engine.energies(n_poses=1)[0, 0])
    engine.write_poses(str(pose), n_poses=1)
    return affinity


def main(args):
    with (args.stage / "hard_readouts.jsonl").open() as stream:
        readouts = [json.loads(line) for line in stream]
    box = json.loads((args.pocket / "box.json").read_text())
    receptor = args.pocket / "receptor.pdbqt"
    args.output.mkdir(parents=True, exist_ok=False)
    cache = {}
    with (args.output / "vina.jsonl").open("x", buffering=1) as stream:
        for record in readouts[:args.limit]:
            state = record["state"]
            smiles = record["canonical_smiles"]
            if not smiles or record["fragment_count"] != 1:
                result = {"vina_kcal_mol": None, "vina_status": "invalid_or_disconnected"}
            else:
                if smiles not in cache:
                    pose = args.output / f"state-{state:03d}.pdbqt"
                    try:
                        score = dock(smiles, receptor, box, pose)
                    except (ValueError, RuntimeError, TypeError, IndexError) as error:
                        cache[smiles] = {"vina_kcal_mol": None, "vina_status": "docking_failed",
                                         "reason": str(error)}
                    else:
                        cache[smiles] = {"vina_kcal_mol": score, "vina_status": "ok",
                                         "pose": pose.name, "docked_state": state}
                result = cache[smiles]
            stream.write(json.dumps({"state": state, "smiles": smiles} | result, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "pocket", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    main(parser.parse_args())

