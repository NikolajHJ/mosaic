"""Score experimentally measured positive and negative controls by protein."""

import argparse
import csv
import json
import math
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from find_binding_controls import dataset_search, structure_map
from score_panel import (boltz, collect, error_text, prepare_structure_from_positions,
                         prepare_vina_receptor, protenix, save)


IDS = ["positive", *(f"negative-{i:02d}" for i in range(1, 11))]


def load_json(path):
    return json.loads(path.read_text())


def select(args):
    original = load_json(args.controls / "posebusters-negatives.json")
    additional = load_json(args.controls / "additional-targets.json")
    chain_map, structures = structure_map(args.sifts)
    negatives, _ = dataset_search(args.database, structures)
    groups = []
    for row in original:
        if row["pocket_sequence_supported_count"] < 10:
            continue
        examples = [item for item in row["negative_examples"]
                    if (item["pocket_sequence_match_fraction"] or 0) >= 0.8]
        receipt = load_json(args.scored / "pairs" / row["pair_id"] / "prepared.json")
        groups.append({
            "uniprot": row["uniprot"], "original_pair": row["pair_id"],
            "binder": {"smiles": receipt["smiles"]}, "negatives": examples,
        })

    eligible = [row for row in additional if row["negative_count"] >= 10]
    wanted_pdbs = {pdb for row in eligible for pdb in row["binder"]["complex_pdb_ids"]}
    chains_by_pdb = {}
    for (pdb, chain), accessions in chain_map.items():
        if pdb in wanted_pdbs:
            chains_by_pdb.setdefault(pdb, {})[chain] = sorted(accessions)
    for row in eligible:
        binder = row["binder"]
        records = [record for record, _ in negatives[row["uniprot"]]]
        records.sort(key=lambda item: (
            not binder["assay_sequence_sha256"] or item["assay_sequence_sha256"] != binder["assay_sequence_sha256"],
            item["endpoint"] != binder["endpoint"], item["endpoint"] != "Kd",
            -item["value_nM"], item["reaction"],
        ))
        groups.append({
            "uniprot": row["uniprot"], "binder": binder, "negatives": records[:10],
            "structure_chains": {pdb: chains_by_pdb.get(pdb, {}) for pdb in binder["complex_pdb_ids"]},
        })
    if len(groups) != 351 or len({row["uniprot"] for row in groups}) != 351:
        raise ValueError(f"Expected 351 distinct targets, found {len(groups)}")
    if any(len({row["smiles"] for row in group["negatives"]}) != 10 for group in groups):
        raise ValueError("A target lacks ten distinct negative structures")

    # Put an existing benchmark and a new crystal in the two pilot positions.
    new_index = next(i for i, group in enumerate(groups) if "original_pair" not in group)
    groups.insert(1, groups.pop(new_index))
    save(args.output / "groups.json", groups)
    print(f"Selected {len(groups)} targets and {len(groups) * len(IDS)} molecule assignments", flush=True)


def download(url, output):
    if not output.is_file():
        with urlopen(url, timeout=30) as response:
            contents = response.read()
        temporary = output.with_suffix(output.suffix + ".partial")
        temporary.write_bytes(contents)
        temporary.replace(output)
    return output


def crystal_site(group, folder):
    import numpy as np
    from Bio.PDB import MMCIFParser, PDBIO
    from Bio.PDB.Polypeptide import protein_letters_3to1
    from rdkit import Chem
    from scipy.spatial import cKDTree

    binder = group["binder"]
    codes = set(re.findall(r"[A-Z0-9]+", binder["reported_ligand_ccd"].upper()))
    molecule = Chem.MolFromSmiles(binder["smiles"])
    if molecule is None:
        raise ValueError("The measured binder SMILES is invalid")
    heavy_atoms = molecule.GetNumHeavyAtoms()
    inchikey = Chem.MolToInchiKey(molecule)
    errors = []
    for pdb_id, chain_map in group["structure_chains"].items():
        try:
            cif = download(f"https://files.rcsb.org/download/{pdb_id}.cif", folder / f"{pdb_id}.cif")
            model = next(MMCIFParser(QUIET=True).get_structure(pdb_id, cif).get_models())
            target_atoms = [atom.coord for chain in model
                            if group["uniprot"] in chain_map.get(chain.id, ())
                            for residue in chain if residue.resname in protein_letters_3to1
                            for atom in residue if atom.element not in ("H", "D")]
            if not target_atoms:
                raise ValueError("No atoms on the mapped target chains")
            target_tree = cKDTree(target_atoms)
            candidates = []
            for chain in model:
                for residue in chain:
                    if residue.id[0] == " " or residue.resname in ("HOH", "DOD"):
                        continue
                    xyz = np.asarray([a.coord for a in residue if a.element.upper() not in ("H", "D")])
                    if len(xyz):
                        candidates.append((residue, chain.id, xyz))
            matching_codes = codes & {residue.resname for residue, _, _ in candidates}
            if not matching_codes:
                for code in sorted({residue.resname for residue, _, xyz in candidates
                                    if len(xyz) == heavy_atoms and residue.resname.isalnum()}):
                    try:
                        sdf = download(f"https://files.rcsb.org/ligands/download/{code}_ideal.sdf",
                                       folder / f"{code}_ideal.sdf")
                        ccd_mol = Chem.MolFromMolFile(str(sdf))
                        if ccd_mol and Chem.MolToInchiKey(ccd_mol) == inchikey:
                            matching_codes.add(code)
                    except (OSError, ValueError):
                        continue
            ligands = []
            for residue, chain, xyz in candidates:
                if residue.resname not in matching_codes:
                    continue
                contacts = len({i for neighbors in target_tree.query_ball_point(xyz, 8) for i in neighbors})
                if contacts:
                    ligands.append((contacts, xyz, residue.resname, chain, residue.id[1]))
            if not ligands:
                raise ValueError("The reported crystal ligand was absent from the mapped pocket")
            _, xyz, code, ligand_chain, ligand_id = max(ligands, key=lambda x: x[0])

            # PDBFixer uses PDB chain IDs. Keep protein chains close to this pose
            # and record the author-to-PDB chain mapping for each pocket residue.
            chain_labels = {}
            pocket_tree = cKDTree(xyz)
            for chain in list(model):
                for residue in list(chain):
                    if residue.id[0] != " " or residue.resname not in protein_letters_3to1:
                        chain.detach_child(residue.id)
                coords = np.asarray([a.coord for a in chain.get_atoms() if a.element not in ("H", "D")])
                if not len(coords) or not np.any(pocket_tree.query(coords)[0] < 8):
                    model.detach_child(chain.id)
            letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            for i, chain in enumerate(model):
                original = chain.id
                chain.id = f"__{i}"
                chain_labels[letters[i]] = original
            for label, chain in zip(chain_labels, list(model), strict=True):
                chain.id = label
            writer = PDBIO()
            writer.set_structure(model)
            pdb_file = folder / "native-protein.pdb"
            writer.save(str(pdb_file))
            receptor, chains, box = prepare_structure_from_positions(pdb_file, xyz, folder)
            for chain in chains:
                for residue in chain:
                    residue["author_chain"] = chain_labels[residue["pdb_chain"]]
            return receptor, chains, box, {"pdb_id": pdb_id, "ccd": code, "ligand_chain": ligand_chain,
                                           "ligand_residue": ligand_id, "chain_labels": chain_labels}
        except Exception as error:
            errors.append(f"{pdb_id}: {error_text(error)}")
    raise ValueError("No verified crystal pocket. " + " | ".join(errors))


def vina_engine(receptor, box):
    from vina import Vina

    engine = Vina(sf_name="vina", cpu=1, seed=17, verbosity=0)
    engine.set_receptor(str(receptor))
    # Before loading a ligand, Vina builds grids for every supported atom type.
    engine.compute_vina_maps(center=box["center"], box_size=box["size"])
    return engine


def dock_on_grids(engine, smiles, pose):
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        raise ValueError("Expected a sanitized radical-free molecule")
    mol = Chem.AddHs(mol)
    settings = AllChem.ETKDGv3()
    settings.randomSeed = 17
    if AllChem.EmbedMolecule(mol, settings) != 0:
        raise ValueError("ETKDG did not produce a conformer")
    setup, = MoleculePreparation().prepare(mol)
    ligand, ok, reason = PDBQTWriterLegacy.write_string(setup)
    if not ok:
        raise ValueError(reason)
    engine.set_ligand_from_string(ligand)
    engine.dock(exhaustiveness=4, n_poses=1)
    score = float(engine.energies(n_poses=1)[0, 0])
    if not math.isfinite(score):
        raise ValueError("Nonfinite Vina score")
    engine.write_poses(str(pose), n_poses=1, overwrite=True)
    return score


def adopt_positive(args, group, folder):
    pair = group["original_pair"]
    old = args.scored / "pairs" / pair
    saved = load_json(old / "prepared.json")
    target_dir = folder / "pairs" / "positive"
    target_dir.mkdir(parents=True, exist_ok=True)
    if args.no_msa:
        shutil.copyfile(old / "protenix.json", target_dir / "protenix.json")
        affinity, = (args.scored / "boltz").glob(f"*/predictions/{pair}/affinity_{pair}.json")
        dest = folder / "boltz/boltz_results_group-01/predictions/positive"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(affinity, dest / "affinity_positive.json")
    receptor = args.original_docking / "pairs" / pair / "receptor.pdbqt"
    return receptor, saved["chains"], saved["box"], {"original_pair": pair}, saved["vina_kcal_mol"]


def prepare(args, group, folder):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "prepared-target.json").exists():
        return
    try:
        if "original_pair" in group:
            receptor, chains, box, provenance, old_vina = adopt_positive(args, group, folder)
        else:
            raw, chains, box, provenance = crystal_site(group, folder)
            receptor = None
            old_vina = None
    except Exception as error:
        # Structural preparation is required, so keep a target-level failure receipt.
        save(folder / "preparation-error.json", {"error": error_text(error)})
        raise
    try:
        if receptor is None:
            receptor = prepare_vina_receptor(raw, folder)
        engine = vina_engine(receptor, box)
        grid_error = None
    except Exception as error:
        engine = None
        grid_error = error_text(error)
    for pair, evidence in zip(IDS, [group["binder"], *group["negatives"]], strict=True):
        path = folder / "pairs" / pair
        path.mkdir(parents=True, exist_ok=True)
        if (path / "prepared.json").exists():
            continue
        entry = {"pair_id": pair, "uniprot": group["uniprot"], "class": pair.split("-")[0],
                 "smiles": evidence["smiles"], "evidence": evidence, "chains": chains, "box": box}
        if pair == "positive" and old_vina is not None:
            entry["vina_kcal_mol"] = old_vina
        elif engine is None:
            entry["vina_error"] = grid_error
        else:
            try:
                entry["vina_kcal_mol"] = dock_on_grids(engine, evidence["smiles"], path / "vina-pose.pdbqt")
            except Exception as error:
                entry["vina_error"] = error_text(error)
        save(path / "prepared.json", entry)
        print(f'{group["uniprot"]} {pair} Vina {"ok" if "vina_kcal_mol" in entry else "unavailable"}', flush=True)
    save(folder / "prepared-target.json", provenance)


def target_rows(args, group):
    folder = args.output / "targets" / group["uniprot"]
    if (folder / "prepared-target.json").exists():
        collect(SimpleNamespace(output=folder), IDS, group_size=len(IDS))
        with (folder / "scores-and-contacts.jsonl").open() as source:
            yield from map(json.loads, source)
        return
    error = folder / "preparation-error.json"
    message = load_json(error)["error"] if error.exists() else "Preparation output unavailable"
    for pair, evidence in zip(IDS, [group["binder"], *group["negatives"]], strict=True):
        yield {"uniprot": group["uniprot"], "pair_id": pair, "class": pair.split("-")[0],
               "smiles": evidence["smiles"], "evidence": evidence, "preparation_error": message}


def collect_all(args, groups):
    columns = (
        "uniprot", "pair_id", "class", "smiles", "vina_kcal_mol", "atom_contact",
        "residue_contact", "boltz_affinity_log10_ic50_um", "boltz_binder_probability",
        "protenix_interface_pae_angstrom", "protenix_pocket_pae_angstrom",
        "preparation_error", "vina_error", "contact_error", "pae_error", "boltz_error",
    )
    counts = dict.fromkeys(columns[4:11], 0)
    assignments = 0
    scores = args.output / "scores.tsv.partial"
    contacts = args.output / "scores-and-contacts.jsonl.partial"
    with scores.open("w", newline="") as stream, contacts.open("w") as details:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for group in groups:
            for row in target_rows(args, group):
                writer.writerow(row)
                details.write(json.dumps(row, allow_nan=False) + "\n")
                assignments += 1
                for field in counts:
                    counts[field] += field in row
    scores.replace(args.output / "scores.tsv")
    contacts.replace(args.output / "scores-and-contacts.jsonl")
    save(args.output / "summary.json", {"targets": len(groups), "assignments": assignments,
                                       "available_scores": counts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "prepare", "protenix", "boltz", "collect"))
    for name in ("output", "controls", "database", "sifts", "scored", "original-docking", "cache", "boltz-runtime"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--index", type=int, default=int(os.environ.get("LSB_JOBINDEX", "0")))
    parser.add_argument("--msa-cache", type=Path)
    parser.add_argument("--msa-depth", type=int, default=512)
    parser.add_argument("--no-msa", action="store_true", help="Reproduce historical query-only scores")
    args = parser.parse_args()
    if args.stage == "select":
        select(args)
        return
    groups = load_json(args.output / "groups.json")
    if args.stage == "collect":
        collect_all(args, groups)
        return
    if not 1 <= args.index <= len(groups):
        parser.error("Provide a valid target index")
    group = groups[args.index - 1]
    folder = args.output / "targets" / group["uniprot"]
    if args.stage == "prepare":
        try:
            prepare(args, group, folder)
        except Exception:
            if not (folder / "preparation-error.json").exists():
                raise
            print(load_json(folder / "preparation-error.json")["error"], flush=True)
        return
    if not (folder / "prepared-target.json").exists():
        print(f"{group['uniprot']} has no prepared crystal pocket", flush=True)
        return
    worker = SimpleNamespace(output=folder, cache=args.cache, boltz_runtime=args.boltz_runtime,
                             msa_cache=args.msa_cache, msa_depth=args.msa_depth, no_msa=args.no_msa)
    if args.stage == "protenix":
        from rdkit import Chem

        def atom_count(pair):
            entry = load_json(folder / "pairs" / pair / "prepared.json")
            mol = Chem.MolFromSmiles(entry["smiles"])
            return mol.GetNumHeavyAtoms() if mol else 0

        protenix(worker, sorted(IDS, key=atom_count))
    else:
        boltz(worker, IDS, group_size=len(IDS))


if __name__ == "__main__":
    main()
