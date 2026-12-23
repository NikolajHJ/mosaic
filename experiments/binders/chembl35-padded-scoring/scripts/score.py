"""Select, prepare and score the ChEMBL35 strong/weak pairs."""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from score_panel import save, error_text, prepare_structure_from_positions, prepare_vina_receptor
from score_control_groups import download, dock_on_grids, vina_engine
from select_controls import candidates, diverse, matched
from mosaic.protein_msa import protein_alignment


IDS = ("positive", "negative")
DEPTH = 128
SHARDS = 5


def load(path):
    return json.loads(path.read_text())


def select(args):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    rows = diverse(matched(candidates(args.data, 0.8, 10)), 0.8)
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    groups = []
    for target, entries in sorted(matched(rows).items()):
        # The existing diversity selector seeds each group with its most
        # dissimilar strong/weak pair; retain those exact assignments.
        positive, negative = entries[:2]
        assert (positive["class"], negative["class"]) == ("strong", "weak")
        fp = [fingerprint.GetFingerprint(Chem.MolFromSmiles(row["smiles"])) for row in (positive, negative)]
        groups.append(dict(uniprot=target, positive=positive, negative=negative,
                           paired_tanimoto=DataStructs.TanimotoSimilarity(*fp)))
    if len(groups) != 146:
        raise ValueError(f"Expected 146 matched targets from the threshold sweep, found {len(groups)}")
    save(args.output / "groups.json", groups)


def crystal_site(group, folder):
    import numpy as np
    from Bio.PDB import MMCIFParser, PDBIO
    from Bio.PDB.Polypeptide import protein_letters_3to1
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from scipy.spatial import cKDTree

    binder = group["positive"]
    pdb_id = binder["pdb_id"]
    chain_name = binder["pdb_chain"].split("_", 1)[1]
    cif = download(f"https://files.rcsb.org/download/{pdb_id}.cif", folder / f"{pdb_id}.cif")
    model = next(MMCIFParser(QUIET=True).get_structure(pdb_id, cif).get_models())
    target = model[chain_name]
    coordinates = [a.coord for r in target if r.id[0] == " " and r.resname in protein_letters_3to1
                   for a in r if a.element.upper() not in ("H", "D")]
    tree = cKDTree(coordinates)
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    query = fingerprint.GetFingerprint(Chem.MolFromSmiles(binder["smiles"]))
    ligands = []
    for chain in model:
        for residue in chain:
            if residue.id[0] == " " or residue.resname in {"HOH", "DOD"}:
                continue
            xyz = np.asarray([a.coord for a in residue if a.element.upper() not in ("H", "D")])
            if len(xyz) < 8:
                continue
            contacts = len({i for neighbors in tree.query_ball_point(xyz, 8) for i in neighbors})
            if not contacts:
                continue
            code = residue.resname
            try:
                sdf = download(f"https://files.rcsb.org/ligands/download/{code}_ideal.sdf", folder / f"{code}_ideal.sdf")
                mol = Chem.MolFromMolFile(str(sdf))
                similarity = DataStructs.TanimotoSimilarity(query, fingerprint.GetFingerprint(mol)) if mol else 0.0
            except Exception:
                similarity = 0.0
            ligands.append((similarity, contacts, len(xyz), code, chain.id, residue.id[1], xyz))
    if not ligands:
        raise ValueError("Representative PDB has no contacting crystallographic ligand with at least eight heavy atoms")
    similarity, contacts, _, code, ligand_chain, ligand_id, xyz = max(ligands, key=lambda x: x[:3])
    # Keep only the accession-mapped chain. The same crystal reference site
    # defines both readouts, without passing its ligand pose into either model.
    for chain in list(model):
        if chain.id != chain_name:
            model.detach_child(chain.id)
    for residue in list(target):
        if residue.id[0] != " " or residue.resname not in protein_letters_3to1:
            target.detach_child(residue.id)
    target.id = "A"
    writer = PDBIO()
    writer.set_structure(model)
    pdb = folder / "native-protein.pdb"
    writer.save(str(pdb))
    receptor, chains, box = prepare_structure_from_positions(pdb, xyz, folder)
    return receptor, chains, box, dict(pdb_id=pdb_id, author_chain=chain_name, reference_ccd=code,
                                      reference_ligand_chain=ligand_chain, reference_ligand_residue=ligand_id,
                                      reference_binder_similarity=similarity, reference_contacts=contacts)


def prepare_target(args, group):
    folder = args.output / "targets" / group["uniprot"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "prepared-target.json").exists():
        return
    try:
        receptor, chains, box, provenance = crystal_site(group, folder)
    except Exception as error:
        save(folder / "preparation-error.json", {"error": error_text(error)})
        return
    try:
        engine = vina_engine(prepare_vina_receptor(receptor, folder), box)
        docking_error = None
    except Exception as error:
        engine, docking_error = None, error_text(error)
    try:
        msa = [str(protein_alignment("".join(r["letter"] for r in chain), args.msa_cache, DEPTH)) for chain in chains]
        msa_error = None
    except Exception as error:
        msa, msa_error = [], error_text(error)
    for pair in IDS:
        dest = folder / "pairs" / pair
        dest.mkdir(parents=True, exist_ok=True)
        entry = group[pair] | dict(pair_id=pair, chains=chains, box=box,
                                   provenance=provenance, paired_tanimoto=group["paired_tanimoto"],
                                   msa_paths=msa, msa_error=msa_error)
        try:
            if docking_error:
                raise ValueError(docking_error)
            entry["vina_kcal_mol"] = dock_on_grids(engine, entry["smiles"], dest / "vina-pose.pdbqt")
        except Exception as error:
            entry["vina_error"] = error_text(error)
        save(dest / "prepared.json", entry)
    save(folder / "prepared-target.json", provenance)
    print(group["uniprot"], "prepared", "MSA OK" if msa else msa_error, flush=True)


def prepare(args, groups):
    for group in groups[(args.index - 1) * 8:args.index * 8]:
        prepare_target(args, group)


def plan(args, groups):
    from rdkit import Chem

    prepared = []
    for group in groups:
        target = group["uniprot"]
        folder = args.output / "targets" / target
        if not (folder / "prepared-target.json").exists():
            continue
        rows = [load(folder / "pairs" / pair / "prepared.json") for pair in IDS]
        if not all(row["msa_paths"] for row in rows):
            continue
        size = sum(map(len, rows[0]["chains"])) + max(Chem.MolFromSmiles(row["smiles"]).GetNumHeavyAtoms() for row in rows)
        prepared.append((size, target))
    # The array partitions adjacent sizes so each resident worker needs a
    # single atom/token shape and avoids excessive padding for short targets.
    ordered = [target for _, target in sorted(prepared)]
    shards = [ordered[i * len(ordered) // SHARDS:(i + 1) * len(ordered) // SHARDS] for i in range(SHARDS)]
    save(args.output / "plan.json", {"shards": shards, "eligible_targets": len(ordered), "msa_depth": DEPTH})


def protenix(args, targets):
    from padded_protenix import score_shard

    score_shard(args, [(target, pair) for target in targets for pair in IDS])


def boltz(args, targets):
    from score_panel import boltz as predict

    if not targets:
        return
    shard = args.output / "boltz-shards" / f"shard-{args.index:02d}"
    shard.mkdir(parents=True, exist_ok=True)
    names = []
    for target in targets:
        for pair in IDS:
            name = f"{target}-{pair}"
            names.append(name)
            folder = shard / "pairs" / name
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.output / "targets" / target / "pairs" / pair / "prepared.json",
                            folder / "prepared.json")
    predict(SimpleNamespace(output=shard, boltz_runtime=args.boltz_runtime,
                            msa_cache=args.msa_cache, msa_depth=DEPTH, no_msa=False), names, group_size=len(names))
    for target in targets:
        for pair in IDS:
            name = f"{target}-{pair}"
            affinity = shard / "boltz" / "boltz_results_group-01" / "predictions" / name / f"affinity_{name}.json"
            if affinity.exists():
                dest = args.output / "targets" / target / "boltz" / "boltz_results_group-01" / "predictions" / pair
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(affinity, dest / f"affinity_{pair}.json")


def collect(args, groups):
    from score_panel import collect as collect_target

    rows = []
    for group in groups:
        folder = args.output / "targets" / group["uniprot"]
        if (folder / "prepared-target.json").exists():
            collect_target(SimpleNamespace(output=folder), IDS, group_size=2)
            rows.extend(map(json.loads, (folder / "scores-and-contacts.jsonl").read_text().splitlines()))
        else:
            error = folder / "preparation-error.json"
            message = load(error)["error"] if error.exists() else "Preparation did not complete"
            rows.extend(group[pair] | {"pair_id": pair, "preparation_error": message} for pair in IDS)
    fields = sorted({key for row in rows for key in row} - {"chains", "box", "provenance", "msa_paths",
                                                             "protein_msa_paths", "per_atom_contact", "per_residue_contact"})
    with (args.output / "scores.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "scores-and-contacts.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    metrics = ("vina_kcal_mol", "atom_contact", "residue_contact", "boltz_affinity_log10_ic50_um",
               "boltz_binder_probability", "protenix_interface_pae_angstrom", "protenix_pocket_pae_angstrom")
    save(args.output / "summary.json", {"targets": len(groups), "assignments": len(rows),
                                       "available": {key: sum(key in row for row in rows) for key in metrics},
                                       "complete": sum(all(key in row for key in metrics) for row in rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "prepare", "plan", "protenix", "boltz", "collect"))
    for name in ("output", "data", "msa-cache", "assets", "checkpoint", "boltz-runtime"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--index", type=int, default=int(os.environ.get("LSB_JOBINDEX", "0")))
    args = parser.parse_args()
    if args.stage == "select":
        select(args)
        return
    groups = load(args.output / "groups.json")
    if args.stage in {"protenix", "boltz"}:
        groups = load(args.output / "plan.json")["shards"][args.index - 1]
    globals()[args.stage](args, groups)


if __name__ == "__main__":
    main()
