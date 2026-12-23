"""Score the fixed PoseBusters panel, using each pair's own crystal structure."""

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def save(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def error_text(error):
    return f"{type(error).__name__}: {error}"


def panel(path, expected_count):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    pairs = [f"{row['pdb_id']}_{row['ligand_ccd']}" for row in rows]
    if len(pairs) != expected_count or len(set(pairs)) != expected_count:
        raise ValueError(f"Expected {expected_count} distinct PoseBusters IDs")
    return pairs


def prepare_structure(pdb_file, ligand, folder):
    return prepare_structure_from_positions(pdb_file, ligand.GetConformer().GetPositions(), folder)


def prepare_structure_from_positions(pdb_file, atoms, folder):
    import numpy as np
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import protein_letters_3to1

    model = next(PDBParser(QUIET=True).get_structure("protein", pdb_file).get_models())
    chains, included = [], set()
    for chain in model:
        residues = []
        for residue in chain:
            letter = protein_letters_3to1.get(residue.resname)
            if residue.id[0] != " " or letter is None:
                continue
            coords = np.array([a.coord for a in residue if a.element.upper() not in ("H", "D")])
            if not coords.size:
                continue
            delta = coords[:, None] - atoms[None, :]
            near = bool(np.min(np.sum(delta ** 2, axis=-1)) < 64)
            residues.append({"pdb_chain": chain.id, "pdb_residue": residue.id[1],
                             "insertion_code": residue.id[2].strip(), "residue_name": residue.resname,
                             "letter": letter, "pocket": near})
        if any(residue["pocket"] for residue in residues):
            included.update((row["pdb_chain"], row["pdb_residue"], row["insertion_code"]) for row in residues)
            chains.append(residues)
    if not chains:
        raise ValueError("No standard protein residues within 8 Å of the crystal ligand")

    receptor = folder / "receptor-input.pdb"
    records = []
    for line in pdb_file.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[16] in " A":
            identity = (line[21], int(line[22:26]), line[26].strip())
            if identity in included:
                records.append(line[:16] + " " + line[17:])
    receptor.write_text("\n".join([*records, "END", ""]))
    protein_length = sum(map(len, chains))
    if protein_length > 640:
        for i, residues in enumerate(chains):
            pocket = [j for j, residue in enumerate(residues) if residue["pocket"]]
            chains[i] = residues[max(0, pocket[0] - 32):pocket[-1] + 33]

    low, high = atoms.min(axis=0), atoms.max(axis=0)
    return receptor, chains, {"center": ((low + high) / 2).tolist(), "size": (high - low + 12).tolist()}


def dock_pair(input_pdb, smiles, box, folder):
    from score_vina import dock

    receptor = prepare_vina_receptor(input_pdb, folder)
    return float(dock(smiles, receptor, box, folder / "vina-pose.pdbqt"))


def prepare_vina_receptor(input_pdb, folder):
    import random
    from openmm import Platform
    from openmm.app import PDBFile
    from pdbfixer import PDBFixer

    os.environ["OPENMM_CPU_THREADS"] = "1"
    fixer = PDBFixer(filename=str(input_pdb), platform=Platform.getPlatformByName("CPU"))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=1701)
    random.seed(1701)
    fixer.addMissingHydrogens(pH=7.4)
    repaired = folder / "receptor-repaired.pdb"
    with repaired.open("w") as stream:
        PDBFile.writeFile(fixer.topology, fixer.positions, stream, keepIds=True)
    receptor = folder / "receptor.pdbqt"
    subprocess.run([sys.executable, "-m", "meeko.cli.mk_prepare_receptor", "--read_pdb",
                    str(repaired), "-p", str(receptor)], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE, text=True)
    return receptor


def prepare_pair(task):
    from rdkit import Chem

    pair, archive, output = task
    folder = output / "pairs" / pair
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "prepared.json"
    if receipt.exists():
        return
    result = {"pair_id": pair}
    try:
        with zipfile.ZipFile(archive) as source:
            protein = folder / "native-protein.pdb"
            sdf = folder / "native-ligand.sdf"
            prefix = f"posebusters_benchmark_set/{pair}/{pair}"
            protein.write_bytes(source.read(f"{prefix}_protein.pdb"))
            sdf.write_bytes(source.read(f"{prefix}_ligand.sdf"))
        ligand = next(iter(Chem.SDMolSupplier(str(sdf), removeHs=True)), None)
        if ligand is None or len(Chem.GetMolFrags(ligand)) != 1:
            raise ValueError("Native ligand is invalid or disconnected")
        smiles = Chem.MolToSmiles(ligand, isomericSmiles=True)
        receptor, chains, box = prepare_structure(protein, ligand, folder)
        result.update(smiles=smiles, chains=chains, box=box)
    except Exception as error:
        result["preparation_error"] = error_text(error)
    else:
        try:
            energy = dock_pair(receptor, smiles, box, folder)
            if not math.isfinite(energy):
                raise ValueError("Nonfinite Vina score")
            result["vina_kcal_mol"] = energy
        except subprocess.CalledProcessError as error:
            result["vina_error"] = error.stderr.strip()[-1800:] if error.stderr else error_text(error)
        except Exception as error:
            result["vina_error"] = error_text(error)
    save(receipt, result)
    print(f"{pair} prepared, Vina {'ok' if 'vina_kcal_mol' in result else 'unavailable'}", flush=True)


def native_features(prepared, msa_paths=None):
    import numpy as np
    from rdkit import Chem
    from protenix.data.featurizer import Featurizer
    from protenix.data.json_to_feature import SampleDictToFeatures
    from protenix.data.tokenizer import AtomArrayTokenizer
    from mosaic.small_molecule.core.features import _jax_features
    from mosaic.small_molecule.core.native_hook import GEOMETRY_FEATURE

    sequences = [{"proteinChain": {"sequence": "".join(r["letter"] for r in chain), "count": 1}}
                 for chain in prepared["chains"]]
    sequences.append({"ligand": {"ligand": prepared["smiles"], "count": 1}})
    imported = SampleDictToFeatures({"name": prepared["pair_id"], "sequences": sequences}).get_atom_array()
    tokens = AtomArrayTokenizer(imported).get_token_array()
    features = Featurizer(tokens, imported, ref_pos_augment=False).get_all_input_features()
    slots = np.flatnonzero(features["is_ligand"])
    owner = features["atom_to_token_idx"]
    ligand = owner[slots]
    protein = np.unique(owner[np.flatnonzero(features["is_protein"])])
    residues = [residue for chain in prepared["chains"] for residue in chain]
    mol = Chem.MolFromSmiles(prepared["smiles"])
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    if (len(protein) != len(residues) or len(np.unique(ligand)) != len(elements)
            or list(np.char.upper(np.asarray(imported.element)[slots].astype(str))) != [e.upper() for e in elements]):
        raise ValueError("Native token or ligand atom order disagrees with the prepared input")
    chain_counts = [np.count_nonzero(features["asym_id"][protein] == index)
                    for index in dict.fromkeys(features["asym_id"][protein].tolist())]
    if chain_counts != list(map(len, prepared["chains"])):
        raise ValueError("Native protein chain order disagrees with the prepared input")
    pocket_indices = np.flatnonzero([residue["pocket"] for residue in residues])
    representatives = np.flatnonzero(np.asarray(imported.distogram_rep_atom_mask))
    representatives = representatives[np.argsort(owner[representatives])]
    if not np.array_equal(owner[representatives], np.arange(len(tokens))):
        raise ValueError("Expected one representative atom per token")

    count = len(tokens)
    features.update(profile=features["restype"].astype(np.float32),
                    deletion_mean=np.zeros(count, dtype=np.float32),
                    msa=features["restype"].argmax(-1).astype(np.int32)[None, :],
                    has_deletion=np.zeros((1, count), dtype=np.float32),
                    deletion_value=np.zeros((1, count), dtype=np.float32))
    if msa_paths is not None:
        from mosaic.protein_msa import protenix_msa_features

        features.update(protenix_msa_features(
            features, [entry["proteinChain"]["sequence"] for entry in sequences[:-1]],
            protein, msa_paths,
        ))
    features["ref_pos"][slots] = 0
    features["ref_atom_name_chars"][slots] = Featurizer.ref_atom_name_chars_encoded(
        tuple(f"Q{i:03d}" for i in range(len(slots)))
    )
    features["has_frame"][ligand] = 0
    features["frame_atom_index"][ligand] = -1
    geometry = np.ones(len(imported), dtype=np.float32)
    geometry[slots] = 0
    features[GEOMETRY_FEATURE] = geometry
    frames = protein[features["has_frame"][protein].astype(bool)]
    return _jax_features(features), ligand, protein[pocket_indices], frames, representatives, residues, pocket_indices, elements, slots


def msa_inputs(args, prepared):
    if getattr(args, "no_msa", False):
        return None
    from mosaic.protein_msa import protein_alignment

    return [protein_alignment("".join(r["letter"] for r in chain),
                              getattr(args, "msa_cache", None), getattr(args, "msa_depth", 512))
            for chain in prepared["chains"]]


def protenix(args, pairs, *, model_loader=None, prepared_root=None, result_root=None):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    from mosaic.losses.structure_prediction import PAE_BINS
    from mosaic.small_molecule.core.protenix import FrozenProtenixTiny, _native_trunk, native_distogram_bins

    jax.config.update("jax_default_matmul_precision", "highest")
    model = (FrozenProtenixTiny.load(cache_dir=args.cache).model
             if model_loader is None else model_loader())
    prepared_root = prepared_root if prepared_root is not None else args.output / "pairs"
    result_root = result_root if result_root is not None else args.output / "pairs"

    @eqx.filter_jit
    def contacts(model, features, ligand, pocket):
        _, key = jax.random.split(jax.random.key(17))
        initial, trunk = _native_trunk(model, features, key)
        logits = model.distogram_head(trunk.z)[ligand[:, None], pocket[None, :], :]
        probabilities = (jax.nn.softmax(logits, axis=-1) * (native_distogram_bins() < 8)).sum(-1)
        return initial, trunk, probabilities

    @eqx.filter_jit
    def pae(model, features, initial, trunk, ligand, frames, reps, slots):
        spaces = features["ref_space_uid"]
        features = features | {"atom_rep_atom_idx": reps,
                               "ref_space_uid": spaces.at[slots].set(spaces.max() + 1 + jnp.arange(slots.size))}
        _, sample_key, confidence_key = jax.random.split(jax.random.key(1717), 3)
        coordinates = model.sample_structures(
            initial_embedding=initial, trunk_embedding=trunk, input_feature_dict=features,
            N_samples=1, N_steps=20, key=sample_key,
        )
        confidence = model.confidence_metrics(
            initial_embedding=initial, trunk_embedding=trunk, input_feature_dict=features,
            coordinates=coordinates, key=confidence_key,
        )
        logits = confidence.pae_logits[0, frames[:, None], ligand[None, :], :]
        return (jax.nn.softmax(logits, axis=-1) * jnp.asarray(PAE_BINS, dtype=logits.dtype)).sum(-1).mean(-1)

    processed = 0
    for pair in pairs:
        folder = result_root / pair
        dest = folder / "protenix.json"
        if dest.exists():
            if not getattr(args, "no_msa", False) and json.loads(dest.read_text()).get("protein_msa_policy") != "unpaired":
                raise ValueError(f"Existing query-only Protenix receipt {dest}; use a fresh output directory")
            continue
        prepared = json.loads((prepared_root / pair / "prepared.json").read_text())
        if "smiles" not in prepared:
            continue
        result = {"protein_msa_policy": "query-only" if getattr(args, "no_msa", False) else "unpaired"}
        try:
            paths = msa_inputs(args, prepared)
            feat, ligand, pocket, frames, reps, residues, indices, elements, slots = native_features(prepared, paths)
            result.update(protein_msa_paths=[str(path) for path in paths] if paths else [],
                          protein_msa_rows=int(feat["msa"].shape[0]))
            initial, trunk, matrix = contacts(model, feat, jnp.asarray(ligand), jnp.asarray(pocket))
            matrix = np.asarray(matrix)
            if not np.isfinite(matrix).all():
                raise ValueError("Nonfinite contact probabilities")
            by_atom, by_residue = matrix.max(axis=1), matrix.max(axis=0)
            result.update(atom_contact=float(by_atom.mean()), residue_contact=float(by_residue.mean()),
                          per_atom_contact=[{"smiles_atom_index": i, "element": element, "probability": float(probability)}
                                            for i, (element, probability) in enumerate(zip(elements, by_atom, strict=True))],
                          per_residue_contact=[residues[i] | {"probability": float(probability)}
                                               for i, probability in zip(indices, by_residue, strict=True)])
        except Exception as error:
            result["contact_error"] = error_text(error)
        else:
            try:
                if not len(frames) or not np.isin(frames, pocket).any():
                    raise ValueError("No valid protein frames in the pocket")
                values = np.asarray(pae(model, feat, initial, trunk, jnp.asarray(ligand), jnp.asarray(frames),
                                        jnp.asarray(reps), jnp.asarray(slots)))
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite PAE")
                result.update(protenix_interface_pae_angstrom=float(values.mean()),
                              protenix_pocket_pae_angstrom=float(values[np.isin(frames, pocket)].mean()))
            except Exception as error:
                result["pae_error"] = error_text(error)
            del initial, trunk
        folder.mkdir(parents=True, exist_ok=True)
        save(dest, result)
        print(f"{pair} Protenix contacts {'ok' if 'atom_contact' in result else 'unavailable'}, "
              f"PAE {'ok' if 'protenix_pocket_pae_angstrom' in result else 'unavailable'}", flush=True)
        processed += 1
        # Bound compiled executable memory for variable-size complexes.
        if processed % 4 == 0:
            jax.clear_caches()
            gc.collect()


def boltz(args, pairs, group=None, group_size=10):
    output = args.output / "boltz"
    output.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    starts = range(0, len(pairs), group_size) if group is None else (group_size * (group - 1),)
    for start in starts:
        inputs = output / f"group-{1 + start // group_size:02d}"
        inputs.mkdir(exist_ok=True)
        for pair in pairs[start:start + group_size]:
            saved_affinity = output / f"boltz_results_{inputs.name}" / "predictions" / pair / f"affinity_{pair}.json"
            if saved_affinity.is_file():
                if not getattr(args, "no_msa", False):
                    config = inputs / f"{pair}.yaml"
                    if not config.is_file() or any(entry["protein"].get("msa") in (None, "empty")
                            for entry in json.loads(config.read_text())["sequences"] if "protein" in entry):
                        raise ValueError(f"Existing query-only Boltz result {saved_affinity}; use a fresh output directory")
                continue
            prepared = json.loads((args.output / "pairs" / pair / "prepared.json").read_text())
            if "smiles" not in prepared:
                continue
            chains = prepared["chains"]
            names = [f"P{i + 1}" for i in range(len(chains))]
            paths = msa_inputs(args, prepared)
            msa_paths = [str(path) for path in paths] if paths else ["empty"] * len(chains)
            sequences = [{"protein": {"id": name, "sequence": "".join(r["letter"] for r in chain), "msa": msa}}
                         for name, chain, msa in zip(names, chains, msa_paths, strict=True)]
            sequences.append({"ligand": {"id": "L", "smiles": prepared["smiles"]}})
            pocket = [[name, i] for name, chain in zip(names, chains, strict=True)
                      for i, residue in enumerate(chain, 1) if residue["pocket"]]
            save(inputs / f"{pair}.yaml", {"version": 1, "sequences": sequences,
                                          "constraints": [{"pocket": {"binder": "L", "contacts": pocket,
                                                                      "max_distance": 8, "force": False}}],
                                          "properties": [{"affinity": {"binder": "L"}}]})
        if not any(inputs.glob("*.yaml")):
            continue
        cmd = [str(args.boltz_runtime / "venv/bin/boltz"), "predict", str(inputs), "--cache",
               str(args.boltz_runtime / "cache"), "--out_dir", str(output), "--accelerator", "gpu",
               "--devices", "1", "--no_kernels", "--seed", "1717", "--recycling_steps", "3",
               "--sampling_steps", "100", "--diffusion_samples", "1", "--sampling_steps_affinity", "100",
               "--diffusion_samples_affinity", "3", "--num_workers", "1", "--preprocessing-threads", "4"]
        with (output / f"{inputs.name}.log").open("a") as log:
            run = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"Boltz {inputs.name} exit {run.returncode}", flush=True)


def collect(args, pairs, group_size=10):
    fields = ("vina_kcal_mol", "atom_contact", "residue_contact", "boltz_affinity_log10_ic50_um",
              "boltz_binder_probability", "protenix_interface_pae_angstrom", "protenix_pocket_pae_angstrom")
    details = []
    for i, pair in enumerate(pairs):
        folder = args.output / "pairs" / pair
        prepared = json.loads((folder / "prepared.json").read_text())
        scores = folder / "protenix.json"
        record = prepared | (json.loads(scores.read_text()) if scores.exists() else {})
        if not scores.exists():
            record.update(contact_error="No Protenix output", pae_error="No Protenix output")
        group = 1 + i // group_size
        affinity = (args.output / "boltz" / f"boltz_results_group-{group:02d}"
                    / "predictions" / pair / f"affinity_{pair}.json")
        if affinity.is_file():
            try:
                data = json.loads(affinity.read_text())
                value, probability = float(data["affinity_pred_value"]), float(data["affinity_probability_binary"])
                if not math.isfinite(value) or not math.isfinite(probability):
                    raise ValueError("Nonfinite Boltz score")
                record.update(boltz_affinity_log10_ic50_um=value, boltz_binder_probability=probability)
            except (KeyError, ValueError, TypeError) as error:
                record["boltz_error"] = error_text(error)
        else:
            record["boltz_error"] = f"No affinity output. See boltz/group-{group:02d}.log"
        details.append(record)
    scores = args.output / "scores.tsv"
    columns = ("pair_id", "smiles", *fields, "preparation_error", "vina_error", "contact_error", "pae_error", "boltz_error")
    with scores.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(details)
    with (args.output / "scores-and-contacts.jsonl").open("w") as stream:
        for row in details:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    counts = {field: sum(field in row for row in details) for field in fields}
    save(args.output / "summary.json", {"pairs": len(details), "available_scores": counts,
                                       "complete_pairs": sum(all(field in row for field in fields) for row in details)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "archive", "output", "cache", "boltz-runtime"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "protenix", "boltz", "collect"), default="all")
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument("--group", type=int, default=int(os.environ.get("LSB_JOBINDEX", "0")) or None)
    parser.add_argument("--protenix-groups", type=Path)
    parser.add_argument("--msa-cache", type=Path)
    parser.add_argument("--msa-depth", type=int, default=512)
    parser.add_argument("--no-msa", action="store_true", help="Reproduce historical query-only scores")
    args = parser.parse_args()
    pairs = panel(args.panel, args.expected_count)
    if args.stage == "protenix":
        if args.protenix_groups:
            groups = json.loads(args.protenix_groups.read_text())
            if args.group is None or not 1 <= args.group <= len(groups):
                parser.error("Select a Protenix group")
            pairs = groups[args.group - 1]
        protenix(args, pairs)
        return
    if args.stage == "boltz":
        if args.group is not None and not 1 <= args.group <= (len(pairs) + 9) // 10:
            parser.error("Select an existing Boltz group")
        boltz(args, pairs, args.group)
        return
    if args.stage == "collect":
        collect(args, pairs)
        return
    tasks = [(pair, args.archive, args.output) for pair in pairs]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare_pair, tasks))
    run = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--stage", "protenix"])
    print(f"Protenix stage exit {run.returncode}", flush=True)
    boltz(args, pairs)
    collect(args, pairs)


if __name__ == "__main__":
    main()
