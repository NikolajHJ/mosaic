"""Compare chemistry in the 60M training view with its eligible parent."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from chemistry_profile import GROUP_DEFINITIONS
from sample_view import manifest


VIEW_ID = "64247d04ec1f94d00320bb1e5a0d9c5540419eb37830050d3100775bf4385e18"
ACID = Chem.MolFromSmarts(GROUP_DEFINITIONS["carboxyl"][1])
AMINO_HEAD = Chem.MolFromSmarts("[N;X3,X4;!$(N-*=[O,S,N])]-[CX4]-[CX3](=[OX1])-[OX2H1,OX1-]")
HYDROXYL = Chem.MolFromSmarts("[OX2H1]-[CX4]")
LONG_CHAIN = Chem.MolFromSmarts("~".join(["[C;!R]"] * 8))
QUERIES = {name: Chem.MolFromSmarts(pattern) for name, (_, pattern) in GROUP_DEFINITIONS.items()}
EXACT = ("all", "acyclic", "simple_fatty_acid_c4plus", "linear_fatty_acid_c4plus",
         "simple_fatty_acid_c12plus", "linear_fatty_acid_c12plus")


def fatty_flags(mol):
    """Simple free acyclic acid/carboxylate with C4+ and exactly two O as its only heteroatoms."""
    atoms = list(mol.GetAtoms())
    matches = mol.GetSubstructMatches(ACID)
    if (len(matches) != 1 or mol.GetRingInfo().NumRings()
            or sum(atom.GetAtomicNum() == 8 for atom in atoms) != 2
            or any(atom.GetAtomicNum() not in (6, 8) for atom in atoms)):
        return ()
    carbons = [atom for atom in atoms if atom.GetAtomicNum() == 6]
    if len(carbons) < 4:
        return ()
    linear = all(sum(neighbor.GetAtomicNum() == 6 for neighbor in atom.GetNeighbors()) <= 2
                 for atom in carbons)
    flags = ["simple_fatty_acid_c4plus"]
    if linear:
        flags.append("linear_fatty_acid_c4plus")
    if len(carbons) >= 12:
        flags.append("simple_fatty_acid_c12plus")
        if linear:
            flags.append("linear_fatty_acid_c12plus")
    return flags


def sample_flags(mol, cyclic):
    groups = {key for key, q in QUERIES.items() if mol.HasSubstructMatch(q)}
    flags = ["all", *sorted(groups)]
    if cyclic:
        flags.append("cyclic")
    if rdMolDescriptors.CalcNumAromaticRings(mol):
        flags.append("aromatic_ring")
    if rdMolDescriptors.CalcNumHeterocycles(mol):
        flags.append("heterocycle")
    if "carboxyl" in groups:
        flags.append("cyclic_carboxyl" if cyclic else "acyclic_carboxyl")
    if mol.HasSubstructMatch(AMINO_HEAD):
        flags.append("alpha_amino_acid_motif")
    if cyclic and len(mol.GetSubstructMatches(HYDROXYL)) >= 3:
        if {atom.GetAtomicNum() for atom in mol.GetAtoms()} == {6, 8}:
            flags.append("cyclic_C_O_with_3plus_OH")
    if not cyclic and mol.HasSubstructMatch(LONG_CHAIN):
        flags.append("acyclic_8_carbon_path")
        for head in ("ester", "amide", "ether", "alcohol"):
            if head in groups:
                flags.append(f"acyclic_8_carbon_path_with_{head}")
    if not cyclic and rdMolDescriptors.CalcNumRotatableBonds(mol) >= 20:
        flags.append("acyclic_20plus_rotatable_bonds")
    return flags


def update_tallies(table, flags, size, retained):
    for name in flags:
        table[name, size, "parent"] += 1
        if retained:
            table[name, size, "training"] += 1


def write_counts(path, counts):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "heavy_atoms", "in_parent", "in_training"])
        for name, size in sorted({(name, size) for name, size, _ in counts}):
            writer.writerow([name, size, counts[name, size, "parent"], counts[name, size, "training"]])


def scan(view_path, output, sample_n, seed, chunk=131072):
    view = manifest(view_path, VIEW_ID, "balanced-packed-sparse-view-v1")
    parent_id = view["provenance"]["parent_cache_sha256"]
    parent_path = Path(view["provenance"]["parent_cache"])
    parent = manifest(parent_path, parent_id, "packed-sparse-graph-cache-v1")
    n, n_view = parent["counts"]["train"], view["counts"]["train"]
    if (output.exists() or parent["spec"] != view["spec"] or not 1 <= sample_n <= n
            or parent["rdkit_version"] != rdBase.rdkitVersion):
        raise ValueError("Existing output, incompatible input schema or RDKit, or invalid sample size")
    max_atoms = parent["spec"]["max_nodes"]
    carbon, oxygen = (parent["spec"]["atomic_numbers"].index(element) for element in (6, 8))
    positions = np.sort(np.random.default_rng(seed).choice(n, sample_n, replace=False))
    index_file = view_path / "train.u32"
    with index_file.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != view["files"][index_file.name]["sha256"]:
            raise ValueError("Training membership digest mismatch")
    membership = np.memmap(index_file, dtype="<u4", mode="r")
    if len(membership) != n_view or membership[-1] >= n:
        raise ValueError("Invalid training view indices")
    for start in range(0, n_view - 1, chunk):
        stop = min(start + chunk, n_view - 1)
        if np.any(membership[start:stop] >= membership[start+1:stop+1]):
            raise ValueError("Training view indices must be strictly increasing")

    exact, sampled = Counter(), Counter()
    candidate_count = 0
    graph_hash, offset_hash = hashlib.sha256(), hashlib.sha256()
    with (parent_path / "train.graphs.bin").open("rb") as graphs, (parent_path / "train.offsets.bin").open("rb") as offsets:
        sentinel = offsets.read(8)
        if sentinel != bytes(8):
            raise ValueError("Parent offsets must start at zero")
        offset_hash.update(sentinel)
        byte_position = 0
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            raw_offsets = offsets.read((stop - start) * 8)
            offset_hash.update(raw_offsets)
            ends = np.frombuffer(raw_offsets, dtype="<u8").astype(np.int64)
            if len(ends) != stop - start or ends[0] <= byte_position or np.any(np.diff(ends) <= 0):
                raise ValueError(f"Invalid offsets at parent row {start}")
            raw = graphs.read(int(ends[-1]) - byte_position)
            graph_hash.update(raw)
            block = np.frombuffer(raw, dtype=np.uint8)
            row_end = ends - byte_position
            head = np.r_[0, row_end[:-1]]
            if len(block) != row_end[-1] or np.any(row_end - head < 6):
                raise ValueError(f"Invalid record lengths at parent row {start}")
            size = block[head].astype(np.int64)
            edges = block[head+1].astype(np.int64) + 256 * block[head+2].astype(np.int64)
            smiles_at = head + 3 + 2 * size + 3 * edges
            if (np.any(size < 1) or np.any(size > max_atoms) or np.any(edges < size - 1)
                    or np.any(smiles_at >= row_end)):
                raise ValueError(f"Invalid parent graph header at row {start}")
            acyclic = edges == size - 1
            left, right = membership.searchsorted([start, stop])
            retained = np.zeros(len(size), dtype=bool)
            retained[membership[left:right].astype(np.int64) - start] = True
            for family, mask in [("all", np.ones(len(size), dtype=bool)), ("acyclic", acyclic)]:
                for pop, mask_pop in [("parent", mask), ("training", mask & retained)]:
                    for k, total in enumerate(np.bincount(size[mask_pop], minlength=max_atoms+1)):
                        if total:
                            exact[family, k, pop] += int(total)

            # Fully classify only acyclic records with >= C4 and exactly two O, using packed labels to screen.
            rows = np.flatnonzero(acyclic & (size >= 6))
            columns = np.arange(int(size[rows].max(initial=0)))
            real = columns < size[rows, None]
            labels = block[head[rows, None] + 3 + np.where(real, columns, 0)]
            two_oxygens = ((labels == oxygen) & real).sum(axis=1) == 2
            allowed = ((labels == carbon) | (labels == oxygen) | ~real).all(axis=1)
            possible_acids = rows[two_oxygens & allowed]
            candidate_count += len(possible_acids)
            slo, shi = positions.searchsorted([start, stop])
            sample_rows = positions[slo:shi] - start
            possible_acids_set = set(possible_acids)
            sample_set = set(sample_rows)
            for i in np.union1d(possible_acids, sample_rows):
                mol = Chem.MolFromSmiles(raw[smiles_at[i]:row_end[i]].decode("ascii"))
                if (mol is None or mol.GetNumHeavyAtoms() != size[i] or len(Chem.GetMolFrags(mol)) != 1
                        or mol.GetNumBonds() != edges[i]):
                    raise ValueError(f"RDKit and packed record disagree at parent row {start+i}")
                if i in possible_acids_set:
                    update_tallies(exact, fatty_flags(mol), int(size[i]), retained[i])
                if i in sample_set:
                    update_tallies(sampled, sample_flags(mol, not acyclic[i]), int(size[i]), retained[i])
            byte_position = int(ends[-1])
        if graphs.read(1) or offsets.read(1):
            raise ValueError("Unexpected trailing data")
    if (graph_hash.hexdigest() != parent["files"]["train.graphs.bin"]["sha256"]
            or offset_hash.hexdigest() != parent["files"]["train.offsets.bin"]["sha256"]):
        raise ValueError("Parent packed training file digest mismatch")
    for k in range(1, max_atoms+1):
        if (exact["all", k, "parent"] != view["available_train_active_atom_counts"][str(k)]
                or exact["all", k, "training"] != view["active_atom_counts"]["train"][str(k)]):
            raise ValueError("Census size counts differ from the manifest")
    if sum(sampled["all", k, "parent"] for k in range(1, max_atoms+1)) != sample_n:
        raise ValueError("Sample count differs from the requested budget")
    result = dict(view_id=VIEW_ID, parent_id=parent_id, training_n=n_view, parent_n=n,
                  parent_sample_n=sample_n, seed=seed, candidate_acid_graphs=candidate_count,
                  sample_training_n=sum(sampled["all", k, "training"] for k in range(1, max_atoms+1)),
                  exact_families=EXACT, rdkit_version=rdBase.rdkitVersion)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="family-scan-") as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        write_counts(stage / "exact.csv", exact)
        write_counts(stage / "sample.csv", sampled)
        (stage / "scan.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-n", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    print(json.dumps(scan(args.view, args.output, args.sample_n, args.seed)), flush=True)
