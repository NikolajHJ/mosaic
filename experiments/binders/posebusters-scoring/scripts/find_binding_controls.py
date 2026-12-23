"""Find measured low-affinity controls and new structurally anchored targets."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path


MIN_NEGATIVE_NM = 10_000
MAX_POSITIVE_NM = 1_000
AFFINITY = re.compile(r"\s*(>=|<=|>|<|=)?\s*(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*")
PDB = re.compile(r"\b[0-9][A-Za-z0-9]{3}\b")


def structure_map(path):
    chains, by_accession = defaultdict(set), defaultdict(set)
    with gzip.open(path, "rt") as source:
        next(source)
        for row in csv.DictReader(source, delimiter="\t"):
            pdb, chain, accession = row["PDB"].upper(), row["CHAIN"], row["SP_PRIMARY"]
            chains[pdb, chain].add(accession)
            by_accession[accession].add(pdb)
    return chains, by_accession


def read_panel(folder, chain_map, entry_fallback):
    with (folder / "panel.tsv").open(newline="") as stream:
        panel = list(csv.DictReader(stream, delimiter="\t"))
    if len(panel) != 55:
        raise ValueError(f"Expected 55 scored complexes, found {len(panel)}")
    result = []
    for row in panel:
        pdb = row["pdb_id"].upper()
        pair = f"{pdb}_{row['ligand_ccd']}"
        record = json.loads((folder / "pairs" / pair / "prepared.json").read_text())
        chains = sorted({residue["pdb_chain"] for chain in record["chains"] for residue in chain
                         if residue["pocket"]})
        mappings = {chain: sorted(chain_map.get((pdb, chain), ())) for chain in chains}
        identifiers = set().union(*map(set, mappings.values()))
        accession = next(iter(identifiers)) if len(identifiers) == 1 and all(mappings.values()) else None
        method = "SIFTS pocket chains" if accession else None
        if accession is None and not identifiers and pdb in entry_fallback:
            accession = entry_fallback[pdb]
            method = "RCSB entry with a single polymer UniProt accession"
        anchors = []
        for chain in record["chains"]:
            sequence = "".join(residue["letter"] for residue in chain)
            anchors.extend(sequence[max(0, i - 3):i + 4] for i, residue in enumerate(chain)
                           if residue["pocket"])
        result.append({"pair_id": pair, "pdb_id": pdb, "pocket_chain_mapping": mappings,
                       "uniprot": accession, "mapping_method": method, "anchors": anchors})
    return result


def measurements(archive):
    with zipfile.ZipFile(archive) as source:
        member = next(name for name in source.namelist() if name.endswith(".tsv"))
        with source.open(member) as compressed, io.TextIOWrapper(compressed, encoding="utf-8-sig",
                                                                  errors="replace") as stream:
            header = next(stream).rstrip("\r\n").split("\t")
            indexes = {key: header.index(column) for key, column in {
                "reaction": "BindingDB Reactant_set_id",
                "smiles": "Ligand SMILES",
                "monomer": "BindingDB MonomerID",
                "inchikey": "Ligand InChI Key",
                "name": "Target Name",
                "organism": "Target Source Organism According to Curator or DataSource",
                "chains": "Number of Protein Chains in Target (>1 implies a multichain complex)",
                "accession": "UniProt (SwissProt) Primary ID of Target Chain 1",
                "sequence": "BindingDB Target Chain Sequence 1",
                "pdb": "PDB ID(s) for Ligand-Target Complex",
                "ccd": "Ligand HET ID in PDB",
                "doi": "Article DOI",
                "pmid": "PMID",
                "pubchem_aid": "PubChem AID",
                "patent": "Patent Number",
                "url": "Link to Ligand-Target Pair in BindingDB",
            }.items()}
            kd, ki, ic50 = (header.index(f"{endpoint} (nM)") for endpoint in ("Kd", "Ki", "IC50"))
            end = max(indexes.values())
            for line in stream:
                row = line.rstrip("\r\n").split("\t")
                if len(row) <= end or row[indexes["chains"]].strip() != "1":
                    continue
                accession = row[indexes["accession"]].strip()
                if not accession or not row[indexes["smiles"]].strip():
                    continue
                endpoints = (("Kd", kd), ("Ki", ki))
                if row[indexes["pdb"]].strip():
                    endpoints += (("IC50", ic50),)
                for endpoint, index in endpoints:
                    parsed = AFFINITY.fullmatch(row[index])
                    if parsed is None:
                        continue
                    relation, value = parsed.group(1) or "=", float(parsed.group(2))
                    if value > 0:
                        yield row, indexes, accession, endpoint, relation, value


def evidence(row, keys, endpoint, relation, value):
    result = {key: row[keys[key]].strip() for key in
              ("reaction", "smiles", "monomer", "inchikey", "name", "organism",
               "doi", "pmid", "pubchem_aid", "patent", "url")}
    sequence = row[keys["sequence"]].strip()
    result.update(endpoint=endpoint, relation=relation, value_nM=value,
                  assay_sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest() if sequence else None)
    return result


def dataset_search(archive, structures):
    weak, conflict, positive = defaultdict(dict), defaultdict(set), defaultdict(dict)
    for row, keys, accession, endpoint, relation, value in measurements(archive):
        identifier = row[keys["inchikey"]].strip() or row[keys["monomer"]].strip()
        if not identifier:
            continue
        sequence = row[keys["sequence"]].strip()
        assay_key = sequence, endpoint
        linked_pdb = row[keys["pdb"]].strip()
        matched = sorted({pdb.upper() for pdb in PDB.findall(linked_pdb)}
                         & structures.get(accession, set())) if linked_pdb else []
        if matched:
            conflict[accession].add(identifier)
        if endpoint == "IC50" and (not matched or relation not in ("=", "<", "<=") or value > MAX_POSITIVE_NM):
            continue
        if relation in (">", ">=") and value >= MIN_NEGATIVE_NM:
            record = evidence(row, keys, endpoint, relation, value)
            previous = weak[accession].get(identifier)
            if previous is None or (endpoint == "Kd", value) > (previous[0]["endpoint"] == "Kd", previous[0]["value_nM"]):
                weak[accession][identifier] = record, assay_key
        elif relation in ("=", "<", "<=") and value < MIN_NEGATIVE_NM:
            conflict[accession].add(identifier)
            if value <= MAX_POSITIVE_NM or matched:
                rank = (bool(matched), endpoint != "IC50", -value)
                previous = positive[accession].get(assay_key)
                if previous is None or rank > previous[0]:
                    record = evidence(row, keys, endpoint, relation, value)
                    record.update(complex_pdb_ids=matched, reported_ligand_ccd=row[keys["ccd"]].strip())
                    positive[accession][assay_key] = rank, record
    negatives = {}
    for accession, records in weak.items():
        items = [item for key, item in records.items() if key not in conflict.get(accession, ())]
        if items:
            negatives[accession] = sorted(items, key=lambda item: (
                item[0]["endpoint"] != "Kd", -item[0]["value_nM"], item[0]["reaction"]
            ))
    return negatives, positive


def new_targets(original, negatives, positives, structures):
    excluded = {accession for row in original for mapped in row["pocket_chain_mapping"].values()
                for accession in mapped}
    excluded.update(row["uniprot"] for row in original if row["uniprot"])
    targets = []
    for accession in (negatives.keys() & positives.keys()) - excluded:
        if accession not in structures:
            continue
        choices = positives[accession]
        best_key, (_, best) = max(choices.items(), key=lambda item: item[1][0])
        supported = [(negative, key) for negative, key in negatives[accession] if key in choices]
        if supported:
            negative, key = max(supported, key=lambda item: (choices[item[1]][0], item[0]["value_nM"]))
            chosen = choices[key][1]
            if chosen["complex_pdb_ids"] or not best["complex_pdb_ids"]:
                best_key, best = key, chosen
            else:
                negative, key = negatives[accession][0]
        else:
            negative, key = negatives[accession][0]
        targets.append({"uniprot": accession, "target_name": best["name"], "binder": best,
                        "negative": negative, "same_reported_sequence": bool(key[0]) and key[0] == best_key[0],
                        "same_endpoint": key[1] == best_key[1],
                        "negative_count": len(negatives[accession]),
                        "structure_example": (best["complex_pdb_ids"] or sorted(structures[accession]))[0]})
    return sorted(targets, key=lambda row: (not row["binder"]["complex_pdb_ids"],
                                           row["binder"]["value_nM"] > MAX_POSITIVE_NM,
                                           not row["same_reported_sequence"], not row["same_endpoint"],
                                           -row["negative_count"], row["uniprot"]))


def assay_annotations(records, id_path, assay_path):
    reactions = {record["reaction"] for record in records}
    ids = {}
    with zipfile.ZipFile(id_path) as archive, archive.open(archive.namelist()[0]) as stream:
        next(stream)
        for line in stream:
            reaction, assay = line.decode().strip().split("\t", 1)
            if reaction in reactions:
                ids[reaction] = assay
    expected = set(ids.values())
    names = {}
    with zipfile.ZipFile(assay_path) as archive, archive.open(archive.namelist()[0]) as stream:
        reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", errors="replace"), delimiter="\t")
        for row in reader:
            assay = f"{row['ENTRYID']}_{row['ASSAYID']}"
            if assay in expected:
                names[assay] = row["ASSAY_NAME"]
    for record in records:
        assay = ids.get(record["reaction"])
        record.update(bindingdb_assay_id=assay, assay_name=names.get(assay))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("sifts", type=Path)
    parser.add_argument("scored_panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assay-dir", type=Path)
    parser.add_argument("--rcsb-check", type=Path)
    args = parser.parse_args()
    chains, structures = structure_map(args.sifts)
    fallback = {}
    if args.rcsb_check:
        entries = json.loads(args.rcsb_check.read_text())["data"]["entries"]
        for entry in entries:
            entities = [entity["rcsb_polymer_entity_container_identifiers"]["uniprot_ids"]
                        for entity in entry["polymer_entities"]]
            accessions = {accession for ids in entities if ids for accession in ids}
            if all(entities) and len(accessions) == 1:
                fallback[entry["rcsb_id"]] = next(iter(accessions))
    original = read_panel(args.scored_panel, chains, fallback)
    negatives, positives = dataset_search(args.database, structures)
    for row in original:
        found = negatives.get(row["uniprot"], ())
        anchors = row.pop("anchors")
        controls = [record | {"pocket_sequence_match_fraction": (
            sum(anchor in key[0] for anchor in anchors) / len(anchors) if key[0] and anchors else None
        )} for record, key in found]
        controls.sort(key=lambda record: (-(record["pocket_sequence_match_fraction"] or 0),
                                          record["endpoint"] != "Kd", -record["value_nM"]))
        row.update(negative_count=len(controls), negative_examples=controls[:10],
                   pocket_sequence_supported_count=sum(
                       (record["pocket_sequence_match_fraction"] or 0) >= 0.8 for record in controls
                   ))
    additional = new_targets(original, negatives, positives, structures)
    selected = additional[:500]
    evidence_rows = [item for row in original for item in row["negative_examples"]]
    evidence_rows.extend(item for row in selected for item in (row["binder"], row["negative"]))
    assays = args.assay_dir or args.output
    assay_annotations(evidence_rows, assays / "assay-ids.zip", assays / "assays.zip")
    summary = {
        "original_complexes": len(original),
        "original_unique_mapped_uniprot": len({row["uniprot"] for row in original if row["uniprot"]}),
        "original_complexes_unambiguously_mapped": sum(bool(row["uniprot"]) for row in original),
        "original_complexes_with_negatives": sum(row["negative_count"] > 0 for row in original),
        "original_unique_targets_with_negatives": len({row["uniprot"] for row in original if row["negative_count"]}),
        "original_complexes_with_pocket_sequence_support": sum(
            row["pocket_sequence_supported_count"] > 0 for row in original
        ),
        "original_complexes_with_kd_lower_bounds": sum(
            any(record["endpoint"] == "Kd" for record in row["negative_examples"]) for row in original
        ),
        "additional_eligible_targets": len(additional),
        "additional_selected": len(selected),
        "additional_selected_with_binder_complex": sum(bool(row["binder"]["complex_pdb_ids"]) for row in selected),
        "additional_selected_with_binders_at_most_1uM": sum(row["binder"]["value_nM"] <= MAX_POSITIVE_NM for row in selected),
        "additional_selected_with_ic50_binder": sum(row["binder"]["endpoint"] == "IC50" for row in selected),
        "additional_selected_with_kd_lower_bounds": sum(row["negative"]["endpoint"] == "Kd" for row in selected),
        "additional_selected_same_sequence_and_endpoint": sum(row["same_reported_sequence"] and row["same_endpoint"]
                                                               for row in selected),
    }
    for name, result in (("posebusters-negatives", original), ("additional-targets", selected),
                         ("search-summary", summary)):
        (args.output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
