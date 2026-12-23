"""Repeat the grouped Protenix readouts with the verified Base checkpoint."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from score_panel import save, protenix


REQUIRED = ("vina_kcal_mol", "boltz_affinity_log10_ic50_um", "boltz_binder_probability")
METRICS = (
    "atom_contact", "residue_contact",
    "protenix_interface_pae_angstrom", "protenix_pocket_pae_angstrom",
)
ERRORS = ("contact_error", "pae_error", "scoring_error")
MODEL = "protenix_base_default_v1.0.0"


def finite_score(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def pair_path(row):
    return Path(row["uniprot"]) / "pairs" / row["pair_id"]


def prepare_plan(source, output, batch_size, target_limit=None):
    with (source / "scores.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        columns = reader.fieldnames or []
        if not {"uniprot", "pair_id", "class", *REQUIRED}.issubset(columns):
            raise ValueError("Missing grouped score columns")
        selected = [row for row in reader if all(finite_score(row[field]) for field in REQUIRED)]
    if not selected or len({pair_path(row) for row in selected}) != len(selected):
        raise ValueError("Expected distinct eligible protein–ligand assignments")

    groups = defaultdict(list)
    sizes = {}
    for row in selected:
        pair = pair_path(row)
        prepared = json.loads((source / "targets" / pair / "prepared.json").read_text())
        if (prepared["uniprot"], prepared["pair_id"], prepared["smiles"]) != (
            row["uniprot"], row["pair_id"], row["smiles"]
        ):
            raise ValueError(f"Prepared input does not match the saved scores for {pair}")
        sizes[row["uniprot"]] = sum(map(len, prepared["chains"]))
        groups[row["uniprot"]].append(pair.as_posix())

    # Keep one protein together and put the larger inputs first.
    targets = sorted(groups, key=lambda target: (-sizes[target], target))
    if target_limit is not None:
        classes = defaultdict(set)
        for row in selected:
            classes[row["uniprot"]].add(row["class"])
        matched = [target for target in targets if classes[target] == {"positive", "negative"}]
        if target_limit > len(matched):
            raise ValueError(f"Only {len(matched)} proteins have both classes")
        # Sample across protein lengths, including the longest and shortest.
        positions = [round(i * (len(matched) - 1) / max(target_limit - 1, 1))
                     for i in range(target_limit)]
        targets = [matched[i] for i in positions]
        selected_targets = set(targets)
        selected = [row for row in selected if row["uniprot"] in selected_targets]
    chunks = [targets[start:start + batch_size] for start in range(0, len(targets), batch_size)]
    batches = [[pair for target in chunk for pair in groups[target]] for chunk in chunks]
    pilot_targets = dict.fromkeys((targets[0], targets[len(targets) // 2], targets[-1]))
    pilot = [groups[target][0] for target in pilot_targets]
    output.mkdir(parents=True, exist_ok=True)
    save(output / "plan.json", {"fields": columns, "rows": selected, "batches": batches, "pilot": pilot})
    print(json.dumps({"assignments": len(selected), "targets": len(targets), "batches": len(batches),
                      "classes": Counter(row["class"] for row in selected), "pilot": pilot,
                      "pilot_protein_tokens": [sizes[target] for target in pilot_targets],
                      "selected_proteins": [{"uniprot": target, "protein_tokens": sizes[target],
                                             "assignments": len(groups[target])} for target in targets]}))


def load_base(assets, checkpoint):
    from mosaic.small_molecule.core.features import bootstrap_native_assets
    from mosaic.small_molecule.core.native_hook import with_geometry_hook

    for suffix in (".eqx", ".skeleton.pkl"):
        if not Path(str(checkpoint) + suffix).is_file():
            raise FileNotFoundError(f"Missing Base checkpoint file {checkpoint}{suffix}")
    bootstrap_native_assets(assets, include_model=False)
    import equinox as eqx
    import protenix.backend as backend

    backend._CACHE_DIR = str(assets)
    model = backend.load_model(str(checkpoint))
    model = eqx.tree_at(lambda m: m.msa_module.training, model, False)
    return with_geometry_hook(model)


def result_path(output, pair):
    return output / "targets" / pair / "protenix.json"


def score(args, pairs):
    from functools import partial

    missing = []
    for pair in pairs:
        path = result_path(args.output, pair)
        if not path.exists():
            missing.append(pair)
        elif not args.no_msa and json.loads(path.read_text()).get("protein_msa_policy") != "unpaired":
            raise ValueError(f"Existing query-only Protenix receipt {path}; use a fresh output directory")
    if missing:
        protenix(
            SimpleNamespace(output=args.output, msa_cache=args.msa_cache,
                            msa_depth=args.msa_depth, no_msa=args.no_msa),
            missing,
            model_loader=partial(load_base, args.assets.resolve(), args.checkpoint.resolve()),
            prepared_root=args.source / "targets",
            result_root=args.output / "targets",
        )


def read_result(output, pair):
    path = result_path(output, pair)
    if not path.is_file():
        return {"scoring_error": "No Protenix-Base output"}
    return json.loads(path.read_text())


def collect(output, plan):
    fields = (*plan["fields"], *(f"base_{key}" for key in (*METRICS, *ERRORS)))
    scores = output / "scores.tsv.partial"
    details = output / "scores-and-contacts.jsonl.partial"
    availability = dict.fromkeys(METRICS, 0)
    complete = 0
    with scores.open("w", newline="") as score_stream, details.open("w") as detail_stream:
        writer = csv.DictWriter(score_stream, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        for row in plan["rows"]:
            result = read_result(output, pair_path(row))
            base = {f"base_{key}": result[key] for key in (*METRICS, *ERRORS) if key in result}
            writer.writerow(row | base)
            detail_stream.write(json.dumps(row | {f"base_{key}": val for key, val in result.items()},
                                           allow_nan=False) + "\n")
            for key in METRICS:
                availability[key] += finite_score(result.get(key))
            complete += all(finite_score(result.get(key)) for key in METRICS)
    scores.replace(output / "scores.tsv")
    details.replace(output / "scores-and-contacts.jsonl")
    summary = {"checkpoint": MODEL, "assignments": len(plan["rows"]),
               "targets": len({row["uniprot"] for row in plan["rows"]}),
               "classes": dict(Counter(row["class"] for row in plan["rows"])),
               "complete_assignments": complete, "available_base_scores": availability}
    save(output / "summary.json", summary)
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "pilot", "score", "collect"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--target-limit", type=int)
    parser.add_argument("--index", type=int, default=int(os.environ.get("LSB_JOBINDEX", "0")))
    parser.add_argument("--msa-cache", type=Path)
    parser.add_argument("--msa-depth", type=int, default=512)
    parser.add_argument("--no-msa", action="store_true", help="Reproduce historical query-only scores")
    args = parser.parse_args()
    if args.stage == "plan":
        if args.batch_size < 1:
            parser.error("--batch-size must be at least one")
        if args.target_limit is not None and args.target_limit < 1:
            parser.error("--target-limit must be at least one")
        prepare_plan(args.source, args.output, args.batch_size, args.target_limit)
        return
    plan = json.loads((args.output / "plan.json").read_text())
    if args.stage == "collect":
        collect(args.output, plan)
        return
    if args.assets is None or args.checkpoint is None or args.checkpoint.name != MODEL:
        parser.error(f"Scoring requires --assets and a --checkpoint prefix named {MODEL}")
    if args.stage == "pilot":
        score(args, plan["pilot"])
        for pair in plan["pilot"]:
            result = read_result(args.output, pair)
            if not all(finite_score(result.get(key)) for key in METRICS):
                raise ValueError(f"Pilot did not produce all Base readouts for {pair}: {result}")
        print(f"Pilot completed with {len(plan['pilot'])} fully scored assignments.")
        return
    if not 1 <= args.index <= len(plan["batches"]):
        parser.error("Provide a valid batch index")
    score(args, plan["batches"][args.index - 1])


if __name__ == "__main__":
    main()
