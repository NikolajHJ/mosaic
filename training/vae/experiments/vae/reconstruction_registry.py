"""Audit archived reconstruction runs without loading a model."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from latentmol.experiments import file_sha256, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact_training(path):
    """Keep summary metrics and leave machine-specific arguments in the archive."""
    data = read(path)
    data.pop("args", None)
    return data


def verify_cohorts(root, earlier=None):
    maybe = root / "cohorts"
    if not maybe.exists():
        return {}
    seen = set()
    hashes = {}
    manifest = None
    old_indices = set()
    old_keys = set()
    if earlier is not None:
        with gzip.open(earlier, "rt") as source:
            for record in map(json.loads, source):
                old_indices.add(record["index"])
                old_keys.add(record["target"])
    for part in ("train", "val", "test"):
        path = maybe / (part + ".json")
        cohort = read(path)
        keys = {r["smiles"] for r in cohort["rows"]}
        indices = {r["index"] for r in cohort["rows"]}
        manifest = manifest or cohort["data_sha256"]
        if seen & keys or len(keys) != len(indices) or len(keys) != len(cohort["rows"]):
            raise ValueError(f"Cohort overlap or repeat in {part}")
        if cohort["source"] != part or cohort["data_sha256"] != manifest:
            raise ValueError("Unexpected cohort identity")
        if part == "test" and earlier is not None:
            if cohort["excluded_test_sha256"] != file_sha256(earlier):
                raise ValueError(
                    "Earlier test archive does not match the cohort exclusion"
                )
            if indices & old_indices or keys & old_keys:
                raise ValueError("Test cohort includes a previously used molecule")
        seen.update(keys)
        hashes[part] = file_sha256(path)
    return hashes


def verify_panel(path, summary, identities=None):
    counts = {}
    seen = set()
    with gzip.open(path, "rt") as source:
        for record in map(json.loads, source):
            if record["index"] in seen:
                raise ValueError("Repeated evaluation row")
            seen.add(record["index"])
            if (
                identities is not None
                and identities.get(record["index"]) != record["target"]
            ):
                raise ValueError(f"Incorrect target identity at row {record['index']}")
            if set(record["outputs"]) != set(summary["results"]):
                raise ValueError("Unexpected arms in a matched comparison")
            for name, value in record["outputs"].items():
                row = counts.setdefault(name, Counter())
                row["points"] += 1
                row["exact"] += int(
                    value["smiles"] is not None and value["smiles"] == record["target"]
                )
                row["valid"] += int(value["smiles"] is not None)
                row["aromatic"] += int(value["rings"] > 0)
                row["amide"] += int(value["amide"])
    for k, row in counts.items():
        if any(n != summary["results"][k][m] for m, n in row.items()):
            raise ValueError(f"Result mismatch for {path.name} {k}")
    return counts


def report(root, earlier=None):
    identities = verify_cohorts(root, earlier)
    identities_by_index = {
        split: {
            r["index"]: r["smiles"]
            for r in read(root / "cohorts" / (split + ".json"))["rows"]
        }
        for split in ("val", "test")
        if split in identities
    }
    result = {"cohorts": identities, "jobs": {}, "runpod": {}}
    states = read(root / "state.json") if (root / "state.json").exists() else {}
    for p in sorted(root.glob("*.submission.json")):
        name = p.name.removesuffix(".submission.json")
        job = read(p)
        archive = root / (job["tag"] + ".tar.gz")
        if file_sha256(archive) != job["source_sha256"]:
            raise ValueError(f"Source digest mismatch for {name}")
        fields = {
            "source": job["source_sha256"],
            "scheduler": states.get(name),
            "job_receipt": job["receipt"].strip(),
        }
        d = root / name
        if (d / "inputs.json").exists():
            args = read(d / "inputs.json")
            if args.get("cohorts") and args["cohorts"] != identities:
                raise ValueError(f"Unexpected data in {name}")
            fields["gpu"] = args.get("gpu")
            fields["torch"] = args.get("torch")
        for split in ("val", "prior", "test"):
            f = d / (split + ".json")
            if not f.exists():
                continue
            summary = read(f)
            if "results" not in summary:
                # The cohort exporter writes input manifests named after
                # splits. These are verified separately above.
                if name != "cohorts":
                    raise ValueError(f"Missing result table in {f}")
                continue
            fields[split] = {
                "counts": verify_panel(
                    d / (split + ".jsonl.gz"), summary, identities_by_index.get(split)
                ),
                "size": summary.get("target_size"),
            }
        for key in (
            "summary",
            "intervals",
            "teacher",
            "training",
            "refined",
            "neighborhoods",
            "students",
            "scaffolds",
            "latency_and_gradients",
            "ordering",
            "roundtrip",
            "edges",
            "size_prior",
            "size_prior_pair",
        ):
            if (d / (key + ".json")).is_file():
                fields[key] = compact_training(d / (key + ".json"))
        if (d / "pubchem.json").is_file():
            summary = read(d / "pubchem.json")
            panel = {r["index"]: r["smiles"] for r in read(d / "pubchem_rows.json")}
            counts = verify_panel(d / "pubchem.jsonl.gz", summary, panel)
            if counts["parent"]["points"] != len(panel):
                raise ValueError(f"Incomplete PubChem panel in {name}")
            fields["pubchem"] = {"counts": counts, "size": summary["target_size"]}
        fields["files"] = {
            f.name: file_sha256(f) for f in sorted(d.glob("*")) if f.is_file()
        }
        result["jobs"][name] = fields
    for d in sorted((root / "runpod").glob("*")):
        if (d / "summary.json").is_file():
            result["runpod"][d.name] = {
                "summary": read(d / "summary.json"),
                "files": {
                    f.name: file_sha256(f) for f in sorted(d.iterdir()) if f.is_file()
                },
            }
    if (root / "runpod" / "billing.json").is_file():
        bill = read(root / "runpod" / "billing.json")
        result["runpod"]["billing"] = {
            "estimatedUsd": bill["estimatedBaseChargeUsd"],
            "hourlyUsd": bill["hourly"],
            "started": bill["start"],
            "terminated": bill["terminatedAt"],
            "deleted": not bill["error"],
        }
    if (root / "runpod" / "provider-billing.json").is_file():
        path = root / "runpod" / "provider-billing.json"
        billing = result["runpod"].setdefault("billing", {})
        billing["chargedUsd"] = read(path)["metadata"]["totals"]["totalAmount"]
        billing["receiptSha256"] = file_sha256(path)
    if (root / "degree-decision.json").is_file():
        result["confirmation"] = read(root / "degree-decision.json")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--earlier-test", type=Path)
    args = p.parse_args()
    write_json(args.output, report(args.archive, args.earlier_test))
