"""Compact index of saved LSF experiments. Reads files only and never runs a model."""

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def registry(root):
    # Complete lab archive has an index made on the cluster before transfer.
    index = root / "archive-index.json"
    if index.exists():
        for rel, digest in read(index).items():
            path = root / rel
            if (
                not path.resolve().is_relative_to(root.resolve())
                or sha256(path) != digest
            ):
                raise ValueError(f"Archive content mismatch at {rel}")
    columns = [
        "points",
        "valid",
        "exact",
        "aromatic",
        "amide",
        "readable",
        "at_capacity",
    ]
    plans = {p.name: read(p) for p in sorted(root.glob("locked*.json"))}
    results = {"columns": columns, "plans": plans, "jobs": {}}
    scheduler = read(root / "states.json")
    cfg = read(root / "cfg.json")
    corpus_dir = str(PurePosixPath(cfg["data"]).parent)
    results["data_sha256"] = cfg["data_sha256"]
    for path in sorted(root.glob("*.submission.json")):
        name = path.name.split(".")[0]
        sub = read(path)
        if sha256(root / (sub["version"] + ".tar.gz")) != sub["sha256"]:
            raise ValueError(f"Source digest mismatch for {name}")
        directory = root / name
        script = (root / (name + ".sh")).read_text().splitlines()[-1]
        remote_root = str(sub["cmd"][-1]).rsplit("/", 1)[0]
        record = results["jobs"][name] = dict(
            source=sub["version"],
            sha256=sub["sha256"],
            command=script.replace(remote_root, "$STUDY").replace(
                corpus_dir, "$CORPORA"
            ),
            queue=sub["cmd"][sub["cmd"].index("-q") + 1],
            **scheduler[name],
        )
        entry = directory / "inputs.json"
        if entry.exists():
            inputs = read(entry)
            if inputs["job"] != record["id"]:
                raise ValueError(f"Job ID mismatch for {name}")
            for key in ["gpu", "torch", "rdkit"]:
                if key in inputs:
                    record[key] = inputs[key]
        record["files"] = {
            f.name: sha256(f) for f in sorted(directory.glob("*")) if f.is_file()
        }
        for split in ["prior", "recon", "test", "legacy"]:
            if not (directory / (split + ".json")).exists():
                continue
            group = read(directory / (split + ".json"))
            record[split] = {
                "seed": group["seed"],
                "seconds": round(group["seconds"], 2),
                "arms": {
                    key: [data.get(c) for c in columns]
                    for key, data in group["results"].items()
                },
            }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    # Print one row per decoder so arms are easy to compare in a diff.
    data = registry(args.root)
    content = json.dumps(data, indent=2)
    content = re.sub(
        r"\[\s*\d+(?:,\s*\d+)*\s*\]",
        lambda m: json.dumps(json.loads(m.group(0))),
        content,
    )
    if json.loads(content) != data:
        raise ValueError("Registry formatting changed the data")
    args.output.write_text(content + "\n", encoding="utf-8")
