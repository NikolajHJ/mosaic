"""Prepare a sealed triplet study or rebuild its offline report. Never submits jobs."""

import argparse
import base64
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("newton", "guarded", "plain")
FILES = (
    "cohort_gate.py",
    "cohort_worker.py",
    "cohort_step.py",
    "run_cohort.sh",
    "approximate.py",
    "curvature.py",
    "founder_panel.py",
    "one_update.py",
    "trajectory.py",
    "timed_benchmark.py",
    "rescore_argmax.py",
    "batch_native.py",
)
REFERENCE = "00c31e7f9de39a12d0efd026c80bff3837ebecc9f2d680d395533b348664f509"


def config(seeds=100, updates=30):
    if not 50 <= seeds <= 100 or updates not in (30, 60, 100):
        raise ValueError("Select 50–100 seeds and 30, 60 or 100 updates")
    return {
        "seeds": seeds,
        "updates": updates,
        "seed_base": 10000,
        "draws_per_slot": 256,
        "reference_sha": REFERENCE,
        "gradient_cap": 1.0,
        "step_cap": 0.5,
        "sgd_lr": 60.0,
        "newton_lr": 328.47411083182004,
        "fd_step": 0.0025,
        "floor": 0.5,
        "rank": 16,
        "batch": 4,
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, settings, parallel):
    name = root.name
    if (
        not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{1,48}", name)
        or not 1 <= parallel <= settings["seeds"]
    ):
        raise ValueError("Invalid study name or concurrency")
    root.mkdir(parents=True, exist_ok=False)
    for f in FILES:
        (root / f).write_bytes((HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    (root / "cohort.json").write_bytes(json.dumps(settings, indent=2).encode())
    names = [*FILES, "cohort.json"]
    (root / "sources.sha256").write_bytes(
        "".join(f"{digest(root / f)}  {f}\n" for f in names).encode()
    )
    manifest = digest(root / "sources.sha256")
    with tarfile.open(root / "bundle.tar.gz", "w:gz") as archive:
        for f in [*names, "sources.sha256"]:
            archive.add(root / f, arcname=f)
    # Deliberately write plain text. Preparing a plan never uploads or launches anything.
    out = "/work3/s234818/mosaic/runs/" + name
    worker = "$HOME/dbmol-control/protenix-vae-retries-20261201a/v100-quota-retry-20261202a/run_retry_guarded.sh"
    limit = {30: "00:30", 60: "00:50", 100: "01:15"}[settings["updates"]]
    command = (
        f"bsub -J '{name}[1-{settings['seeds']}]%{parallel}' -q gpuv100 "
        f"-gpu 'num=1:mode=exclusive_process:j_exclusive=yes:mps=no:gmem=30G' -W {limit} "
        "-n 4 -R 'span[hosts=1] rusage[mem=4096]' "
        "-env 'all,~CUDA_VISIBLE_DEVICES,~CUDA_MPS_PIPE_DIRECTORY,~CUDA_MPS_LOG_DIRECTORY,~CUDA_MPS_ACTIVE_THREAD_PERCENTAGE' "
        '-cwd "$PWD" -oo "$PWD/logs/%J-%I.out" -eo "$PWD/logs/%J-%I.err" '
        f'/bin/bash "{worker}" "$HOME" 3584 {settings["seeds"] * 2} - '
        f'/bin/bash "$PWD/run_cohort.sh" "$PWD" {out} {manifest}'
    )
    (root / "submission.txt").write_text(command + "\n", encoding="ascii")
    render(root, [], settings, manifest)


def selection(rows):
    valid = [r for r in rows if r["valid"]]
    return {
        "hard": min(valid, key=lambda r: r["hard"]),
        "soft": min(valid, key=lambda r: r["soft"]),
        "end": rows[-1],
    }


def summarize(records, settings, manifest):
    results, pending, seen = [], [], set()
    for record in sorted(records, key=lambda r: r["index"]):
        i, seed = record["index"], record["seed"]
        first = settings["seed_base"] + (i - 1) * settings["draws_per_slot"]
        if (
            record["manifest"] != manifest
            or record["config"] != settings
            or i in seen
            or not 1 <= i <= settings["seeds"]
            or not first <= seed < first + settings["draws_per_slot"]
        ):
            raise ValueError(f"Mismatched or duplicate slot {i}")
        seen.add(i)
        arms = record["arms"]
        if not record["finished"] or record["errors"]:
            pending.append(
                {
                    "index": i,
                    "seed": seed,
                    "errors": record["errors"],
                    "counts": [len(arms[m]) for m in METHODS],
                }
            )
            continue
        if not record["founder"]["valid"]:
            raise ValueError(f"Invalid founder in slot {i}")
        result = {"index": i, "seed": seed, "arms": {}, "seconds": record["seconds"]}
        for method in METHODS:
            rows = [record["founder"], *arms[method]]
            if [r["step"] for r in rows] != list(range(settings["updates"] + 1)) or any(
                not math.isfinite(r["soft"])
                or not math.isfinite(r["hard"])
                or bool(r["smiles"]) != r["valid"]
                for r in rows
            ):
                raise ValueError(f"Bad history for {method} in slot {i}")
            result["arms"][method] = {
                "history": [[r["soft"], r["hard"], r["valid"]] for r in rows],
                "selected": {
                    k: {
                        f: v[f]
                        for f in ("step", "soft", "hard", "valid", "smiles", "reason")
                    }
                    for k, v in selection(rows).items()
                },
                "accepted": sum(r["accepted"] for r in rows[1:]),
                "gradclips": sum(r["gradient_clipped"] for r in rows[1:]),
                "caps": sum(r["step_clipped"] for r in rows[1:]),
                "backtracks": sum(r["trials"] > 1 for r in rows[1:]),
            }
        results.append(result)
    return {
        "settings": settings,
        "manifest": manifest,
        "results": results,
        "pending": pending,
    }


def render(root, records, settings, manifest, vina=None):
    data = summarize(records, settings, manifest)
    structures = data["structures"] = {}
    for s in data["results"]:
        for arm in s["arms"].values():
            for r in arm["selected"].values():
                smiles = r["smiles"]
                if not smiles or smiles in structures:
                    continue
                from rdkit import Chem
                from rdkit.Chem import QED, Descriptors
                from rdkit.Chem.Draw import rdMolDraw2D

                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    raise ValueError("Recorded valid SMILES cannot be read")
                draw = rdMolDraw2D.MolDraw2DSVG(340, 200)
                draw.DrawMolecule(mol)
                draw.FinishDrawing()
                structures[smiles] = {
                    "svg": base64.b64encode(draw.GetDrawingText().encode()).decode(),
                    "mw": Descriptors.MolWt(mol),
                    "logp": Descriptors.MolLogP(mol),
                    "qed": QED.qed(mol),
                    "vina": (vina or {}).get(smiles, {}).get("score"),
                }
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = (HERE / "cohort.html").read_text("utf8").replace("__DATA__", payload)
    atomic(root / "index.html", html.encode())


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def refresh(root, online, vina):
    settings = json.loads((root / "cohort.json").read_bytes())
    manifest = digest(root / "sources.sha256")
    snapshot = root / "snapshot.json.gz"
    if online:
        # Transfer compact snapshots only. Exact latent bytes remain in the raw triplet files.
        path = "/work3/s234818/mosaic/runs/" + root.name
        script = f"""import base64,gzip,json,pathlib
records=[]
for file in sorted(pathlib.Path({path!r}).glob("slot-*/triplet.json.gz")):
    r=json.loads(gzip.decompress(file.read_bytes()))
    for rows in r['arms'].values():
        for step in rows: step.pop('latent',None)
    r.get('founder',{{}}).pop('latent',None)
    records.append(r)
print(base64.b64encode(gzip.compress(json.dumps(records).encode())).decode())
"""
        connector = os.environ.get(
            "DTU_HPC", str(Path.home() / "DTU-HPC/helper-v1/dtu-hpc.exe")
        )
        reply = subprocess.run(
            [connector, "exec", "--timeout", "120", "bash -lc 'python3 -'"],
            input=script.encode(),
            capture_output=True,
            timeout=145,
            check=True,
        )
        contents = base64.b64decode(reply.stdout.strip(), validate=True)
        records = json.loads(gzip.decompress(contents))
        summarize(records, settings, manifest)
        if snapshot.exists():
            old = json.loads(gzip.decompress(snapshot.read_bytes()))
            if not {r["index"] for r in old} <= {r["index"] for r in records}:
                raise ValueError("Missing previously collected slots")
        atomic(snapshot, contents)
    elif list(root.glob("slot-*/triplet.json.gz")):
        records = [
            json.loads(gzip.decompress(p.read_bytes()))
            for p in root.glob("slot-*/triplet.json.gz")
        ]
    else:
        records = (
            json.loads(gzip.decompress(snapshot.read_bytes()))
            if snapshot.exists()
            else []
        )
    scores = json.loads(vina.read_bytes()) if vina else None
    if (
        scores
        and scores["protocol"]["receptor_sha256"]
        != "f29be065ba549af5cd65e14b082ee90ff905ce454d95fd1f42b522783bbae721"
    ):
        raise ValueError("Unexpected docking receptor")
    render(root, records, settings, manifest, scores["molecules"] if scores else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "refresh", "offline"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--vina", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, config(args.seeds, args.updates), args.parallel)
    else:
        refresh(args.root, args.action == "refresh", args.vina)
    print((args.root / "index.html").resolve())
