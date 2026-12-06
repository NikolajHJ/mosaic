"""Paired raw-graph evaluation. Each draw is scored once per named decoder."""

import argparse
import gzip
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from experiments.vae.bridge_confirmation import wilson
from experiments.vae.frozen_correction import finite
from experiments.vae.portable import load_control, load_head
from latentmol.chemistry import _label_molecule, inspect_graph
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.datasets.data import collate_graphs
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.motif_completion import AMIDE
from latentmol.models.bond_attention_correction import BondCorrection
from latentmol.representation import DecoderOutput
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

CORRECTION = "a15a26d33b1066e65d102ed9d22cd3f73c7ed7104a3f316551a9cd473652f83f"
FLAGS = ("valid", "exact", "aromatic", "amide", "readable", "at_capacity")
BATCH = 16


def models(config):
    ctrl = load_control(Path(config["control"]), "cuda")
    cp = Path(config["correction"])
    if file_sha256(cp) != CORRECTION:
        raise ValueError("Wrong trained correction")
    head = BondCorrection(ctrl.spec)
    head.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
    return ctrl, head.cuda().eval().requires_grad_(False)


def normalizations(labels, spec):
    """Categorical changes from standard sanitization, in original slot order.

    Only call after successful native inspection. A Kekulé ring becoming
    aromatic is counted too. Implicit hydrogens are not output categories.
    """
    a, c, b = labels
    live = np.flatnonzero(a)
    sub = b[np.ix_(live, live)]
    mol = _label_molecule(a, c, sub, spec, live)
    Chem.SanitizeMol(mol)
    counts = Counter()
    for k, atom in enumerate(mol.GetAtoms()):
        if atom.GetFormalCharge() != spec.formal_charges[c[live[k]]]:
            counts["charge"] += 1
    if mol.GetNumBonds() != int(np.count_nonzero(sub) // 2):
        counts["edge_count"] += 1
    for edge in mol.GetBonds():
        before = spec.bond_names[sub[edge.GetBeginAtomIdx(), edge.GetEndAtomIdx()]]
        after = str(edge.GetBondType())
        if before != after:
            counts[before + "->" + after] += 1
    return dict(counts)


def score(labels, spec, *, audit=False):
    """Native validity includes connectivity. Record strict SMILES readability separately."""
    a, c, b = labels
    r = inspect_graph(a, c, b, spec)
    active = np.flatnonzero(a)
    item = {
        "smiles": r.smiles,
        "reason": r.detail or r.failure_reason,
        "atoms": len(active),
        "sulfur": int(np.sum(a == spec.atomic_numbers.index(16))),
        "rings": 0,
        "amide": False,
        "scaffold": None,
        "readable": False,
    }
    if r.smiles is not None:
        if audit:
            item["normalization"] = normalizations(labels, spec)
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(r.smiles)
        item["readable"] = mol is not None
        if mol is None:
            mol = _label_molecule(a, c, b[np.ix_(active, active)], spec, active)
            Chem.SanitizeMol(mol)
            item["labels"] = [x.tolist() for x in labels]
        item.update(rings=CalcNumAromaticRings(mol), amide=mol.HasSubstructMatch(AMIDE))
        sizes = list(map(len, mol.GetRingInfo().AtomRings()))
        item.update(
            triangle=3 in sizes,
            large_ring=any(s >= 9 for s in sizes),
            cycles=len(sizes),
            radical=any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()),
        )
        try:
            item["scaffold"] = MurckoScaffoldSmiles(mol=mol)
        except (ValueError, RuntimeError):
            item["scaffold_error"] = True
    return item


def flags(row, target):
    valid = row["smiles"] is not None
    return (
        valid,
        valid and row["smiles"] == target,
        row["rings"] > 0,
        row["amide"],
        row["readable"],
        row["atoms"] == 50,
    )


def paired_diff(a, b):
    """Paired change with signed discordances and a normal 95% CI in percentage points."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    mean = 100 * d.mean()
    half = 196 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else None
    return {
        "gained": int((d > 0).sum()),
        "lost": int((d < 0).sum()),
        "pp": mean,
        "ci95_pp": None
        if half is None or not np.any(d)
        else [mean - half, mean + half],
    }


def summarize(path):
    grouped = {}
    targets = []
    with gzip.open(path, "rt") as f:
        for line in f:
            record = json.loads(line)
            targets.append(record["target"])
            for name, row in record["outputs"].items():
                grouped.setdefault(name, []).append(row)
    results = {}
    arrays = {}
    for name, rows in grouped.items():
        y = arrays[name] = np.asarray(
            [flags(r, t) for r, t in zip(rows, targets, strict=True)]
        )
        groups = {}
        for i, r in enumerate(rows):
            bin_id = str((max(1, r["atoms"]) - 1) // 10)
            groups.setdefault(bin_id, []).append(i)

        def counts(y):
            return dict(zip(FLAGS, map(int, y.sum(0))), points=len(y))

        counts_all = counts(y)
        results[name] = dict(
            **counts_all,
            valid_ci95=wilson(counts_all["valid"], len(y)),
            unique_valid=len({r["smiles"] for r in rows if r["smiles"]}),
            unique_nonempty_scaffolds=len(
                {r["scaffold"] for r in rows if r["scaffold"]}
            ),
            scaffold_errors=sum(r.get("scaffold_error", False) for r in rows),
            shape_totals={
                k: sum(r.get(k, 0) for r in rows)
                for k in ("triangle", "large_ring", "cycles", "radical")
            },
            mean_atoms=sum(r["atoms"] for r in rows) / len(y),
            sulfur_atoms=sum(r["sulfur"] for r in rows),
            failures=dict(Counter(r["reason"] for r in rows if not r["smiles"])),
            size_bins={k: counts(y[ix]) for k, ix in groups.items()},
        )
        audited = [r["normalization"] for r in rows if "normalization" in r]
        if audited:
            results[name]["normalization"] = {
                "audited": len(audited),
                "unchanged": sum(not r for r in audited),
                "changed_graphs_by_kind": dict(Counter(k for r in audited for k in r)),
            }
    pairs = {}
    for ref, x in arrays.items():
        for name, y in arrays.items():
            if name == ref:
                continue
            key = f"{name} vs {ref}"
            pairs[key] = {f: paired_diff(x[:, j], y[:, j]) for j, f in enumerate(FLAGS)}
            pairs[key]["fixes_by_reason"] = dict(
                Counter(
                    grouped[ref][i]["reason"] for i in np.where(~x[:, 0] & y[:, 0])[0]
                )
            )
    return {"results": results, "pairs": pairs}


def validation(cfg, seed, n, split="val", *, exclude=None, legacy=False):
    if split not in ("val", "test"):
        raise ValueError("Cannot evaluate held-out reconstruction on training input")
    val = BalancedSparseCorpus(cfg["data"], expected_sha256=cfg["data_sha256"]).split(
        split
    )
    provenance = val.manifest["provenance"]
    start = provenance["source_counts"][split]
    assert provenance["added_holdout_source"] == "pubchem"
    assert len(val) - start == provenance["added_holdouts_per_split"]
    population = range(start) if legacy else range(start, len(val))
    if exclude is not None:
        old_seed, old_n = exclude
        used = set(random.Random(old_seed).sample(population, old_n))
        population = [row for row in population if row not in used]
    return val, random.Random(seed).sample(population, n)


@torch.inference_mode()
def evaluate(cfg, model, outputs, out, n, seed, which, *, exclude=None, audit=False):
    panel = out / (which + ".jsonl.gz")
    if which == "prior":
        zall = torch.randn(
            n, model.config.latent, generator=torch.Generator().manual_seed(seed)
        )
        rows = range(n)
    else:
        val, rows = validation(
            cfg,
            seed,
            n,
            "test" if which in ("test", "legacy") else "val",
            exclude=exclude,
            legacy=which == "legacy",
        )
    counts = Counter()
    start = time.monotonic()
    with gzip.open(panel, "xt", compresslevel=1) as f:
        for offset in range(0, n, BATCH):
            indices = rows[offset : offset + BATCH]
            if which == "prior":
                z = zall[offset : offset + BATCH].cuda()
                targets = [None] * len(z)
            else:
                graph = collate_graphs([val[i] for i in indices]).to("cuda")
                z, _ = model.encoder(graph, from_canonical_cache=True)
                targets = [val.smiles[i] for i in indices]
            raw = model.decode(z)
            cache = {}
            data = [
                {"index": int(i), "target": t, "outputs": {}}
                for i, t in zip(indices, targets, strict=True)
            ]
            for name, y in outputs(z, raw):
                finite(None, None, y)
                hard = y.harden(model.spec).to("cpu")
                for j, rec in enumerate(data):
                    labels = tuple(
                        t[j].numpy() for t in (hard.atoms, hard.charges, hard.bonds)
                    )
                    key = b"".join(x.astype(np.uint8).tobytes() for x in labels)
                    if key not in cache:
                        cache[key] = score(labels, model.spec, audit=audit)
                    r = cache[key]
                    rec["outputs"][name] = r
                    counts[name] += int(flags(r, rec["target"])[int(which != "prior")])
            for rec in data:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if offset % 4096 == 0:
                print(
                    which,
                    offset + len(data),
                    round(time.monotonic() - start),
                    dict(counts),
                    flush=True,
                )
    result = summarize(panel)
    write_json(
        out / (which + ".json"),
        dict(seed=seed, seconds=time.monotonic() - start, **result),
    )
    return result


def main(args, cfg):
    model, head = models(cfg)
    heads = {
        k: load_head(model.spec, Path(cfg["line"]) / (k + "-3000.pt"), k, "cuda")
        for k in ("one", "two")
    }

    def outputs(z, raw):
        corrected = head(raw)
        yield "base", raw
        yield "global", corrected
        if not args.screen:
            twice = head(corrected)
            yield "global2", twice
            yield "global3", head(twice)
        for k, h in heads.items():
            yield k, h(raw)
        if args.screen:
            for fac in (1.5, 2.0, 3.0):
                yield (
                    str(fac),
                    DecoderOutput(
                        raw.atoms,
                        raw.charges,
                        torch.lerp(
                            raw.symmetric_bond_logits,
                            corrected.symmetric_bond_logits,
                            fac,
                        ),
                    ),
                )
            yield "local-global", head(heads["two"](raw))
            yield "global-local", heads["two"](corrected)

    for which in ("recon", "prior"):
        evaluate(cfg, model, outputs, args.output, args.count, args.seed, which)


def entry(main, extra=None):
    import os

    from experiments.vae.cuda_ownership import resolve_visibility
    from experiments.vae.output_storage import output_reservation

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=50000)
    p.add_argument("--screen", action="store_true")
    if extra:
        extra(p)
    args = p.parse_args()
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Requires an allocated LSF GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads(args.config.read_text())
    with output_reservation(["--output", str(args.output)]):
        args.output.mkdir(exist_ok=False)
        write_json(
            args.output / "inputs.json",
            {
                "config": cfg,
                "args": {k: str(v) for k, v in vars(args).items()},
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "rdkit": rdBase.rdkitVersion,
                "job": os.environ["LSB_JOBID"],
            },
        )
        main(args, cfg)


if __name__ == "__main__":
    entry(main)
