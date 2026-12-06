"""Separate degree errors from wrong edge assignments in reconstruction misses."""

import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import DEGREE_SHA256, load_control, load_degree_decoder
from experiments.vae.reconstruction_study import inspect_batch, packed, size_bin
from latentmol.experiments import file_sha256, write_json
from latentmol.training.losses import LossConfig
from latentmol.training.matching import align_targets
from scipy.sparse.csgraph import shortest_path


def edge_counts(hard, aligned, margins):
    # Only use a trusted shared slot mapping for the comparison. Discard padding.
    predicted_edges = hard.bonds.ne(0)
    target_edges = aligned.bonds.ne(0)
    live = aligned.atoms.ne(0)
    shared = live[:, :, None] & live[:, None, :]
    arrays = [(v & shared).cpu().numpy() for v in (predicted_edges, target_edges)]
    for predicted, truth, score in zip(*arrays, margins.cpu().numpy(), strict=True):
        extra = predicted & ~truth
        missing = truth & ~predicted
        target_distance = shortest_path(truth, directed=False, unweighted=True)
        predicted_distance = shortest_path(predicted, directed=False, unweighted=True)
        extra_edges = np.triu(extra, 1)
        missing_edges = np.triu(missing, 1)
        degree_correct = extra.sum(-1) == missing.sum(-1)
        same_degree = degree_correct[:, None] & degree_correct[None, :]
        extra_values, missing_values = score[extra_edges], score[missing_edges]
        yield {
            "extra": int(extra_edges.sum()),
            "missing": int(missing_edges.sum()),
            "extra_at_correct_degrees": int((extra_edges & same_degree).sum()),
            "missing_at_correct_degrees": int((missing_edges & same_degree).sum()),
            "occurrences_both": int(extra_edges.any() and missing_edges.any()),
            "fully_degree_balanced_wrong_topology": int(
                degree_correct.all() and (extra_edges.any() or missing_edges.any())
            ),
            "degree_discrepancy_l1": int(np.abs(extra.sum(-1) - missing.sum(-1)).sum()),
            "extra_spans_two_bonds": int((target_distance[extra_edges] == 2).sum()),
            "extra_spans_three_to_five": int(
                (
                    (target_distance[extra_edges] >= 3)
                    & (target_distance[extra_edges] <= 5)
                ).sum()
            ),
            "missing_between_components": int(
                np.isinf(predicted_distance[missing_edges]).sum()
            ),
            "extras_above_all_missing": int(
                (extra_values > missing_values.max()).sum()
                if len(missing_values)
                else 0
            ),
        }


@torch.no_grad()
def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    degree = load_degree_decoder(model, args.assets, "cuda")
    torch.set_float32_matmul_precision("highest")
    with gzip.open(args.saved, "rt") as source:
        wanted = [
            {key: r[key] for key in ("atoms", "index", "smiles")}
            | {"prior_oracle_exact": r["oracle"]["baseline"]["exact"]}
            for r in map(json.loads, source)
        ]
    counters = defaultdict(Counter)
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "job": os.environ["LSB_JOBID"],
            "degree": DEGREE_SHA256,
            "source_sha256": file_sha256(args.saved),
        },
    )
    with gzip.open(args.output / "edges.jsonl.gz", "wt", compresslevel=1) as stream:
        for i in range(0, len(wanted), 16):
            rows = wanted[i : i + 16]
            truth = packed(rows, model.spec, "cuda")
            mu, _ = model.encoder(truth, from_canonical_cache=True)
            out = degree(mu)
            hard = out.harden(model.spec)
            exact = [
                x.smiles == r["smiles"]
                for x, r in zip(inspect_batch(hard, model.spec), rows, strict=True)
            ]
            aligned, _ = align_targets(out, truth, LossConfig(), preserve_exact=True)
            bonds = out.symmetric_bond_logits
            errors = edge_counts(hard, aligned, bonds[..., 1:].amax(-1) - bonds[..., 0])
            atoms_match = (hard.atoms == aligned.atoms).all(-1).tolist()
            for row, hit, counts, nodes_equal in zip(
                rows, exact, errors, atoms_match, strict=True
            ):
                if hit != row["prior_oracle_exact"]:
                    raise ValueError(f"Different decode on retained row {row['index']}")
                outcome = {
                    "exact": hit,
                    "matched_atom_types": nodes_equal,
                    "edges": counts,
                }
                print(json.dumps(row | outcome), file=stream)
                if hit:
                    continue
                groups = ["all", size_bin(row["atoms"])]
                if nodes_equal:
                    groups += [
                        "atom_types_match",
                        size_bin(row["atoms"]) + "_atoms_match",
                    ]
                for key in groups:
                    counters[key]["misses"] += 1
                    counters[key].update(counts)
    write_json(args.output / "edges.json", counters)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--saved", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
