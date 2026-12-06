"""Training-only error inventory, repair sets and latent line probes."""

from collections import Counter
import gzip
import hashlib
import json

import numpy as np
import torch
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings

from experiments.vae.frozen_correction import finite
from latentmol.chemistry import inspect_graph, _label_molecule
from latentmol.experiments import write_json
from latentmol.guidance.joint_bond_repair import BondRepair, _apply, _components
from latentmol.guidance.verified_validity import repair_target


def aromatic(smiles):
    return bool(smiles and CalcNumAromaticRings(Chem.MolFromSmiles(smiles)))


def signature(a, c, b):
    return hashlib.sha256(b"".join(x.astype("uint8").tobytes() for x in (a, c, b))).hexdigest()


def audit_failure(a, c, b, spec, first):
    """Run topology independently of sanitization. RDKit problems may overlap."""
    active = np.flatnonzero(a).tolist()
    tags = {first.detail or first.failure_reason}
    if len(set(_components(b, active).values())) > 1:
        tags.add("disconnected")
    if active:
        mol = _label_molecule(a, c, b[np.ix_(active, active)], spec, active)
        with rdBase.BlockLogs():
            tags.update(p.GetType() for p in Chem.DetectChemistryProblems(mol))
    return sorted(tags)


def alternatives(a, c, b, scores, spec, observed):
    if observed.failure_reason not in ("sanitization", "disconnected"):
        return []
    repair = BondRepair(a, c, b, scores, spec)
    targets = []
    seen = set()
    for edits, _ in repair.verified_candidates(observed.failure_reason, rings=True):
        key = _apply(b, edits).tobytes()
        if key not in seen:
            seen.add(key)
            targets.append(edits)
        if len(targets) == 4:
            break
    if not targets:
        _, edits, _ = repair_target(a, c, b, scores, spec, "joint", observed=observed)
        if edits:
            targets.append(edits)
    return targets


def differences(b, target):
    return [(int(i), int(j), int(target[i, j])) for i, j in zip(*np.where(np.triu(b != target, 1)))]


def classify(left, middle, right, spec):
    """Strict incomplete transition: every middle label belongs to an endpoint."""
    if any(np.any((m != l) & (m != r)) for l, m, r in zip(left, middle, right)):
        return [], []
    a, c, b = middle
    tags = ["endpoint_mixture"]
    for empty, full in ((left, right), (right, left)):
        early = (empty[0] == 0) & (a != 0) & (full[0] != 0)
        if np.any(early & ~(b != 0).any(1) & (full[2] != 0).any(1)):
            tags.append("occupied_before_attachment")
    if not all(np.array_equal(x[0], a) and np.array_equal(x[1], c) for x in (left, right)):
        return sorted(set(tags)), []
    l, r = left[2], right[2]
    changed = differences(l, r)
    if not 2 <= len(changed) <= 8:
        return tags, []
    if any(
        (l[i, j] == spec.bond_names.index("AROMATIC") or k == spec.bond_names.index("AROMATIC"))
        for i, j, k in changed
    ):
        tags.append("aromatic_transition")
    for i in np.flatnonzero(a):
        lost, gained = (l[i] != 0) & (r[i] == 0), (l[i] == 0) & (r[i] != 0)
        if lost.any() and gained.any() and ((b[i, lost] != 0).any() == (b[i, gained] != 0).any()):
            tags.append("attachment_swap")
            break
    return tags, [differences(b, l), differences(b, r)]


def line_probe(model, z, middle, generator):
    """Bracket the failed point on two random lines, nearest valid on each side.

    Distances are RMS in latent coordinates. Record actual label changes and
    margins across the grid for bracketed pairs, without inferring continuity.
    """
    spec = model.spec
    distances = torch.tensor([-0.10, -0.04, -0.015, -0.005, 0, 0.005, 0.015, 0.04, 0.10])
    records, targets, span = [], [], None
    for _ in range(2):
        direction = torch.randn(z.shape, generator=generator)
        direction /= direction.square().mean().sqrt()
        zz = z + distances[:, None] * direction
        # Match the bank's decode batch shape to reduce near-tie discrepancies.
        zz = torch.cat((zz, zz[:7]))
        y = model.decode(zz.to(next(model.parameters()).device))
        finite(None, None, y)
        hard = y.harden(spec).to("cpu")
        graphs = list(zip(hard.atoms.numpy(), hard.charges.numpy(), hard.bonds.numpy()))[:9]
        if any(not np.array_equal(x, v) for x, v in zip(graphs[4], middle)):
            records.append(dict(tags=["unstable_center"]))
            continue
        ok = [bool(inspect_graph(*g, spec).smiles) for g in graphs]
        rec = dict(valid=ok, tags=[])
        records.append(rec)
        if not any(ok[:4]) or not any(ok[5:]):
            continue
        l = max(i for i in range(4) if ok[i])
        r = min(i for i in range(5, 9) if ok[i])
        tags, pair = classify(graphs[l], middle, graphs[r], spec)
        rec.update(tags=["bracketed", *tags], indices=[l, r], changes=[])
        if pair and not targets:
            targets = pair
            span = torch.stack((zz[l], z, zz[r]))
        for k, logits in enumerate((y.atoms, y.charges, y.symmetric_bond_logits)):
            winners = np.stack([g[k] for g in graphs[l : r + 1]])
            variable = (winners != winners[0]).any(0)
            sites = np.argwhere(np.triu(variable, 1) if k == 2 else variable)
            scores = logits[l : r + 1].cpu()
            for site in sites:
                idx = (slice(None), *site)
                top = scores[idx].topk(2)
                rec["changes"].append(
                    dict(
                        kind=("atom", "charge", "bond")[k],
                        site=site.tolist(),
                        masked_labels=winners[idx].tolist(),
                        conditional_winners=top.indices[:, 0].tolist(),
                        gaps=(top.values[:, 0] - top.values[:, 1]).tolist(),
                    )
                )
    return records, targets, span


@torch.no_grad()
def audit(model, out, *, points=96000, traces=2048, keep=16384):
    """Store latent coordinates and sparse verified labels, never dense logits."""
    device = next(model.parameters()).device
    spec = model.spec
    generator = torch.Generator().manual_seed(26120611)
    directions = torch.Generator().manual_seed(26120612)
    counts, overlap, patterns = Counter(), Counter(), Counter()
    saved, heldout = [], []
    with gzip.open(out / "lines.jsonl.gz", "wt") as lines, gzip.open(out / "bank.jsonl.gz", "wt") as bank:
        for start in range(0, points, 16):
            z = torch.randn(min(16, points - start), model.config.latent, generator=generator)
            y = model.decode(z.to(device))
            finite(None, None, y)
            hard = y.harden(spec).to("cpu")
            scores = y.symmetric_bond_logits.cpu().numpy()
            for i, (a, c, b) in enumerate(
                zip(hard.atoms.numpy(), hard.charges.numpy(), hard.bonds.numpy())
            ):
                observed = inspect_graph(a, c, b, spec)
                record = dict(index=start + i, repairs=[], transition=[], aromatic=False)
                if observed.smiles:
                    counts["valid"] += 1
                    if counts["valid"] > keep:
                        continue
                    record["aromatic"] = aromatic(observed.smiles)
                else:
                    counts["invalid"] += 1
                    overlap[" + ".join(audit_failure(a, c, b, spec, observed))] += 1
                    record["repairs"] = alternatives(a, c, b, scores[i], spec, observed)
                    counts["alternatives_" + str(len(record["repairs"]))] += 1
                    if counts["invalid"] <= traces:
                        info, pair, span = line_probe(model, z[i], (a, c, b), directions)
                        counts["traced"] += 1
                        patterns.update({tag for row in info for tag in row["tags"]})
                        record["transition"] = pair
                        counts["usable_transitions"] += int(bool(pair))
                        reserve = bool(pair) and counts["usable_transitions"] % 5 == 0
                        lines.write(json.dumps(dict(index=start + i, lines=info, reserved=reserve)) + "\n")
                        if reserve:
                            counts["reserved_transitions"] += 1
                            heldout.append(span)
                            continue  # Exclude this center from every replay pool.
                    if not record["repairs"] and not record["transition"]:
                        continue
                saved.append(z[i].clone())
                record["signature"] = signature(a, c, b)
                bank.write(json.dumps(record, default=int) + "\n")
            if start % 16000 == 0:
                print("audit", start, dict(counts), flush=True)
    torch.save(torch.stack(saved), out / "latents.pt")
    torch.save(heldout, out / "transition-holdout.pt")
    write_json(
        out / "audit.json",
        dict(
            points=points,
            counts=dict(counts),
            overlap=dict(overlap),
            transitions=dict(patterns),
            cached=len(saved),
        ),
    )
