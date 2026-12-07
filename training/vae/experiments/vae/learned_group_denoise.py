"""Derive group-edit examples by corrupting rings in real training molecules."""

import json

import numpy as np
import torch
from latentmol.chemistry import (
    MoleculeRejected,
    _label_molecule,
    encode_canonical_smiles,
)
from latentmol.representation import DecoderOutput
from rdkit import Chem
from torch.nn import functional as F


def masked_example(row, spec, rng, capacity):
    """Make one training example by obscuring its observed aromatic bond labels."""
    data = encode_canonical_smiles(row["smiles"], spec)
    a, q, b = (np.asarray(data[k]) for k in ("atom_types", "charges", "bond_types"))
    active = np.flatnonzero(a)
    m = _label_molecule(a, q, b[np.ix_(active, active)], spec, active)
    if Chem.SanitizeMol(m, catchErrors=True):
        return None
    category = spec.bond_names.index("AROMATIC")
    rings = [
        tuple(active[list(p)].tolist())
        for p in m.GetRingInfo().AtomRings()
        if len(p) <= capacity
        and all(
            m.GetBondBetweenAtoms(i, j).GetIsAromatic()
            for i, j in zip(p, p[1:] + p[:1], strict=True)
        )
    ]
    if not rings:
        return None
    p = rng.choice(rings)
    changed = b.copy()
    single = spec.bond_names.index("SINGLE")
    for i, j in zip(p, p[1:] + p[:1], strict=True):
        if changed[i, j] == category:
            changed[i, j] = changed[j, i] = single
    if rng.random() < 0.5:
        k = rng.randrange(len(p))
        i, j = p[k], p[k - 1]
        changed[i, j] = changed[j, i] = 0
    parent = _label_molecule(a, q, changed[np.ix_(active, active)], spec, active)
    if (
        Chem.SanitizeMol(parent, catchErrors=True)
        or len(Chem.GetMolFrags(parent)) != 1
        or any(atom.GetNumRadicalElectrons() for atom in parent.GetAtoms())
    ):
        return None
    return a, q, changed, p


def denoising_batches(args, exp, rng):
    """Make noisy inputs from a separate real-molecule training cohort."""
    source = json.loads((args.cohorts / "train.json").read_text())
    if source["source"] != "train":
        raise ValueError("Motif masking requires the real training split")
    rows = [r for r in source["rows"] if 11 <= r["atoms"] <= 30]
    rng.shuffle(rows)
    spec = exp.model.compact.spec
    vocabularies = (spec.atomic_numbers, spec.formal_charges, spec.bond_names)
    use_rng = torch.Generator(device=exp.device).manual_seed(args.seed + 135)
    seen = 0
    batch = []

    def collate(examples):
        values = []
        labels_only = zip(*(example[:3] for example in examples), strict=True)
        for col, vocab in zip(labels_only, vocabularies, strict=True):
            labels = torch.from_numpy(np.stack(col)).to(exp.device, dtype=torch.long)
            one_hot = F.one_hot(labels, len(vocab)).float()
            noise = torch.randn(one_hot.shape, generator=use_rng, device=exp.device)
            values.append(one_hot * 6 + 0.5 * noise)
        return DecoderOutput(*values), [v[3] for v in examples]

    for row in rows:
        try:
            example = masked_example(row, spec, rng, args.max_size)
        except MoleculeRejected:
            continue
        if example is None:
            continue
        batch.append(example)
        seen += 1
        if len(batch) == args.batch:
            yield collate(batch)
            batch.clear()
        if seen == args.real_bank:
            break
    if batch:
        yield collate(batch)
    if seen != args.real_bank:
        raise ValueError(
            f"Only {seen} usable masked examples for {args.real_bank} requested"
        )
