"""Remove the exact teacher bond-CE contribution opposing a verified live amide."""

from rdkit import rdBase
import torch
from torch.nn import functional as F

from experiments.vae.whole_ring import molecule
from latentmol.guidance.motif_completion import AMIDE, _roundtrips
from latentmol.training.prior_repair import conditional_parent_loss


def conditional_without_amide_conflicts(decoded, teacher, valid, spec):
    baseline = conditional_parent_loss(decoded, teacher, valid)
    student = decoded.harden(spec).to("cpu")
    reference = teacher.to("cpu")
    conflicts = set()
    single = spec.bond_names.index("SINGLE")
    double = spec.bond_names.index("DOUBLE")
    with rdBase.BlockLogs():
        for row in valid.nonzero().flatten().tolist():
            a, c, b = (f[row] for f in (student.atoms, student.charges, student.bonds))
            mol = molecule(a.numpy(), c.numpy(), b.numpy(), spec)
            if mol is None:
                continue
            matches = mol.GetSubstructMatches(AMIDE)
            if not matches or not _roundtrips(mol):
                continue
            slots = a.nonzero().flatten().tolist()
            for carbon, oxygen, _ in matches:
                i, j = sorted((slots[carbon], slots[oxygen]))
                if (b[i, j] == double and reference.bonds[row, i, j] == single
                        and torch.equal(a[[i, j]], reference.atoms[row, [i, j]])
                        and torch.equal(c[[i, j]], reference.charges[row, [i, j]])):
                    conflicts.add((row, i, j))
    if not conflicts:
        return baseline, {"removed_edges": 0}
    active = valid[:, None] & teacher.atoms.ne(0)
    pairs = (active[:, :, None] & active[:, None, :]).triu(1)
    weights = decoded.bonds.new_ones(len(spec.bond_names))
    weights[0] = 0.1
    # The original CE is a weighted mean over all eligible pairs. Keep its
    # denominator so the gradients on every unrelated edge remain identical.
    denom = weights[teacher.bonds[pairs]].sum()
    rows, left, right = torch.tensor(sorted(conflicts), device=decoded.bonds.device).T
    logits = decoded.symmetric_bond_logits[rows, left, right]
    ce = F.cross_entropy(logits, teacher.bonds[rows, left, right], reduction="sum")
    removed = 2 * valid.to(logits.dtype).mean() * ce / denom
    return baseline - removed, {"removed_edges": len(conflicts), "removed_ce": float(removed.detach())}
