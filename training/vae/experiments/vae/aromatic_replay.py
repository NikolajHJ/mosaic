"""Prepare fixed aromatic near misses and replay a few verified sites per update."""

from dataclasses import dataclass
import math

from rdkit import rdBase
import torch

from latentmol.chemistry import inspect_graph
from latentmol.guidance.aromatic_sites import verify_aromatic_assignment
from latentmol.guidance.direct_motif import _verified_sites, direct_motif_site_loss
from latentmol.representation import DecoderOutput


@dataclass(frozen=True)
class RingReplay:
    latent: torch.Tensor
    perimeter: tuple
    guard: tuple
    atoms: torch.Tensor
    charges: torch.Tensor
    bond_presence: torch.Tensor


@dataclass(frozen=True)
class ReplayAnchor:
    latent: torch.Tensor
    decoded: DecoderOutput
    occupied: torch.Tensor


@torch.inference_mode()
def build_ring_bank(model, *, draws, seed, batch_size=24):
    """Keep only sites where the stated hard edit really yields the intended motif."""
    if model.training:
        raise ValueError("Build replay panels in evaluation mode")
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    latents = torch.randn(draws, model.config.latent, generator=generator)
    bank = []
    counts = dict(draws=draws, shortlisted=0, verified=0, failed_counterfactual=0)
    with rdBase.BlockLogs():
        for chunk in latents.split(batch_size):
            decoded = model.decode(chunk.to(device))
            sites, guards = _verified_sites(decoded, model.spec, "aromatic")
            hard = decoded.harden(model.spec).to("cpu")
            counts["shortlisted"] += len(sites)
            guard_by_row = {}
            for row, i, j, label in guards:
                guard_by_row.setdefault(row, []).append((i, j, label))
            for edges in sites:
                row = edges[0][0]
                perimeter = tuple((i, j, label) for _, i, j, label in edges)
                atoms, charges, bonds = (x[row] for x in (hard.atoms, hard.charges, hard.bonds))
                edited = bonds.numpy().copy()
                for i, j, label in perimeter:
                    edited[i, j] = edited[j, i] = label
                if not verify_aromatic_assignment(atoms.numpy(), charges.numpy(), edited, model.spec, perimeter):
                    counts["failed_counterfactual"] += 1
                    continue
                bank.append(RingReplay(chunk[row].clone(), perimeter, tuple(guard_by_row.get(row, ())),
                                       atoms.clone(), charges.clone(), bonds.ne(0)))
    counts["verified"] = len(bank)
    return bank, counts


@torch.inference_mode()
def build_valid_anchors(model, *, draws, seed, batch_size=24):
    if model.training:
        raise ValueError("Build replay anchors in evaluation mode")
    device = next(model.parameters()).device
    bank = []
    for z in torch.randn(draws, model.config.latent, generator=torch.Generator().manual_seed(seed)).split(batch_size):
        decoded = model.decode(z.to(device))
        hard = decoded.harden(model.spec).to("cpu")
        for row, (atoms, charges, bonds) in enumerate(zip(hard.atoms, hard.charges, hard.bonds, strict=True)):
            if inspect_graph(atoms, charges, bonds, model.spec).smiles is None:
                continue
            reference = DecoderOutput(*(field[row].to("cpu", dtype=torch.float16)
                                        for field in (decoded.atoms, decoded.charges, decoded.bonds)))
            bank.append(ReplayAnchor(z[row].clone(), reference, atoms.ne(0)))
    return bank


def _anchor_loss(decoded, anchors, temperature=2., *, exclude_pairs=None):
    def kl(logits, field):
        source = torch.stack([getattr(anchor.decoded, field) for anchor in anchors]).to(logits.device)
        reference = (source.float() / temperature).log_softmax(-1)
        student = (logits.float() / temperature).log_softmax(-1)
        return ((reference.exp() * (reference - student)).sum(-1) * temperature**2).clamp_min(0)

    def masked_average(values, mask):
        return ((values * mask).flatten(1).sum(-1) / mask.flatten(1).sum(-1).clamp_min(1)).mean()

    occupied = torch.stack([anchor.occupied for anchor in anchors]).to(decoded.atoms.device)
    pairs = (occupied[:, :, None] & occupied[:, None, :]).triu(1)
    if exclude_pairs is not None:
        pairs = pairs & ~exclude_pairs
    reference_bonds = torch.stack([anchor.decoded.bonds.argmax(-1).ne(0) for anchor in anchors]).to(pairs.device)
    bonds = kl(decoded.bonds, "bonds")
    atom_and_charge = kl(decoded.atoms, "atoms").mean() + masked_average(kl(decoded.charges, "charges"), occupied)
    return (0.5 * (masked_average(bonds, pairs & reference_bonds) + masked_average(bonds, pairs & ~reference_bonds))
            + 0.25 * atom_and_charge)


def _same_sites(hard, examples):
    """Require original element, charge and bond incidence in the selected ring."""
    kept = []
    for row, example in enumerate(examples):
        slots = sorted({slot for i, j, _ in example.perimeter for slot in (i, j)})
        if (torch.equal(hard.atoms[row, slots], example.atoms[slots])
                and torch.equal(hard.charges[row, slots], example.charges[slots])
                and torch.equal(hard.bonds[row, slots].ne(0), example.bond_presence[slots])):
            kept.append(row)
    return kept


def ring_replay_loss(model, examples, *, anchors=(), anchor_weight=0.):
    """Apply a cached site target only while its atom identities and topology agree."""
    if not examples or not math.isfinite(anchor_weight) or anchor_weight < 0:
        raise ValueError("Replay needs at least one site and a finite nonnegative anchor weight")
    device = next(model.parameters()).device
    points = torch.stack([example.latent for example in (*examples, *anchors)]).to(device)
    was_training = model.decoder.training
    model.decoder.eval()
    try:
        all_decoded = model.decode(points)
    finally:
        model.decoder.train(was_training)
    count = len(examples)
    decoded = DecoderOutput(all_decoded.atoms[:count], all_decoded.charges[:count], all_decoded.bonds[:count])
    with torch.no_grad():
        hard = decoded.harden(model.spec).to("cpu")
        kept = _same_sites(hard, examples)
    sites = [[(row, *edge) for edge in examples[row].perimeter] for row in kept]
    guard = [(row, *edge) for row in kept for edge in examples[row].guard]
    loss, stats = direct_motif_site_loss(decoded, sites, guard, motif="aromatic", draws=count)
    if anchors:
        reference_batch = DecoderOutput(all_decoded.atoms[count:], all_decoded.charges[count:], all_decoded.bonds[count:])
        retention = _anchor_loss(reference_batch, anchors)
        if not torch.isfinite(retention.detach()):
            raise FloatingPointError("Nonfinite prior anchor loss")
        loss = loss + anchor_weight * retention
        stats.update(anchors=len(anchors), anchor_loss=float(retention.detach()))
    return loss, stats


@torch.inference_mode()
def score_ring_bank(model, bank, batch_size=16):
    """Count valid mapped completions on an independent, untouched ring bank."""
    if model.training:
        raise ValueError("Evaluate replay panels in evaluation mode")
    device = next(model.parameters()).device
    outcomes = dict(attempts=len(bank), valid=0, same_site_valid=0, completed=0, same_site_completed=0)
    for start in range(0, len(bank), batch_size):
        group = bank[start:start + batch_size]
        z = torch.stack([example.latent for example in group]).to(device)
        hard = model.decode(z).harden(model.spec).to("cpu")
        same_site = set(_same_sites(hard, group))
        with rdBase.BlockLogs():
            for row, example in enumerate(group):
                result = verify_aromatic_assignment(hard.atoms[row].numpy(), hard.charges[row].numpy(),
                    hard.bonds[row].numpy(), model.spec, example.perimeter)
                if result is not None:
                    outcomes["valid"] += 1
                    outcomes["same_site_valid"] += int(row in same_site)
                    outcomes["completed"] += int(result)
                    outcomes["same_site_completed"] += int(result and row in same_site)
    return outcomes
