"""Replay verified parent sites and separate successful edits from lost supervision."""

from collections import Counter

from rdkit import rdBase
import torch

from experiments.vae.aromatic_margin import minimal_edit
from experiments.vae.aromatic_replay import _same_sites
from latentmol.guidance.aromatic_sites import verify_aromatic_assignment


@torch.inference_mode()
def site_fates(model, sites):
    """Classify each original site once, in the order used by the training loss."""
    counts = Counter()
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with rdBase.BlockLogs():
            for start in range(0, len(sites), 16):
                batch = sites[start:start + 16]
                out = model.decode(torch.stack([s.latent for s in batch]).to(device))
                hard = out.harden(model.spec).to("cpu")
                mapped = set(_same_sites(hard, batch))
                bonds = out.symmetric_bond_logits.float().cpu()
                for row, site in enumerate(batch):
                    edges = site.perimeter
                    fields = [f[row].numpy() for f in (hard.atoms, hard.charges, hard.bonds)]
                    if row not in mapped:
                        counts["alignment_lost"] += 1
                    elif verify_aromatic_assignment(*fields, model.spec, edges):
                        counts["already_aromatic"] += 1
                    else:
                        logits = torch.stack([bonds[row, i, j] for i, j, _ in edges])
                        edits = minimal_edit(*fields, edges, logits.numpy(), model.spec)
                        counts["eligible" if edits else "no_verified_edit"] += 1
    finally:
        model.train(was_training)
    if sum(counts.values()) != len(sites):
        raise RuntimeError("Incomplete bank census")
    return dict(counts)
