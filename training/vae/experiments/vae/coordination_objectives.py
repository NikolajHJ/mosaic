"""Verified argmax ring edits and replay of previously valid graphs that regressed."""
import numpy as np
import torch
from torch.nn import functional as F
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from experiments.vae.whole_ring import assignments, molecule
from latentmol.chemistry import inspect_graph
from latentmol.guidance.aromatic_sites import aromatic_candidates


def margin(logits, targets):
    other = logits.masked_fill(F.one_hot(targets, logits.shape[-1]).bool(), -torch.inf).amax(-1)
    return F.relu(.5 + other - logits.gather(-1, targets[:, None]).flatten()).mean()


def aromatic(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return mol is not None and rdMolDescriptors.CalcNumAromaticRings(mol) > 0


def ring_edits(a, c, b, scores, spec):
    mol = molecule(a, c, b, spec)
    if mol is None or rdMolDescriptors.CalcNumAromaticRings(mol):
        return ()
    choices = []
    for _, ring in aromatic_candidates(mol, np.flatnonzero(a), scores, spec.bond_names.index("AROMATIC")):
        for assignment in assignments(a, c, b, spec, ring, mol):
            edits = [(i,j,t) for (i,j,_),t in zip(ring, assignment) if b[i,j] != t]
            if 1 <= len(edits) <= 2:
                trial = b.copy()
                for i,j,t in edits:
                    trial[i,j] = trial[j,i] = t
                if aromatic(inspect_graph(a,c,trial,spec).smiles):
                    cost = sum(scores[i,j,b[i,j]] - scores[i,j,t] for i,j,t in edits)
                    choices.append((len(edits), cost, edits))
    return min(choices)[2] if choices else ()


def selective_loss(model, teacher, z):
    model.decoder.eval()
    try:
        live = model.decode(z)
        with torch.no_grad():
            ref = teacher(z).harden(model.spec).to("cpu")
        hard = live.harden(model.spec).to("cpu")
        logits = live.symmetric_bond_logits
        scores = logits.detach().cpu().numpy()
        rings, replay = [], []
        for n in range(len(z)):
            a,c,b = [x[n].numpy() for x in (hard.atoms,hard.charges,hard.bonds)]
            pa,pc,pb = [x[n].numpy() for x in (ref.atoms,ref.charges,ref.bonds)]
            original = inspect_graph(pa,pc,pb,model.spec).smiles
            current = inspect_graph(a,c,b,model.spec).smiles
            if original and (not current or (aromatic(original) and not aromatic(current))):
                terms = []
                for field, labels, mask in (
                    (live.atoms[n],pa,a!=pa), (live.charges[n],pc,(pa!=0)&(c!=pc)),
                    (logits[n],pb,np.triu((pb!=b)&(pa[:,None]!=0)&(pa[None,:]!=0),1))):
                    if mask.any():
                        where = torch.as_tensor(mask,device=z.device)
                        terms.append(margin(field[where],torch.as_tensor(labels[mask],device=z.device)))
                if terms:
                    replay.append(torch.stack(terms).mean())
            elif current and not aromatic(current):
                edits = ring_edits(a,c,b,scores[n],model.spec)
                if edits:
                    i,j,t = torch.tensor(edits,device=z.device).T
                    rings.append(margin(logits[n,i,j],t))
        zero = logits.new_zeros(())
        loss = .03*(torch.stack(rings).mean() if rings else zero)
        loss += .1*(torch.stack(replay).mean() if replay else zero)
        if loss.requires_grad:
            loss.backward()
        return float(loss.detach()), dict(verified_ring_targets=len(rings), replayed_regressions=len(replay))
    finally:
        model.decoder.train()
