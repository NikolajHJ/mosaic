"""Fixed-panel sampling and paired activity measurements for the whole-ring pilot."""

from collections import Counter
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
import torch

from experiments.vae.aromatic_replay import build_valid_anchors, _same_sites
from experiments.vae.whole_ring import build_sites, replay_objective
from latentmol.chemistry import inspect_graph
from latentmol.experiments import write_json
from latentmol.guidance.aromatic_sites import verify_aromatic_assignment
from latentmol.sampling import sample_hard_graph
from latentmol.training.occupancy_monitor import _inspect


class WholeRingProtocol:
    def __init__(self, model, policy):
        self.policy = policy
        seed = policy["bank_seed"]
        self.train, train_counts = build_sites(model, policy["bank_draws"], seed)
        self.test, test_counts = build_sites(model, policy["heldout_draws"], seed + 1)
        self.anchors = build_valid_anchors(model, draws=policy["anchor_draws"], seed=seed + 2)
        if not self.anchors:
            raise ValueError("No valid prior anchors")
        for item in self.anchors:
            b = item.decoded.bonds
            item.decoded.bonds = (b + b.transpose(0, 1)) * 0.5
        self.counts = dict(train=train_counts, heldout=test_counts, independent_anchors=len(self.anchors))

    def auxiliary(self, arm, model, step):
        p = self.policy
        if arm == "control" or (step + 1) % p["every_updates"]:
            return None
        if arm not in {"whole_ring", "protected_ring"}:
            raise ValueError(arm)
        def draw(bank, n, salt):
            rng = torch.Generator().manual_seed(p["bank_seed"] + salt + 10 * step)
            return [bank[i] for i in torch.randint(len(bank), (n,), generator=rng).tolist()]
        def backward():
            sites = draw(self.train, p["sites_per_update"], 3)
            protect = arm == "protected_ring"
            anchors = draw(self.anchors, p["anchors_per_update"], 4) if protect else []
            loss, metrics = replay_objective(model, sites, anchors, p["protection_weight"] if protect else 0.)
            weighted = p["ring_weight"] * loss
            if not torch.isfinite(weighted):
                raise FloatingPointError("Nonfinite whole-ring objective")
            weighted.backward()
            return float(weighted.detach()), metrics
        return backward


def observation(result):
    smiles = result.smiles
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return dict(smiles=smiles, valid=mol is not None, aromatic=bool(mol and rdMolDescriptors.CalcNumAromaticRings(mol)),
                failure=result.failure_reason or ("smiles_roundtrip" if mol is None else None))


@torch.inference_mode()
def save_draws(model, protocol, seed, draws, batch, path):
    """Save one row per identical latent and categorical RNG draw, including failed graphs."""
    if model.training:
        raise ValueError("Evaluate in inference mode")
    device = next(model.parameters()).device
    points = torch.randn(draws, model.config.latent, generator=torch.Generator().manual_seed(seed))
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    rows = dict(argmax=[], categorical=[], heldout_sites=[])
    with rdBase.BlockLogs():
        for z in points.split(batch):
            out = model.decode(z.to(device))
            for key, hard in (("argmax", out.harden(model.spec)),
                              ("categorical", sample_hard_graph(out, model.spec, generator=rng))):
                rows[key].extend(observation(r) for r in _inspect(hard, model.spec))
        for i in range(0, len(protocol.test), batch):
            sites = protocol.test[i:i + batch]
            z = torch.stack([s.latent for s in sites]).to(device)
            hard = model.decode(z).harden(model.spec).to("cpu")
            kept = set(_same_sites(hard, sites))
            for j, site in enumerate(sites):
                arrays = [x[j].numpy() for x in (hard.atoms, hard.charges, hard.bonds)]
                entry = observation(inspect_graph(*arrays, model.spec))
                mapped = j in kept
                entry.update(mapped=mapped, completed=bool(mapped and entry["valid"] and
                    verify_aromatic_assignment(*arrays, model.spec, site.perimeter)))
                rows["heldout_sites"].append(entry)
    write_json(Path(path), dict(seed=seed, draws=draws, batch=batch, rows=rows))
    return rows


def paired_changes(control, arm):
    summary = {}
    for panel in control:
        stats = Counter()
        keys = ("valid", "aromatic", "completed") if panel == "heldout_sites" else ("valid", "aromatic")
        for old, new in zip(control[panel], arm[panel], strict=True):
            for key in keys:
                stats[key + "_gained"] += int(new[key] and not old[key])
                stats[key + "_lost"] += int(old[key] and not new[key])
            if old["valid"] and not new["valid"]:
                stats["lost_to_" + new["failure"]] += 1
        summary[panel] = dict(stats)
    return summary
