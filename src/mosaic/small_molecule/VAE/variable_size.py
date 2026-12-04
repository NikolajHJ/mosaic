"""Variable-size latent updates over the frozen VAE's atom slots."""

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch

from .optimization import LatentOptimization


# The Protenix-Tiny prepared ligand context requires at least two atoms.
MIN_ATOMS = 2


@dataclass(frozen=True)
class SizePolicy:
    mode: str
    absent_threshold: float
    size_penalty_weight: float

    @classmethod
    def from_config(cls, options):
        if not isinstance(options, dict) or options.keys() - {
            "mode", "absent_threshold", "size_penalty_weight",
        }:
            raise ValueError("vae_size accepts mode, absent_threshold and size_penalty_weight.")
        mode = options.get("mode")
        if mode not in ("threshold", "add_remove"):
            raise ValueError("vae_size.mode must be threshold or add_remove.")
        if mode == "add_remove" and "absent_threshold" in options:
            raise ValueError("absent_threshold applies only to vae_size.mode: threshold.")
        threshold = options.get("absent_threshold", 0.5)
        weight = options.get("size_penalty_weight", 0.0)
        if type(threshold) not in (int, float) or not 0 < threshold < 1:
            raise ValueError("vae_size.absent_threshold must be between zero and one.")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise ValueError("vae_size.size_penalty_weight must be finite and nonnegative.")
        return cls(mode, float(threshold), float(weight))


class VariableLatentOptimization(LatentOptimization):
    """Update the latent, then choose which decoder slots are physically present."""

    _allows_size_changes = True

    def __init__(self, provider, z, slots, identity, rate, settings, *, policy, saved_slot_order=None):
        self.policy = policy
        # A stable slot order lets candidates reuse the compact scorer by count.
        # Keep a SMILES start's native atom order as the initial prefix.
        all_slots = torch.arange(provider.capacity)
        if saved_slot_order is None:
            inactive = all_slots[~torch.isin(all_slots, slots)]
            self.slot_order = torch.cat((slots, inactive))
        else:
            order = torch.from_numpy(saved_slot_order)
            if (order.dtype != torch.long or not torch.equal(order.sort().values, all_slots)
                    or not torch.equal(order[torch.isin(order, slots)], slots)):
                raise ValueError("Invalid VAE slot order in the variable-size checkpoint.")
            self.slot_order = order
        super().__init__(provider, z, slots, identity, rate, settings)

    @property
    def optimizer_record(self):
        return super().optimizer_record | {"size_policy": asdict(self.policy)}

    def arrays(self):
        return super().arrays() | {"vae_slot_order": self.slot_order.numpy()}

    def _logits_and_presence(self, z):
        logits = self.provider.decode_logits(z)
        presence = self.provider.occupancy_log_odds(logits[0], self.identity["temperature"])
        return logits, presence

    def _point_from_logits(self, z, logits, presence, slots):
        outputs = self.provider.decode_slots(*logits, slots, self.identity["temperature"])
        return self._make_point(z, outputs, slots, presence.sigmoid().sum())

    def _point(self, z):
        z = z.detach().requires_grad_(True)
        logits, presence = self._logits_and_presence(z)
        return self._point_from_logits(z, logits, presence, self.slots)

    def _size_penalty(self, count):
        return self.policy.size_penalty_weight * (count - self.identity["n_atoms"]) ** 2

    def _penalty(self, point):
        if not self.policy.size_penalty_weight:
            return 0.0
        count = point.expected_atom_count if self.policy.mode == "threshold" else len(point.slots)
        return self._size_penalty(count)

    def state_metrics(self, contact_loss):
        penalty = self._penalty(self._current)
        if torch.is_tensor(penalty):
            penalty = float(penalty.detach())
        return {
            "loss": contact_loss + penalty,
            "contact_loss": contact_loss,
            "size_penalty": penalty,
            "expected_atom_count": float(self._current.expected_atom_count.detach()),
            "active_vae_slots": self.slots.tolist(),
        }

    def _trial(self, z, score):
        z = z.detach().requires_grad_(True)
        logits, presence = self._logits_and_presence(z)
        if self.policy.mode == "threshold":
            slots, report = self._threshold_slots(presence.detach())
            point = self._point_from_logits(z, logits, presence, slots)
            value = self._loss_value(point, score(point.graph)) if self.settings.backtracking else None
        else:
            if score is None:
                raise ValueError("VAE add/remove requires a graph scoring callback.")
            slots, value, report = self._score_candidates(logits, presence.detach(), score)
            point = self._point_from_logits(z, logits, presence, slots)
        return point, value, report

    def _threshold_slots(self, presence):
        # Use log odds directly to keep a stable decision near the cutoff.
        cutoff = self.policy.absent_threshold
        active = presence > math.log1p(-cutoff) - math.log(cutoff)
        threshold_count = int(active.sum())
        if threshold_count < MIN_ATOMS:
            active[presence.argsort(descending=True, stable=True)[:MIN_ATOMS]] = True
        slots = self.slot_order[active[self.slot_order]]
        return slots, {
            "threshold_atom_count": threshold_count,
            "added_slots": slots[~torch.isin(slots, self.slots)].tolist(),
            "removed_slots": self.slots[~torch.isin(self.slots, slots)].tolist(),
        }

    @torch.no_grad()
    def _score_candidates(self, logits, presence, score_candidate):
        temperature = self.identity["temperature"]
        inactive = self.slot_order[~torch.isin(self.slot_order, self.slots)]
        candidates = [("original", self.slots, None)]
        if len(inactive):
            added = inactive[presence[inactive].argmax()]
            add_slots = self.slot_order[torch.isin(self.slot_order, torch.cat((self.slots, added[None])))]
            candidates.append(("add", add_slots, int(added)))
        if len(self.slots) > MIN_ATOMS:
            removed = self.slots[presence[self.slots].argmin()]
            candidates.append(("remove", self.slots[self.slots != removed], int(removed)))

        results = []
        best_loss = math.inf
        chosen = None
        for action, slots, slot in candidates:
            graph = self._as_graph(self.provider.decode_slots(*logits, slots, temperature))
            contact = float(score_candidate(graph))
            penalty = self._size_penalty(len(slots))
            total = contact + penalty
            finite = math.isfinite(total)
            results.append({
                "action": action,
                "changed_slot": slot,
                "n_atoms": len(slots),
                "contact_loss": contact if math.isfinite(contact) else None,
                "size_penalty": penalty,
                "total_loss": total if finite else None,
            })
            if finite and total < best_loss:
                chosen, best_loss = (action, slots), total
        if chosen is None:
            raise FloatingPointError("All VAE resize candidates have nonfinite losses.")
        return chosen[1], best_loss, {"chosen": chosen[0], "candidates": results}


def save_variable_trajectory(path, atoms, bonds, slots):
    """Write compact per-state graphs as packed arrays without pickled objects."""
    np.savez_compressed(
        path, format="variable_vae_v1",
        X=np.concatenate(atoms), E_upper=np.concatenate(bonds),
        atom_offsets=np.cumsum([0, *map(len, atoms)], dtype=np.int64),
        bond_offsets=np.cumsum([0, *map(len, bonds)], dtype=np.int64),
        vae_slots=np.concatenate(slots),
    )
