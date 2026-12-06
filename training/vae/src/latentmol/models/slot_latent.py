"""A continuous slot-wise graph bottleneck for the reconstruction study."""

import torch
from torch import nn
from torch.nn import functional as F

from latentmol.representation import DecoderOutput


class SlotLatent(nn.Module):
    """Encode local adjacency into a small Gaussian code per canonical slot."""

    def __init__(self, spec, width=32, hidden=256, *, relative=False):
        super().__init__()
        self.spec = spec
        self.width = width
        n = spec.max_nodes
        self.relative = relative
        slots = torch.arange(n)
        self.register_buffer(
            "absolute_indices",
            (slots[:, None] + slots[None, :]).remainder(n),
            persistent=False,
        )
        self.register_buffer(
            "relative_indices",
            (slots[None, :] - slots[:, None]).remainder(n),
            persistent=False,
        )
        atoms, charges, bonds = (
            len(spec.atomic_numbers),
            len(spec.formal_charges),
            len(spec.bond_names),
        )
        self.encoder = nn.Sequential(
            nn.Linear(atoms + charges + n * (bonds - 1), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )
        self.logvar = nn.Parameter(torch.full((width,), -5.0))
        self.decode_hidden = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.atom_head = nn.Linear(hidden, atoms)
        self.charge_head = nn.Linear(hidden, charges)
        self.bond_rows = nn.Linear(hidden, n * bonds)

    def encode(self, graph):
        atom = F.one_hot(graph.atoms, len(self.spec.atomic_numbers)).float()
        charge = F.one_hot(graph.charges, len(self.spec.formal_charges)).float()
        bond = F.one_hot(graph.bonds, len(self.spec.bond_names)).float()
        return self.encode_probabilities(atom, charge, bond)

    def encode_probabilities(self, atom, charge, bond):
        """Use the same encoder for hard inputs and relaxed graph probabilities."""
        # A nonbond contributes no row feature. Present bonds retain their type.
        pair = bond[..., 1:]
        if self.relative:
            pair = self.reindex(pair, self.absolute_indices)
        mean = self.encoder(torch.cat((atom, charge, pair.flatten(2)), -1))
        return mean, self.logvar.clamp(-8, 2).expand_as(mean)

    @staticmethod
    def reindex(pair, indices):
        """Gather a different column order for each source atom's row."""
        return torch.gather(pair, 2, indices[None, :, :, None].expand_as(pair))

    def decode(self, z):
        h = self.decode_hidden(z)
        n = self.spec.max_nodes
        b = self.bond_rows(h).reshape(len(z), n, n, len(self.spec.bond_names))
        if self.relative:
            b = self.reindex(b, self.relative_indices)
        return DecoderOutput(
            self.atom_head(h), self.charge_head(h), (b + b.transpose(1, 2)) * 0.5
        )

    def cycle_error(self, z, logits):
        """Compare a code to the code for the graph it represents, in code units."""
        graph = logits.probabilities()
        mean, _ = self.encode_probabilities(graph.atoms, graph.charges, graph.bonds)
        return (mean - z).square().mean(dim=(1, 2))


class AugmentedGraphDecoder(nn.Module):
    """One smooth decoder for both inference from an input and Gaussian draws."""

    def __init__(
        self,
        base,
        slot,
        global_width=256,
        midpoint=31.0,
        gate_width=0.65,
        *,
        cycle_threshold=None,
        cycle_width=0.025,
        off_support_residual=0.0,
    ):
        super().__init__()
        self.base = base
        self.slot = slot
        self.global_width = global_width
        self.midpoint = midpoint
        if gate_width <= 0 or cycle_width <= 0:
            raise ValueError("Routing widths must be positive")
        self.gate_width = gate_width
        self.cycle_threshold = cycle_threshold
        self.cycle_width = cycle_width
        if not 0 <= off_support_residual < 1:
            raise ValueError("Off-support residual must be in [0, 1)")
        self.off_support_residual = off_support_residual

    @property
    def latent_dim(self):
        return self.global_width + self.slot.spec.max_nodes * self.slot.width

    def route_weight(self, parent, local, local_z):
        occupied = 1 - parent.atoms.softmax(-1)[..., 0]
        weight = torch.sigmoid((occupied.sum(-1) - self.midpoint) / self.gate_width)
        if self.cycle_threshold is not None:
            if local_z is None:
                raise ValueError("Cycle gate requires the local latent")
            cycle = self.slot.cycle_error(local_z, local)
            recognised = torch.sigmoid(
                (self.cycle_threshold - cycle) / self.cycle_width
            )
            weight = weight * recognised
        return weight

    def blend(self, parent, local, weight):
        mixture = torch.lerp(parent, local, weight)
        if not self.off_support_residual:
            return mixture
        # Bound each category shift to a fraction of half the parent margin.
        # When weight is zero the local logits can move probabilities without
        # changing the parent's argmax. The ordinary blend still uses the gate.
        leading = parent.topk(2, dim=-1).values
        margin = leading[..., :1] - leading[..., 1:]
        direction = local - local.mean(dim=-1, keepdim=True)
        norm = (1 + direction.square().sum(dim=-1, keepdim=True)).sqrt()
        return mixture + (
            (1 - weight) * (self.off_support_residual / 2) * margin * direction / norm
        )

    def combine(self, parent, local, local_z=None):
        weight = self.route_weight(parent, local, local_z)
        bonds = self.blend(
            parent.symmetric_bond_logits,
            local.symmetric_bond_logits,
            weight[:, None, None, None],
        )
        return DecoderOutput(
            self.blend(parent.atoms, local.atoms, weight[:, None, None]),
            self.blend(parent.charges, local.charges, weight[:, None, None]),
            (bonds + bonds.transpose(1, 2)) * 0.5,
        )

    def forward(self, z):
        base, local = z.split(
            (self.global_width, self.latent_dim - self.global_width), dim=-1
        )
        local = local.reshape(len(z), self.slot.spec.max_nodes, self.slot.width)
        return self.combine(self.base(base), self.slot.decode(local), local)


class SharedGraphDecoder(AugmentedGraphDecoder):
    """Use the same vector for the baseline and compact slot interpretation."""

    def __init__(self, base, slot, global_width=256, **kwargs):
        super().__init__(base, slot, global_width, **kwargs)
        self.slot_coordinates = slot.spec.max_nodes * slot.width
        if self.slot_coordinates > global_width:
            raise ValueError("Slot code is wider than the shared latent")
        if self.cycle_threshold is None:
            raise ValueError("Shared code requires a cycle gate")

    @property
    def latent_dim(self):
        return self.global_width

    def encode(self, graph):
        local, logvar = self.slot.encode(graph)
        extra = self.latent_dim - self.slot_coordinates
        return F.pad(local.flatten(1), (0, extra)), F.pad(logvar.flatten(1), (0, extra))

    def forward(self, z):
        local = z[:, : self.slot_coordinates].reshape(
            len(z), self.slot.spec.max_nodes, self.slot.width
        )
        return self.combine(self.base(z), self.slot.decode(local), local)


class SlotReconstructionVAE(nn.Module):
    """Experimental interface for canonical graphs and one continuous latent."""

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.spec = decoder.slot.spec
        self.latent_dim = decoder.latent_dim

    def encode_canonical(self, graph):
        """Accept canonical hard graphs from the cache or the SMILES encoder."""
        if isinstance(self.decoder, SharedGraphDecoder):
            return self.decoder.encode(graph)
        mean, logvar = self.encoder(graph, from_canonical_cache=True)
        local, local_logvar = self.decoder.slot.encode(graph)
        return (
            torch.cat((mean, local.flatten(1)), dim=-1),
            torch.cat((logvar, local_logvar.flatten(1)), dim=-1),
        )

    def decode(self, z):
        return self.decoder(z)

    def forward(self, graph):
        mean, _ = self.encode_canonical(graph)
        return self.decode(mean)
