"""Decoder-only checks of the per-feature step limits used by the Protenix pilot."""

import pytest
import torch

# The native design bridge ships in the sealed Protenix experiment release.
# A training-only checkout can still run its independent VAE tests.
pytest.importorskip("latentmol.graph_policy", reason="requires the native Protenix experiment source")
from experiments.vae.protenix_stability.feature_guard import FEATURE_LIMITS, restrict_feature_change
from latentmol.graph_policy import graph_from_decoder
from latentmol.representation import DecoderOutput, GraphSpec


class ProbeDecoder:
    spec = GraphSpec(max_nodes=3, atomic_numbers=(0, 6, 7), formal_charges=(-1, 0, 1),
                     bond_names=("NONE", "SINGLE", "DOUBLE"))

    def __init__(self, family):
        self.family = family
        self.calls = 0

    def decode(self, point):
        self.calls += 1
        z = point.flatten()[0]
        atoms = z.new_zeros((1, 3, 3))
        charges = torch.zeros_like(atoms)
        bonds = z.new_zeros((1, 3, 3, 3))
        if self.family == "atom_total_variation":
            atoms[0, 0, 1] = 10 * z
        elif self.family == "expected_charge":
            charges[0, 0, -1] = 10 * z
        elif self.family == "bond_presence":
            bonds[0, 0, 1, 0] = bonds[0, 1, 0, 0] = 10 * z
        elif self.family == "absent":
            atoms[0, 2, 1] = charges[0, 2, -1] = 10 * z
            bonds[0, 0, 2, 0] = bonds[0, 2, 0, 0] = 10 * z
        elif self.family == "discontinuous":
            atoms[0, 0, 1] = 10 * (z > 0)
        return DecoderOutput(atoms, charges, bonds)


def trial(family, delta):
    model = ProbeDecoder(family)
    active = torch.tensor([True, True, False])
    point = torch.zeros((1, 1))
    graph = graph_from_decoder(model.decode(point), model.spec, temperature=1., fixed_active=active)
    result, info = restrict_feature_change(model, {"point": point, "graph": graph},
                                           torch.full_like(point, delta), active, 1.)
    assert model.calls - 1 == info["decoder_evaluations"]
    return result, info


@pytest.mark.parametrize("family", list(FEATURE_LIMITS))
def test_backtracks_each_effective_feature_separately(family):
    result, info = trial(family, 1.)
    assert result is not None and 0 < info["scale"] < 1.
    assert result.item() == info["scale"]
    assert info["initial_changes"][family] > FEATURE_LIMITS[family]
    assert info["last_changes"][family] <= FEATURE_LIMITS[family]
    assert all(info["last_changes"][name] == 0 for name in FEATURE_LIMITS if name != family)


def test_inactive_changes_use_full_step_and_stall_never_uses_failing_proposal():
    result, info = trial("absent", 1.)
    assert result.item() == info["scale"] == info["decoder_evaluations"] == 1
    result, info = trial("discontinuous", 1.)
    assert result is None and info["scale"] is None and info["status"] == "floor"
    assert info["decoder_evaluations"] == 13
    result, info = trial("atom_total_variation", 0.)
    assert result is None and info["decoder_evaluations"] == 0
