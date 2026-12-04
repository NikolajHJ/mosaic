"""Check both directions of the contact reduction with an asymmetric pocket."""

import jax.numpy as jnp
import pytest

from mosaic.small_molecule.core.contracts import MolecularTrunkOutput
from mosaic.small_molecule.core.losses import NativeContactLoss
from mosaic.small_molecule.core.state import graph_from_hard


@pytest.mark.parametrize("percent", [None, 0, 25, 100])
def test_native_contact_residue_weight(percent):
    ligand, pocket, protein = (1, 5), (2, 0, 4), (0, 2, 3, 4)
    contacts = jnp.array([[0.9, 0.2, 0.1, 0.99], [0.8, 0.4, 0.3, 0.98]])
    logits = jnp.zeros((6, 6, 2)).at[
        jnp.asarray(ligand)[:, None], jnp.asarray(pocket + (3,))[None, :], :
    ].set(jnp.log(jnp.stack([contacts, 1 - contacts], axis=-1)))
    output = MolecularTrunkOutput(logits, jnp.array([4.0, 8.0]), ligand, protein)
    options = {} if percent is None else {"residue_percent": percent}
    term = NativeContactLoss(pocket_token_indices=pocket, **options)
    loss, metrics = term(graph_from_hard([0, 0], [1]), output, key=None)

    atom_score = (0.9 + 0.8) / 2
    residue_score = (0.9 + 0.4 + 0.3) / 3
    weight = (percent or 0) / 100
    expected = (1 - weight) * atom_score + weight * residue_score
    assert float(loss) == pytest.approx(-expected)
    assert float(metrics["contact_score"]) == pytest.approx(expected)
    if percent:
        assert float(metrics["atom_contact_score"]) == pytest.approx(atom_score)
        assert float(metrics["residue_contact_score"]) == pytest.approx(residue_score)


@pytest.mark.parametrize("percent", [-1, 101, float("nan"), True, "50"])
def test_native_contact_rejects_invalid_percentage(percent):
    with pytest.raises(ValueError, match="contact_residue_percent"):
        NativeContactLoss(pocket_token_indices=(0,), residue_percent=percent)


def test_native_contact_residue_weight_requires_pocket():
    with pytest.raises(ValueError, match="explicit pocket"):
        NativeContactLoss(residue_percent=50)

