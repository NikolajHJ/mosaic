"""Check the mixed-loss derivative across the JAX/Torch boundary."""

import jax
import jax.numpy as jnp
import numpy as np

from mosaic.small_molecule.VAE.synthesis_loss import SynthesisLoss, _graph_difficulty
from mosaic.small_molecule.core.optimizers import evaluate_graph
from mosaic.small_molecule.core.state import RelaxedGraph


def test_synthesis_contributes_to_atom_and_bond_gradients():
    def model(graph, active):
        assert active.all()
        assert (graph.charges == 1).all()
        assert (graph.atoms[..., 0] == 0).all()
        return {"difficulty": graph.atoms[..., 2].sum() + graph.bonds[..., 1].sum()}

    def contact(graph, *, key):
        return -graph.X[:, 0].sum(), {}

    synthesis = SynthesisLoss("synfrag", 0.25, "test", "test", _graph_difficulty(model))
    graph = RelaxedGraph(
        X=jnp.array([[0.7, 0.3, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0]]),
        E_upper=jnp.array([[0.25, 0.75, 0, 0, 0]]),
    )
    mixed = synthesis.mix(contact)
    key = jax.random.key(17)
    evaluation = evaluate_graph(mixed, graph, key)

    np.testing.assert_allclose(evaluation.aux["synthesis_difficulty"], 2.6)
    np.testing.assert_allclose(evaluation.value, -0.025, atol=1e-7)
    np.testing.assert_allclose(evaluation.gradients.X[:, 0], -0.75)
    np.testing.assert_allclose(evaluation.gradients.X[:, 1], 0.25)
    np.testing.assert_allclose(evaluation.gradients.E_upper[0, 1], 0.5)
    np.testing.assert_allclose(mixed(graph, key=key)[0], evaluation.value)


def test_log_mixed_loss_and_gradient():
    graph = RelaxedGraph(
        X=jnp.array([[0.7, 0.3, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0]]),
        E_upper=jnp.array([[0.25, 0.75, 0, 0, 0]]),
    )

    def contact(graph, *, key):
        return -graph.X[:, 0].mean(), {}

    def model(graph, active):
        return {"difficulty": graph.atoms[..., 2].sum() + graph.bonds[..., 1].sum()}

    key = jax.random.key(17)
    for weight in (0.25, 1.0):
        synthesis = SynthesisLoss("synfrag", weight, "test", "test",
                                  _graph_difficulty(model), log_losses=True)
        evaluation = evaluate_graph(synthesis.mix(contact), graph, key)
        expected = (1 - weight) * np.log(0.55) + weight * np.log(2.6)
        np.testing.assert_allclose(evaluation.value, expected, atol=1e-7)
        np.testing.assert_allclose(evaluation.gradients.X[:, 0], -(1-weight) * 0.5 / 0.55)
        np.testing.assert_allclose(evaluation.gradients.X[:, 1], weight / 2.6)
        np.testing.assert_allclose(evaluation.gradients.E_upper[0, 1], 2 * weight / 2.6)
        assert synthesis.identity()["log_losses"] is True


def test_log_contact_only_and_nonpositive_synthesis():
    graph = RelaxedGraph(
        X=jnp.array([[1., 0, 0, 0, 0, 0], [1., 0, 0, 0, 0, 0]]),
        E_upper=jnp.array([[0.25, 0.75, 0, 0, 0]]),
    )
    key = jax.random.key(17)

    def contact(graph, *, key):
        return -graph.X[:, 0].mean(), {}

    only_contact = SynthesisLoss.from_config(
        {"model": "synfrag", "weight": 0, "log_losses": True}, "VAE.yaml"
    )
    result = evaluate_graph(only_contact.mix(contact), graph, key)
    np.testing.assert_allclose(result.value, np.log(1e-6))
    assert "synthesis_difficulty" not in result.aux

    synthesis = SynthesisLoss("synfrag", 1., "test", "test",
                              lambda atoms, bonds: -atoms[:, 0].mean(), log_losses=True)
    result = evaluate_graph(synthesis.mix(contact), graph, key)
    np.testing.assert_allclose(result.value, np.log(1e-6))
    assert np.isfinite(np.asarray(result.gradients.X)).all()
    assert SynthesisLoss.from_config({"model": "synfrag", "weight": 0}, "VAE.yaml") is None
