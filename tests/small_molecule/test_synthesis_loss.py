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
