import numpy as np
import torch

from .base_gap import RelaxedGraph, sharpen
from .trajectory import trial_ladder


def test_bonds():
    p = torch.tensor([[.40, .35, .25, 0, 0], [1., 0, 0, 0, 0]], requires_grad=True)
    result = sharpen(RelaxedGraph(p, p, p)).bonds
    assert result[0, 0] > .5 and torch.equal(result[1], p[1])
    assert torch.allclose(result.sum(-1), torch.ones(2))
    result[:, 0].sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad[0].norm() > 0


def test_selection():
    def choose(rank, valid):
        def evaluate(z):
            s = float(z[0])
            return s, dict(valid=valid and s < 1), dict(total=-s)
        return trial_ladder(np.zeros(1), np.ones(1), -np.ones(1), None, 0.,
                            evaluate, relaxed_only=True, rank_trial=rank)
    trials, _, picked = choose(lambda s: abs(s-.25), True)
    assert picked == .25 and len(trials) == 4 and sum(t["accepted"] for t in trials) == 1
    assert choose(None, True)[2] == 1
    assert choose(lambda s: s, False)[2] == 1
