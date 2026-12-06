"""Check the latent scaling rules using PyTorch Adam as an independent oracle."""

import math
import pytest
import torch

from experiments.vae.protenix_stability.scaling import LatentStepPolicy, ScalingConfig


def test_raw_gradient_clipping_equals_a_tighter_displacement_cap():
    policy = LatentStepPolicy("clipped", ScalingConfig(clip_norm=.04), learning_rate=4.64159, max_step_norm=.5)
    for raw in ([.001, .001], [2., -1.], [0., 0.]):
        grad = torch.tensor(raw, dtype=torch.float64)
        move = policy.propose(grad)
        norm = float(grad.norm())
        scale = min(4.64159, 4.64159 * .04 / norm) if norm else 4.64159
        torch.testing.assert_close(move.displacement, -scale * grad)
        policy.commit(move)


@pytest.mark.parametrize("mode", ["adam", "clipped_adam", "checked_adam"])
def test_adam_matches_torch_with_an_initial_norm_matched_rate(mode):
    config = ScalingConfig(clip_norm=.04)
    policy = LatentStepPolicy(mode, config, learning_rate=.15, max_step_norm=100.)
    point = torch.nn.Parameter(torch.tensor([.5, -.5, 0.], dtype=torch.float64))
    parameter = torch.nn.Parameter(point.detach().clone())
    optimizer = None
    for i, raw in enumerate(([.03, .9, 0.], [.01, -.01, .02], [100., .5, .2], [0., 0., 0.]), start=1):
        grad = torch.tensor(raw, dtype=point.dtype)
        proposal = policy.propose(grad)
        if optimizer is None:
            assert float(proposal.displacement.norm()) == pytest.approx(.15 * float(grad.norm()))
            optimizer = torch.optim.Adam([parameter], lr=proposal.diagnostics["effective_lr"],
                                         betas=(config.beta1, config.beta2), eps=config.epsilon)
        if mode == "clipped_adam" and float(grad.norm()) > config.clip_norm:
            grad = grad * (config.clip_norm / float(grad.norm()))
        parameter.grad = grad
        optimizer.step()
        with torch.no_grad():
            point.add_(proposal.displacement)
        torch.testing.assert_close(point, parameter, rtol=1e-12, atol=1e-12)
        policy.commit(proposal)
        assert policy.step == i
        state = optimizer.state[parameter]
        torch.testing.assert_close(policy.first_moment, state["exp_avg"])
        torch.testing.assert_close(policy.second_moment, state["exp_avg_sq"])


def test_rejected_adam_ladders_do_not_advance_moments_or_rate():
    policy = LatentStepPolicy("checked_adam", ScalingConfig(.04), learning_rate=4.64159, max_step_norm=.5)
    grad = torch.tensor([1., -2., .03], dtype=torch.float64)
    proposal = policy.propose(grad)
    assert float(proposal.displacement.norm()) == pytest.approx(.5)
    retry = policy.propose(grad)
    torch.testing.assert_close(retry.displacement, proposal.displacement)
    assert policy.step == 0 and policy.first_moment is None and policy.learning_rate is None
    # A backtracked fraction still represents one accepted gradient observation.
    policy.commit(retry)
    with pytest.raises(ValueError, match="previous optimizer step"):
        policy.commit(proposal)
    next_grad = -grad + .02
    refused = policy.propose(next_grad)
    retried = policy.propose(next_grad)
    torch.testing.assert_close(retried.first_moment, refused.first_moment)
    torch.testing.assert_close(retried.second_moment, refused.second_moment)
    torch.testing.assert_close(retried.displacement, refused.displacement)
    assert policy.step == 1


def test_nonfinite_experiments_fail_explicitly():
    with pytest.raises(ValueError):
        ScalingConfig(clip_norm=math.nan)
    with pytest.raises(ValueError):
        ScalingConfig(clip_norm=.04, beta1=1.)
    policy = LatentStepPolicy("adam", ScalingConfig(.04), learning_rate=1., max_step_norm=.5)
    with pytest.raises(FloatingPointError):
        policy.propose(torch.tensor([math.inf]))
