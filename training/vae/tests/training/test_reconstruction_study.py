import pytest
import torch
from experiments.vae.compact_motif_pilot import bond_order_update
from experiments.vae.reconstruction_presence import presence_loss
from experiments.vae.reconstruction_study import oracle_graphs
from latentmol.models.presence_head import PresenceHead
from latentmol.models.reconstruction_adapter import MeanCorrection
from latentmol.representation import DecoderOutput, HardGraphBatch


def test_motif_update_changes_bond_order_but_preserves_presence_margin():
    n = 3
    b = torch.tensor([2.0, 1.0, -1.0, -1.0, -1.0]).expand(2, n, n, 5).clone()
    b[:, 0, 1, 1] = b[:, 1, 0, 1] = 3.0
    state = torch.randn(2, n, 3)
    parent = DecoderOutput(state, state, b)
    delta = torch.zeros_like(b)
    delta[..., 4] = 32.0
    proposal = DecoderOutput(state, state, (b + delta).requires_grad_())
    result = bond_order_update(parent, proposal, torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(result.bonds[0], b[0], rtol=0, atol=0)
    assert torch.equal(result.bonds.argmax(-1).eq(0), b.argmax(-1).eq(0))
    assert torch.equal(result.bonds, result.bonds.transpose(1, 2))
    assert result.bonds[1, 0, 1].argmax().item() == 4
    (g,) = torch.autograd.grad(result.bonds[1, 0, 1, 1], proposal.bonds)
    assert g.isfinite().all() and g.norm() > 0


def test_presence_changes_only_none_and_starts_at_identity():
    b, n = 2, 5
    x = torch.randn(b, n, n, 5)
    raw = DecoderOutput(torch.randn(b, n, 10), torch.randn(b, n, 5), x)
    head = PresenceHead(10, 5, 4)
    state = torch.randn(b, n, n, 4, requires_grad=True)
    y = head(raw, state, raw.symmetric_bond_logits)
    torch.testing.assert_close(y.bonds, raw.symmetric_bond_logits)
    with torch.no_grad():
        head.readout[-1].weight.normal_(std=0.1)
    y = head(raw, state, raw.symmetric_bond_logits)
    assert torch.equal(y.bonds, y.bonds.transpose(1, 2))
    torch.testing.assert_close(y.bonds[..., 1:], raw.symmetric_bond_logits[..., 1:])
    y.bonds[..., 0].sum().backward()
    assert state.grad.isfinite().all() and state.grad.norm() > 0


def test_mean_initialization_identity_and_bound():
    mu = torch.randn(2, 8)
    head = MeanCorrection(16, 8, radius=2.0)
    hidden = torch.randn(2, 16)
    torch.testing.assert_close(head(hidden, mu), mu)
    with torch.no_grad():
        head.residual[-1].bias.fill_(10)
    norm = (head(hidden, mu) - mu).norm(dim=-1)
    assert (norm <= 2.0).all() and (norm > 1.9).all()


def test_oracles_split_missing_extra_and_bond_order():
    n = 4
    a = torch.ones(1, n, dtype=torch.long)
    c = torch.full_like(a, 2)
    b = torch.zeros(1, n, n, dtype=torch.long)
    q = b.clone()
    b[:, 0, 1] = b[:, 1, 0] = 1
    q[:, 0, 2] = q[:, 2, 0] = 1
    b[:, 1, 2] = b[:, 2, 1] = 1
    q[:, 1, 2] = q[:, 2, 1] = 2
    raw = torch.nn.functional.one_hot(b, 5).float()
    raw[:, 0, 2, 2] = raw[:, 2, 0, 2] = 0.5
    outputs = dict(oracle_graphs(HardGraphBatch(a, c, b), HardGraphBatch(a, c, q), raw))
    assert outputs["restore_missing"].bonds[0, 0, 2] == 2
    assert outputs["remove_extras"].bonds[0, 0, 1] == 0
    assert outputs["orders"].bonds[0, 1, 2] == 2
    assert outputs["topology"].bonds[0, 1, 2] == 1
    assert outputs["bonds"].bonds.equal(q)


@pytest.mark.parametrize("mode", ["balanced", "gap", "ranking"])
def test_separate_presence_feedback_for_extra_and_missing(mode):
    before = torch.tensor([[2.0, -2.0, 1.0, -1.0]])
    after = before.clone().requires_grad_()
    yes = torch.tensor([[0, 1, 0, 1]], dtype=torch.bool)
    v = presence_loss(before, after, yes, torch.ones_like(yes), mode)
    v.backward()
    assert (after.grad[~yes] > 0).all() and (after.grad[yes] < 0).all()


def test_size_calibration_is_continuous_and_preserves_non_none_labels():
    from latentmol.models.size_calibration import SizeCalibratedPresence

    n = 6
    c = torch.zeros(2, n, 5)
    a = torch.zeros(2, n, 10, requires_grad=True)
    with torch.no_grad():
        a[0, :, 0] = 8.0
        a[1, :, 1] = 8.0
    b = torch.randn(2, n, n, 5)
    raw = DecoderOutput(a, c, b)
    y = SizeCalibratedPresence(2.0, 4.0, 0.7)(raw)
    d = y.bonds - raw.symmetric_bond_logits
    assert d[0, :, :, 0].mean() < 0.01
    assert d[1, :, :, 0].mean() > 1.5
    assert not d[..., 1:].any()
    d[..., 0].sum().backward()
    assert a.grad.isfinite().all() and a.grad.abs().max() > 0


def test_degree_projection_zero_initialization_and_gradients():
    from latentmol.models.degree_presence import DegreePresence

    m = torch.randn(3, 5, 5)
    m = (m + m.transpose(1, 2)) / 2
    h = torch.randn(3, 5, 6)
    v = torch.randn(3, 5).sigmoid()
    layer = DegreePresence(6)
    o, target = layer(m, v, h, torch.ones(3))
    torch.testing.assert_close(o, m)
    target.square().mean().backward()
    assert layer.degree_delta[-1].weight.grad.norm() > 0


def test_frozen_degree_bundle_matches_explicit_forward():
    from experiments.vae.portable import ASSETS, load_control, load_degree_decoder
    from latentmol.models.confirmed_tail import load_refinement
    from latentmol.models.degree_presence import DegreePresence
    from latentmol.models.size_calibration import SizeCalibratedPresence

    if not (ASSETS / "degree-1500.pt").is_file():
        pytest.skip("Requires the optional degree comparison weights")
    model = load_control(ASSETS / "checkpoint.pt", "cpu")
    decoder = load_degree_decoder(model, ASSETS, "cpu")
    z = torch.randn(1, model.config.latent, requires_grad=True)
    with torch.no_grad():
        raw, h = model.decode_with_features(z)
        parent = load_refinement(model.spec, "motifs", ASSETS)(raw)
        saved = torch.load(
            ASSETS / "degree-1500.pt", map_location="cpu", weights_only=True
        )
        net = DegreePresence(saved["features"])
        net.load_state_dict(saved["state"])
        cal = SizeCalibratedPresence(*saved["calibration"])
        expected = net.decode(parent, h.atom_hidden, cal)
        actual = decoder(z)
        torch.testing.assert_close(actual.bonds, expected.bonds, rtol=0, atol=0)
    actual = decoder(z)
    (g,) = torch.autograd.grad(actual.bonds.square().mean(), z)
    assert g.isfinite().all() and g.norm() > 0


def test_slot_cycle_gate_remains_symmetric_and_differentiable():
    from types import SimpleNamespace

    from latentmol.models.slot_latent import (
        AugmentedGraphDecoder,
        SharedGraphDecoder,
        SlotLatent,
    )

    spec = SimpleNamespace(
        max_nodes=5,
        atomic_numbers=(0, 6, 8),
        formal_charges=(0, 1),
        bond_names=("none", "single", "double"),
    )
    slot = SlotLatent(spec, width=3, hidden=12)

    def base(z):
        return DecoderOutput(
            z[:, None, :3].expand(-1, 5, -1),
            z[:, None, :2].expand(-1, 5, -1),
            z[:, None, None, :3].expand(-1, 5, 5, -1),
        )

    decoder = AugmentedGraphDecoder(
        base,
        slot,
        global_width=3,
        midpoint=3.0,
        cycle_threshold=1.0,
        cycle_width=0.5,
    )
    z = torch.randn(4, decoder.latent_dim, requires_grad=True)
    output = decoder(z)
    assert torch.equal(output.bonds, output.bonds.transpose(1, 2))
    (gradient,) = torch.autograd.grad(output.bonds[..., 1].square().mean(), z)
    assert gradient.isfinite().all()
    assert gradient[:, :3].norm() > 0
    assert gradient[:, 3:].norm() > 0

    shared = SharedGraphDecoder(base, slot, global_width=16, cycle_threshold=1.0)
    atoms = torch.ones(4, 5, dtype=torch.long)
    graph = HardGraphBatch(
        atoms, torch.zeros_like(atoms), torch.zeros(4, 5, 5, dtype=torch.long)
    )
    code, logvar = shared.encode(graph)
    assert code.shape == logvar.shape == (4, 16)
    assert code[:, -1].eq(0).all()
    shared_out = shared(code)
    assert shared_out.atoms.shape == (4, 5, 3)
    assert torch.equal(shared_out.bonds, shared_out.bonds.transpose(1, 2))

    relative = SlotLatent(spec, width=3, hidden=12, relative=True)
    edges = torch.arange(5 * 5 * 3).reshape(1, 5, 5, 3)
    centered = relative.reindex(edges, relative.absolute_indices)
    assert torch.equal(relative.reindex(centered, relative.relative_indices), edges)
    assert torch.equal(centered[0, 3, 1], edges[0, 3, 4])

    protected = AugmentedGraphDecoder(base, slot, off_support_residual=0.5)
    frozen = torch.tensor([[0.5, 0.4, -0.5], [1.01, 1.0, -0.1]])
    adjustment = torch.tensor([[-2.0, 3.0, 7.0], [-4.0, 10.0, 0.7]], requires_grad=True)
    shift = protected.blend(frozen, adjustment, torch.zeros(2, 1))
    assert torch.equal(frozen.argmax(-1), shift.argmax(-1))
    assert (shift - frozen).abs().max() > 0
    (grad,) = torch.autograd.grad(shift[:, 0].sum(), adjustment)
    assert grad.isfinite().all() and grad.norm() > 0
