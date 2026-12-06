import pytest
import torch
from latentmol.models import GraphAutoencoder, ModelConfig
from latentmol.models.bond_attention_correction import BondCorrection
from latentmol.models.local_bond_adapter import LocalBondAdapter
from latentmol.representation import GraphSpec


def fixture():
    torch.manual_seed(42)
    spec = GraphSpec(max_nodes=5)
    cfg = ModelConfig(
        hidden=12,
        latent=8,
        global_hidden=12,
        pair_hidden=8,
        layers=1,
        decoder_variant="triangle_refine",
        refinement_rounds=4,
        extra_bond_rounds=3,
        bond_attention_layers=2,
        bond_attention_heads=2,
        bond_attention_head_dim=4,
        coordinated_bonds=True,
    )
    base = GraphAutoencoder(spec, cfg).eval()
    correction = BondCorrection(spec).eval()
    with torch.no_grad():
        group = base.decoder.coordination
        group.transition_updates.fill_(128)
        for layer in group.final_typed:
            layer.atom_gate.fill_(0.3)
            layer.pair_gate.fill_(0.4)
        correction.readout[-1].weight.normal_(std=0.02)
    return base, correction, torch.randn(2, 8)


def identical(x, y):
    for name in ("atoms", "charges", "bonds"):
        torch.testing.assert_close(getattr(x, name), getattr(y, name), rtol=0, atol=0)


@pytest.mark.parametrize("placement", ["split", "late"])
def test_one_decoder_pass_matches_baseline_and_preserves_derivatives(placement):
    base, correction, z = fixture()
    adapter = LocalBondAdapter(base, correction, placement).train()
    assert not base.training and not correction.training and adapter.local.training
    z.requires_grad_()
    original = base.decode(z)
    expected = correction(original)
    assert not torch.equal(original.symmetric_bond_logits, expected.bonds)
    calls = []
    with base.decoder.register_forward_hook(lambda *args: calls.append(True)):
        actual = adapter.decode(z)
    assert len(calls) == 1
    identical(actual, expected)
    (reference,) = torch.autograd.grad(expected.bonds.square().mean(), z)
    actual.bonds.square().mean().backward()
    torch.testing.assert_close(z.grad, reference)
    assert all(
        p.grad is None and not p.requires_grad
        for m in (base, correction)
        for p in m.parameters()
    )
    assert all(
        p.grad is not None and p.grad.isfinite().all()
        for p in adapter.local.parameters()
    )
    assert adapter.local.output.weight.grad.norm() > 0
    optimizer = torch.optim.SGD(adapter.local.parameters(), lr=0.1)
    optimizer.step()
    optimizer.zero_grad()
    shifted = adapter.decode(z.detach())
    shifted.bonds.square().mean().backward()
    assert adapter.local.qkv.weight.grad.norm() > 0
    assert not torch.equal(shifted.bonds, expected.bonds)
    assert torch.equal(shifted.atoms, expected.atoms) == (placement == "late")
    assert torch.equal(shifted.charges, expected.charges) == (placement == "late")
    identical(base.decode(z), original)


def test_incompatible_routes_fail_explicitly():
    base, correction, z = fixture()
    with pytest.raises(ValueError, match="placement"):
        LocalBondAdapter(base, correction, "early")
    model = LocalBondAdapter(base, correction, "split")
    base.decoder.coordination.transition_updates.fill_(64)
    with pytest.raises(ValueError, match="coordination"):
        model.decode(z)
    with pytest.raises(ValueError, match="coordinated"):
        LocalBondAdapter(base, correction, "late")
