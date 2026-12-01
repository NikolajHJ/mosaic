import torch
from dataclasses import replace

from latentmol.models import GraphAutoencoder, ModelConfig
from latentmol.representation import GraphSpec


def test_graft_endpoints_gradient_and_reload():
    spec = GraphSpec(max_nodes=6)
    cfg = ModelConfig(hidden=12, latent=8, global_hidden=12, pair_hidden=8, layers=1,
                      decoder_variant="triangle_refine", refinement_rounds=4, extra_bond_rounds=3,
                      bond_attention_layers=2, bond_attention_heads=2, bond_attention_head_dim=4)
    model = GraphAutoencoder(spec, cfg).eval()
    z = torch.randn(2, 8, requires_grad=True)
    before = model.decode(z)
    model.decoder.enable_coordination()
    after = model.decode(z)
    for k in ("atoms", "charges", "bonds"):
        torch.testing.assert_close(getattr(before, k), getattr(after, k), atol=0, rtol=0)
    for step in (1, 128):
        model.train()
        model.zero_grad(set_to_none=True)
        model.decoder.coordination.transition_updates.fill_(step)
        out = model.decode(z)
        logits = out.symmetric_bond_logits
        torch.testing.assert_close(logits, logits.transpose(1, 2), rtol=0, atol=0)
        (out.atoms.square().mean() + logits.square().mean()).backward()
        assert z.grad.isfinite().all() and z.grad.norm() > 0
        assert all(block.edge_output.weight.grad.norm() > 0 for block in model.decoder.coordination.exchange)
    clone = GraphAutoencoder(spec, replace(cfg, coordinated_bonds=True)).eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(model.eval().decode(z).bonds, clone.decode(z).bonds, rtol=0, atol=0)
