import torch
from latentmol.models.loop_attention import LoopAttention, loop_kernel
from latentmol.representation import DecoderOutput, GraphSpec


def test_flow_kernel_matches_explicit_edge_covariance():
    n = 6
    eye = torch.eye(n, dtype=torch.float64)
    i, j = torch.triu_indices(n, n, 1)
    w = torch.rand(n, n, dtype=torch.float64)
    w = (w + w.T) * (1 - eye) / 2
    b = eye[i] - eye[j]
    g = torch.diag(w[i, j])
    cov = g - g @ b @ torch.linalg.solve(b.T @ g @ b + 1e-5 * eye, b.T @ g)
    torch.testing.assert_close(loop_kernel(w[None], i, j)[0], cov.square() @ b.abs())


def test_portable_motif_schedule_matches_research_forward():
    """Check the public loader against the independently assembled GPU-study route."""
    from types import SimpleNamespace

    import pytest
    from experiments.vae.portable import ASSETS, load_control
    from experiments.vae.research_refine import build
    from latentmol.models.confirmed_tail import load_refinement

    if not (ASSETS / "checkpoint.pt").is_file():
        pytest.skip("Requires the group inference bundle")
    model = load_control(ASSETS / "checkpoint.pt", "cpu")
    args = SimpleNamespace(
        loop=ASSETS / "loop-2500.pt",
        amide=ASSETS / "amide-2500.pt",
        selective=ASSETS / "topology-2500.pt",
        topology=None,
        special=None,
        loop_offset=4.0,
        amide_offset=4.4,
    )
    blocks, _ = build(model.spec, args)
    aaa = load_refinement(model.spec, "competition", ASSETS)
    motifs = load_refinement(model.spec, "motifs", ASSETS)
    with torch.no_grad():
        z = torch.randn(
            2, model.config.latent, generator=torch.Generator().manual_seed(42)
        )
        raw = model.decode(z)
        y = aaa.layers["a"](blocks["parallel"](aaa(raw)))
        y = blocks["selective"](blocks["selective"](y))
        assert torch.equal(y.bonds, motifs(raw).bonds)


def test_weak_bond_straddling_components_receives_no_budget():
    from latentmol.models.selective_topology import SelectiveTopology, backup_strength

    spec = GraphSpec(max_nodes=7)
    a = torch.zeros(4, 7, 10)
    a[:, :, 1] = 1
    b = torch.zeros(4, 7, 7, 5)
    b[:, :, :, 0] = 1
    for seq in (torch.arange(3), torch.arange(3, 7)):
        b[:, seq, seq.roll(1), 1] = 2
        b[:, seq.roll(1), seq, 1] = 2
    b[:, 2, 3, 1] = b[:, 3, 2, 1] = torch.tensor([1.000001, 1.005, 1.02, 2.0])
    raw = DecoderOutput(a, torch.zeros(4, 7, 5), b)
    alt = backup_strength(raw)
    assert not alt[:, 2, 3].any()
    assert (alt[:, 0, 1] > 0.3).all()
    layer = SelectiveTopology(spec)
    with torch.no_grad():
        layer.pred[-1].weight.normal_(std=10)
        layer.pred[-1].bias[0] = 100
    y = layer(raw)
    assert torch.equal(y.bonds[:, 2, 3], raw.bonds[:, 2, 3])
    assert ((y.bonds.argmax(-1) != raw.bonds.argmax(-1)).sum((1, 2)) <= 2).all()


def test_cycle_shares_messages_but_branch_does_not():
    w = torch.zeros(1, 7, 7)
    seq = torch.arange(6)
    w[0, seq, seq.roll(1)] = 1
    w[0, 5, 6] = 1
    w = w + w.transpose(1, 2)
    i, j = torch.triu_indices(7, 7, 1)
    mass = loop_kernel(w, i, j)[0]
    selected = (w[0, i, j] > 0) & (j < 6)
    torch.testing.assert_close(
        mass[selected, :6],
        torch.full((6, 6), 2 / 36, dtype=torch.float64),
        rtol=0,
        atol=1e-4,
    )
    assert mass[~selected].max() < 1e-7


def test_loop_prediction_is_symmetric_and_differentiable():
    spec = GraphSpec(max_nodes=5)
    x = DecoderOutput(
        torch.randn(2, 5, 10),
        torch.randn(2, 5, 5),
        torch.randn(2, 5, 5, 5, requires_grad=True),
    )
    y = LoopAttention(spec)(x)
    assert torch.equal(y.bonds, y.bonds.transpose(1, 2))
    (g,) = torch.autograd.grad(y.bonds.sum(), x.bonds)
    assert g.isfinite().all() and g.norm() > 0


def test_local_order_target_and_head():
    import numpy as np
    from experiments.vae.research_loops import target
    from latentmol.models.loop_attention import LocalOrderAttention

    s = GraphSpec(max_nodes=3)
    b = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    t = target(np.array([1, 2, 3]), np.array([2, 2, 2]), b, s, kind="amide")
    assert t.sum() == 2 and t[0, 2]
    x = DecoderOutput(
        torch.randn(1, 3, 10), torch.randn(1, 3, 5), torch.randn(1, 3, 3, 5)
    )
    y = LocalOrderAttention(s)(x)
    assert (
        torch.equal(y.bonds, y.bonds.transpose(1, 2)) and torch.isfinite(y.bonds).all()
    )


def test_topology_teacher_keeps_small_normal_ring_and_removes_weak_extra():
    import numpy as np
    from experiments.vae.research_topology import target

    spec = GraphSpec(max_nodes=9)
    c = np.full(9, 2)
    a = np.ones(9, dtype=int)
    b = np.zeros((9, 9), dtype=int)
    for seq in (np.arange(6), np.arange(6, 9)):
        b[seq, np.roll(seq, 1)] = 1
    b[5, 6] = 1
    b += b.T.copy()
    logits = np.zeros((9, 9, 5))
    logits[:, :, 1] = 2 * b
    logits[6, 7, 1] = logits[7, 6, 1] = 1
    y = target(a, c, b, logits, spec)
    expected = b.copy()
    expected[6, 7] = expected[7, 6] = 0
    np.testing.assert_array_equal(y, expected)


def test_explicit_aromatic_teacher_maps_padding():
    import numpy as np
    from experiments.vae.research_labels import normalized
    from experiments.vae.research_loops import target
    from experiments.vae.research_panel import normalizations

    a = np.array([1, 1, 1, 0, 1, 1, 1])
    c = np.full(7, 2)
    b = np.zeros((7, 7), int)
    ix = np.flatnonzero(a)
    b[ix, np.roll(ix, 1)] = 1
    b += b.T.copy()
    assert not normalizations((a, c, b), GraphSpec(max_nodes=7))
    kk = b.copy()
    kk[ix[::2], ix[1::2]] = kk[ix[1::2], ix[::2]] = 2
    assert normalized(a, c, b, GraphSpec(max_nodes=7)) is None
    np.testing.assert_array_equal(normalized(a, c, kk, GraphSpec(max_nodes=7)), 4 * b)
    assert normalizations((a, c, kk), GraphSpec(max_nodes=7)) == {
        "SINGLE->AROMATIC": 3,
        "DOUBLE->AROMATIC": 3,
    }
    np.testing.assert_array_equal(
        target(a, c, b, GraphSpec(max_nodes=7)), b.astype(bool)
    )
