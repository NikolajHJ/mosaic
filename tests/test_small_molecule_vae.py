"""Run the YAML optimizer with CPU graph derivatives and a swappable VAE archive."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import yaml

from mosaic.small_molecule import generate_molecule
from mosaic.small_molecule.core.boltz2 import setup


class SmallVAE(torch.nn.Module):
    """Three distinct latent coordinates, four slots, deliberately shuffled element vocabulary."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(44)
        self.register_buffer("atom_w", torch.randn(3, 4, 7, generator=generator))
        pair_w = torch.randn(3, 4, 4, 5, generator=generator)
        self.register_buffer("pair_w", (pair_w + pair_w.transpose(1, 2)) * 0.5)

    @torch.jit.export
    def encode(self, atoms, charges, bonds):
        return torch.zeros((1, 3), dtype=torch.float32)

    @torch.jit.export
    def decode(self, z):
        return torch.einsum("bd,dnc->bnc", z, self.atom_w), torch.einsum("bd,dijc->bijc", z, self.pair_w)


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "alternate.pt"
    meta = {
        "format": "mosaic-graph-vae-v1", "latent_dim": 3, "max_nodes": 4,
        "atomic_numbers": [0, 17, 9, 16, 8, 7, 6], "formal_charges": [0],
        "bond_names": ["NONE", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"],
    }
    torch.jit.save(torch.jit.script(SmallVAE()), path, _extra_files={"vae.json": json.dumps(meta)})
    return path


@pytest.fixture
def run_yaml(tmp_path, monkeypatch):
    """Replace only the native scorer service. Exercise the real YAML dispatch, loss VJP and files."""
    monkeypatch.setenv("LSB_JOBID", "cpu-test")

    @contextmanager
    def open_toy(general, general_path, target, output, n_atoms):
        def loss(graph, *, key):
            weights = jnp.arange(1, n_atoms + 1)
            return (graph.X[:, 2] * weights).sum() + (graph.E_upper[:, 1] * weights[::-1]).sum(), {}
        yield loss, {"model": "cpu-test"}, {"n_atoms": n_atoms}

    monkeypatch.setattr(setup, "open_affinity", open_toy)

    def run(name, general_overrides=None, stage_overrides=None):
        general_path = tmp_path / f"{name}-general.yaml"
        stage_path = tmp_path / f"{name}-stage.yaml"
        general = {
            "model": "boltz2", "protein": {"structure": str(Path(__file__).resolve().parents[1] / "IL7RA.cif"), "chain": "A"},
            "n_atoms": 3, "epochs": 1, "seed": 37, "learning_rate": 0.12,
            "output_dir": name, "initialization": {"random": {"expected_degree": 1.0}},
        }
        general.update(general_overrides or {})
        stage = {"stage": "stage1", "readout_every": 1} | (stage_overrides or {})
        general_path.write_text(yaml.safe_dump(general), encoding="utf-8")
        stage_path.write_text(yaml.safe_dump(stage), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["generate_molecule", "--general-config", str(general_path),
                                         "--stage-config", str(stage_path)])
        generate_molecule.main()
        return tmp_path / name

    return run


def saved(folder):
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as data:
        return dict(data)


def test_hessian_yaml_and_trace(run_yaml, archive):
    config = {"use_vae": True, "vae": {"checkpoint": archive.name, "optimizer": "hessian", "rank": 2},
              "initialization": {"smiles": "OCC"}, "learning_rate": 100, "epochs": 2}
    folder = run_yaml("newton", config)
    record = json.loads((folder / "manifest.json").read_bytes())["optimizer"]
    assert record["rank"] == 2 and record["backtracking"]
    assert record["gradient_clip"] == 1 and record["step_clip"] == 0.5
    trace = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    assert trace[-1]["loss"] < trace[0]["loss"]
    for row in trace[1:]:
        step = row["previous_latent_update"]
        assert step["probes"] == 4 and step["step_norm"] <= 0.500001
        assert step["step_clipped"]


def test_rejected_steps_preserve_latent_and_resume_radius(archive, tmp_path):
    from types import SimpleNamespace

    from mosaic.small_molecule.VAE.optimization import LatentOptimization

    config = {"learning_rate": 60, "vae": {"checkpoint": archive.name, "optimizer": "hessian",
                                           "gradient_clip": 0.001}}
    path = tmp_path / "general.yaml"
    session = LatentOptimization.create(config, path, 3, smiles="CCO")
    start = session.z.detach().clone()

    def flat(graph):
        # Supply a nonzero derivative but no realized improvement on any trial.
        return SimpleNamespace(graph=graph, value=1., gradients=SimpleNamespace(
            X=jnp.ones_like(graph.X).at[:, 1].set(0), E_upper=jnp.zeros_like(graph.E_upper)))

    for _ in range(2):
        session.step(flat(session.graph()), flat)
        assert torch.equal(start, session.z)
        assert session.last_update["gradient_clipped"]
        assert session.last_update["trials"] == 9 and not session.last_update["accepted"]
    np.savez(tmp_path / "checkpoint.npz", X=session.graph().X, E_upper=session.graph().E_upper, **session.arrays())
    restored = LatentOptimization.create(config, path, 3, saved=saved(tmp_path))
    assert restored.radius == 0.5 / 16

    calls = 0

    def accept_half(graph):
        nonlocal calls
        calls += 1
        result = flat(graph)
        # Six probes for rank 3, then a rejected full step and an accepted half step.
        result.value = 0.9 if calls == 8 else 1.
        return result

    restored.step(flat(restored.graph()), accept_half)
    assert restored.last_update["scale"] == 0.5 and calls == 8
    assert restored.radius == 0.5 / 8


def test_newton_settings_and_validation():
    from mosaic.small_molecule.VAE.optimization import UpdateSettings

    assert UpdateSettings.parse({}, 256) == UpdateSettings()
    assert UpdateSettings.parse({"optimizer": "hessian"}, 256).rank == 16
    assert UpdateSettings.parse({"optimizer": "hessian"}, 3).rank == 3
    manual = {"optimizer": "hessian", "backtracking": False, "gradient_clip": None, "step_clip": None}
    assert UpdateSettings.parse(manual, 3) == UpdateSettings("hessian", 3)
    for option in ({"rank": True}, {"rank": 0}, {"rank": 4}, {"optimizer": "adam"},
                   {"gradient_clip": -1}, {"backtracking": "false"}, {"step_clip": float("inf")}):
        with pytest.raises(ValueError):
            UpdateSettings.parse({"optimizer": "hessian", **option}, 3)


@pytest.mark.parametrize("rank", [1, 5, 16, 19])
def test_projected_newton_on_indefinite_quadratic(rank):
    from mosaic.small_molecule.VAE.newton import newton_direction

    z = np.zeros(19, dtype=np.float32)
    diagonal = np.linspace(-2, 4, len(z))
    gradient = np.ones(len(z))
    probes = []

    def evaluate(x):
        probes.append(x)
        return gradient + diagonal * x

    step, info = newton_direction(z, gradient, rank, evaluate)
    assert info["rank"] == rank and len(probes) == 2 * rank
    assert gradient @ step < 0
    if rank == len(z):
        np.testing.assert_allclose(step, -gradient/(diagonal+2.5), rtol=1e-6)


def test_yaml_swap_and_both_cotangents_reach_the_same_latent(run_yaml, archive):
    config = {"use_vae": True, "vae": {"checkpoint": archive.name, "temperature": 0.8},
              "initialization": {"smiles": "OCC"}}
    final = saved(run_yaml("one", config))
    # Encoder input is canonical CCO. Mosaic sees original OCC slot order.
    slots = np.array([2, 1, 0])
    np.testing.assert_array_equal(final["vae_slots"], slots)
    z = torch.zeros((1, 3), requires_grad=True)
    atom, bond = SmallVAE().decode(z)
    # Independently put the checkpoint's channels in Mosaic's C,N,O,S,F,Cl order.
    x = (atom[0, slots][:, [6, 5, 4, 3, 2, 1]] / 0.8).softmax(-1)
    i, j = np.triu_indices(len(slots), 1)
    e = (bond[0, slots[i], slots[j]] / 0.8).softmax(-1)
    w = torch.arange(1, 4)
    atom_grad, = torch.autograd.grad((w * x[:, 2]).sum(), z, retain_graph=True)
    bond_grad, = torch.autograd.grad((w.flip([0]) * e[:, 1]).sum(), z)
    assert atom_grad.norm() > 0 and bond_grad.norm() > 0
    np.testing.assert_allclose(final["vae_z"], (-0.12 * (atom_grad + bond_grad)).numpy(), atol=2e-6)
    rows = [json.loads(s) for s in (archive.parent / "one/trace.jsonl").read_text().splitlines()]
    assert rows[1]["loss"] < rows[0]["loss"]


def test_resume_restores_latent_and_refuses_incompatible_checkpoint(run_yaml, archive):
    config = {"use_vae": True, "vae": {"checkpoint": archive.name}}
    first = run_yaml("first", config)
    resumed_config = config | {"initialization": {"checkpoint": str(first / "checkpoint.npz")}}
    resumed = saved(run_yaml("resumed", resumed_config))
    full = saved(run_yaml("full", config | {"epochs": 2}))
    for field in ("vae_z", "vae_slots", "X", "E_upper"):
        np.testing.assert_allclose(resumed[field], full[field], atol=1e-6)
    with pytest.raises(ValueError, match="different VAE"):
        run_yaml("wrong-temperature", resumed_config | {"vae": {"checkpoint": archive.name, "temperature": 0.7}})

    direct = run_yaml("direct", {"use_vae": False})
    assert json.loads((direct / "manifest.json").read_text())["optimizer"]["name"] == "projected_gradient"
    assert "vae_z" not in saved(direct)
    with pytest.raises(ValueError, match="latent checkpoint"):
        run_yaml("direct-to-vae", config | {"initialization": {"checkpoint": str(direct / "checkpoint.npz")}})


def test_default_epoch45_runs_through_stage_alias(run_yaml):
    run = run_yaml("bundled", {"initialization": {"smiles": "CCO"}}, {"stage": "vae"})
    arrays = saved(run)
    assert arrays["vae_z"].shape == (1, 256)
    assert np.isfinite(arrays["vae_z"]).all()
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["optimizer"]["name"] == "latent_gradient" and manifest["updates_performed"] == 1
    with np.load(run / "trajectory.npz", allow_pickle=False) as trajectory:
        assert trajectory["X"].shape == (2, 3, 6)
        assert trajectory["E_upper"].shape == (2, 3, 5)
        np.testing.assert_allclose(trajectory["E_upper"].sum(-1), 1.0, atol=2e-6)


def test_stage2_cannot_silently_overwrite_the_decoded_graph(run_yaml, archive):
    with pytest.raises(ValueError, match="post-step"):
        run_yaml("operator", {"use_vae": True, "vae": {"checkpoint": archive.name}},
                 {"stage": "stage2", "operators": {"mode": "valence"}})


def test_runner_vae_switch_in_stage_yaml(run_yaml, archive):
    stage = {"stage": "stage2", "use_vae": True, "operators": {"mode": "none"},
             "vae": {"checkpoint": archive.name}}
    run = run_yaml("stage-switch", {}, stage)
    assert saved(run)["vae_z"].shape == (1, 3)
    with pytest.raises(ValueError, match="Conflicting use_vae"):
        run_yaml("conflicting-switch", {"use_vae": False}, stage)


@pytest.mark.parametrize("mode", ["threshold", "add_remove"])
def test_hessian_resizes_stage1_and_reloads_checkpoint(run_yaml, archive, monkeypatch, mode):
    from types import SimpleNamespace

    import jax

    from mosaic.small_molecule.VAE.optimization import LatentOptimization
    from mosaic.small_molecule.core import features, protenix

    prepared_counts = []

    def prepare(smiles, **_):
        count = len(smiles)
        prepared_counts.append(count)
        return SimpleNamespace(identities={"n_atoms": count}), None

    class ToyScorer:
        identities = {"model": "toy"}

        def build_loss(self, *, context, loss):
            count = context.identities["n_atoms"]

            def score(graph, *, key):
                assert graph.n_atoms == count
                return 0.1 * graph.X[:, 2].mean() - count, {}

            return score

    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu")])
    monkeypatch.setattr(features, "prepare_context", prepare)
    monkeypatch.setattr(protenix.FrozenProtenixTiny, "load", lambda **_: ToyScorer())
    monkeypatch.setattr(protenix, "ligand_pae_gate_prerequisites", lambda _: {})
    options = {
        "checkpoint": archive.name, "optimizer": "hessian", "rank": 2,
    }
    size_options = {"mode": mode, "size_penalty_weight": 0.01}
    if mode == "threshold":
        size_options["absent_threshold"] = 0.99
    folder = run_yaml(
        mode,
        {"model": "protenix-tiny", "initialization": {"smiles": "CCO"}},
        {"use_vae": True, "vae": options, "vae_size": size_options},
    )
    trace = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    assert [row["n_atoms"] for row in trace] == [3, 4]
    update = trace[-1]["previous_latent_update"]
    assert update["probes"] == 4 and update["accepted"]
    assert trace[-1]["loss"] < trace[0]["loss"]
    assert prepared_counts == ([3, 4] if mode == "threshold" else [3, 4, 2])

    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        np.testing.assert_array_equal(trajectory["atom_offsets"], [0, 3, 7])
        np.testing.assert_array_equal(trajectory["bond_offsets"], [0, 3, 9])

    checkpoint = saved(folder)
    checkpoint.pop("vae_update")
    session = LatentOptimization.create(
        {"vae": options, "learning_rate": 0.12}, archive.parent / "general.yaml", 3,
        saved=checkpoint, size_options=size_options,
    )
    assert session.graph().n_atoms == 4


def test_variable_backtracking_rejects_worse_resized_graph(archive):
    import jax

    from mosaic.small_molecule.VAE.optimization import LatentOptimization
    from mosaic.small_molecule.core.optimizers import evaluate_graph

    config = {"learning_rate": 1.0, "vae": {"checkpoint": str(archive), "optimizer": "hessian", "rank": 2}}
    session = LatentOptimization.create(
        config, archive.parent / "general.yaml", 3, smiles="CCO",
        size_options={"mode": "threshold", "absent_threshold": 0.99},
    )
    start_z = session.z.detach().clone()
    start_slots = session.slots.clone()

    def loss(graph, *, key):
        return graph.X[:, 2].mean(), {}

    key = jax.random.key(0)
    center = evaluate_graph(loss, session.graph(), key)

    def evaluate(graph):
        assert graph.n_atoms == 3
        return evaluate_graph(loss, graph, key)

    def score(graph):
        assert graph.n_atoms == 4
        return 2.0

    session.step(center, evaluate, score=score)
    assert session.last_update["trials"] == 9
    assert not session.last_update["accepted"]
    assert "resize" not in session.last_update
    assert torch.equal(session.z, start_z)
    assert torch.equal(session.slots, start_slots)
