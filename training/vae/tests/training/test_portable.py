import json
import random
from dataclasses import asdict
from typing import ClassVar

import pytest
import torch
from experiments.vae import portable
from experiments.vae.validation_bundle import (
    DATASET,
    FRESH,
    SCREEN,
    ValidationBundle,
    pack,
)
from latentmol.models import GraphAutoencoder, ModelConfig
from latentmol.representation import GraphSpec
from latentmol.training.occupancy_monitor import OccupancyMonitor


class Validation:
    split = "val"
    spec = GraphSpec(max_nodes=2)
    manifest: ClassVar = {
        "dataset_sha256": DATASET,
        "provenance": {
            "source_counts": {"val": 10},
            "added_holdouts_per_split": 3000,
            "added_holdout_source": "pubchem",
        },
    }
    smiles: ClassVar = {i: "CC" for i in range(10, 3010)}

    def __getitem__(self, row):
        return {
            "atoms": torch.tensor([1, 1]),
            "charges": torch.tensor([2, 2]),
            "bonds": torch.tensor([[0, 1], [1, 0]]),
        }


def fixture_model():
    return GraphAutoencoder(Validation.spec, ModelConfig(hidden=16, latent=4, layers=1))


@pytest.mark.parametrize("suffix", [".pt", ".pt.gz"])
def test_bundle_panels(tmp_path, suffix):
    path = tmp_path / ("validation" + suffix)
    val = Validation()
    pack(val, path)
    with pytest.raises(ValueError, match="schema"):
        ValidationBundle(path, GraphSpec())
    bundle = ValidationBundle(path, val.spec)
    model = fixture_model()
    expected = set()
    for seed in (SCREEN, FRESH):
        rows = random.Random(seed).sample(range(10, 3010), 2048)
        expected.update(rows)
        folder = tmp_path / str(seed)
        folder.mkdir()
        policy = {
            "seed": seed,
            "batch_size": 16,
            "validation_points": 2048,
            "interval_updates": 1,
            "early_updates": [],
            "prior_points": 16,
        }
        monitor = OccupancyMonitor(policy, bundle, model, folder, 0)
        assert monitor.rows == rows
        for key, tensor in val[rows[0]].items():
            torch.testing.assert_close(bundle[rows[0]][key], tensor)
    assert set(bundle.smiles) == expected


def test_portable_inference_and_head_identity(tmp_path, monkeypatch, capsys):
    model = fixture_model()
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "format_version": 1,
            "model_state": model.state_dict(),
            "graph_spec": model.spec.to_dict(),
            "model_config": asdict(model.config),
        },
        path,
    )
    args = ["infer", "--checkpoint", str(path), "--head-dir", str(tmp_path), "--count", "3"]
    with pytest.raises(ValueError, match="pinned"):
        portable.main(args)
    digest = portable.file_sha256(path)
    monkeypatch.setitem(portable.PARENTS, "control", digest)
    portable.main(args)
    base = json.loads(capsys.readouterr().out)
    assert base["attempts"] == len(base["draws"]) == 3
    payload = {
        "parent": digest,
        "step": 3000,
        "passes": 1,
        "state": portable.LineBondHead(model.spec).state_dict(),
    }
    torch.save(payload, tmp_path / "one-3000.pt")
    portable.main([*args, "--head", "one"])
    assert json.loads(capsys.readouterr().out)["draws"] == base["draws"]
    torch.save(payload, tmp_path / "two-3000.pt")
    with pytest.raises(ValueError, match="two final head"):
        portable.main([*args, "--head", "two"])
