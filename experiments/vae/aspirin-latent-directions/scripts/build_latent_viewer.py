"""Build the portable aspirin viewer from the saved center and directions."""

import argparse
import base64
import gzip
from html import escape
import json
import os
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor, rdFingerprintGenerator
import torch

from sample_latent import decoder_logits, graph_from_classes, load_provider, measure, write_json

ROOT = Path(__file__).resolve().parents[4]
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


def coordinates(graph, previous, occupied):
    if not occupied.size:
        return [], None, "No occupied slots"
    try:
        rdDepictor.Compute2DCoords(graph)
        xy = graph.GetConformer().GetPositions()[:, :2]
        layout = "RDKit 2D coordinates"
    except (ValueError, RuntimeError):
        angle = np.arange(len(occupied)) * 2 * np.pi / len(occupied)
        xy = np.column_stack((np.cos(angle), np.sin(angle)))
        layout = "Circular slot layout"
    xy = xy - xy.mean(axis=0)
    if previous:
        old_slots, old_xy = previous
        _, current_ids, old_ids = np.intersect1d(occupied, old_slots, return_indices=True)
        if len(current_ids) >= 2:
            a, b = xy[current_ids], old_xy[old_ids]
            u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            xy = xy @ (u @ vt)
    return xy.round(5).tolist(), (occupied, xy), layout


@torch.inference_mode()
def build(args):
    with np.load(args.parent / "latent_samples.npz", allow_pickle=False) as data:
        center = torch.from_numpy(data["center"])
        directions = torch.from_numpy(data["directions"])
        anchors = data["z"]
        original_atoms = data["atom_classes"]
        original_bonds = data["upper_bond_classes"]
    summary = json.loads((args.parent / "summary.json").read_text())
    config = json.loads((args.parent / "config.json").read_text())
    vae = load_provider(ROOT / "models/dbmol-vae/epoch45-runtime.pt")
    if summary["model"] != vae.identity:
        raise ValueError("Viewer checkpoint differs from the original run")
    reference = Chem.MolFromSmiles(summary["reference_smiles"])
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    reference_fp = fp.GetFingerprint(reference)
    pairs = np.triu_indices(vae.capacity, 1)
    distances = np.arange(65) / 4.0
    sparse = {float(d): i for i, d in enumerate(config["distances"])}
    frames_by_ray, all_x, all_e = [], [], []
    anchor_checks = 0

    def frame(latent, distance, index, previous):
        nonlocal anchor_checks
        atom_logits, bond_logits = decoder_logits(vae, latent.unsqueeze(0), pairs)
        atom_classes = atom_logits.argmax(-1).numpy()
        bond_classes = bond_logits.argmax(-1).numpy()
        if index is not None:
            np.testing.assert_array_equal(latent.numpy(), anchors[index])
            np.testing.assert_array_equal(atom_classes, original_atoms[index])
            np.testing.assert_array_equal(bond_classes, original_bonds[index])
            anchor_checks += 1
        graph = graph_from_classes(vae, atom_classes, bond_classes, pairs)
        readout, _ = measure(Chem.Mol(graph), summary["reference_smiles"], fp, reference_fp,
                             match_key="exact_reference" if "reference_name" in config else "exact_aspirin")
        occupied = np.flatnonzero(atom_classes)
        xy, previous, layout = coordinates(graph, previous, occupied)
        bonds = [
            [int(a), int(b), int(label)]
            for a, b, label in zip(*pairs, bond_classes, strict=True)
            if atom_classes[a] and atom_classes[b] and label != vae.bonds.index("NONE")
        ]
        payload = dict(distance=distance, atoms=atom_classes.tolist(), bonds=bonds, xy=xy,
                       layout=layout, **readout)
        x, e = atom_logits.softmax(-1).numpy(), bond_logits.softmax(-1).numpy()
        np.testing.assert_allclose(x.sum(-1), 1, atol=1e-6)
        np.testing.assert_allclose(e.sum(-1), 1, atol=1e-6)
        return payload, x, e, previous

    start, x0, e0, start_layout = frame(center, 0, 0, None)
    for i, direction in enumerate(directions):
        previous = start_layout
        frames, x_rows, e_rows = [start], [x0], [e0]
        for distance in distances[1:].tolist():
            index = 1 + i * len(sparse) + sparse[distance] if distance in sparse else None
            payload, x, e, previous = frame(center + distance * direction, distance, index, previous)
            frames.append(payload)
            x_rows.append(x)
            e_rows.append(e)
        x, e = np.stack(x_rows), np.stack(e_rows)
        matrix = np.concatenate((x.reshape(len(distances), -1), e.reshape(len(distances), -1)), axis=1)
        packed = base64.b64encode(gzip.compress(matrix.astype("<f4").tobytes(), compresslevel=4)).decode("ascii")
        frames_by_ray.append(dict(frames=frames, packed=packed))
        all_x.append(x)
        all_e.append(e)
        print(f"Built direction {i+1} with {len(frames)} slider positions", flush=True)

    assert len(directions) == 10 and anchor_checks == len(anchors) == 81
    args.output.mkdir(parents=True, exist_ok=False)
    symbols = [Chem.GetPeriodicTable().GetElementSymbol(a) if a else "Absent" for a in vae.atoms]
    payload = dict(directions=frames_by_ray, elements=symbols, bond_types=vae.bonds, slots=vae.capacity)
    template = (TEMPLATES / "latent-viewer.html").read_text(encoding="utf-8").replace(
        "Aspirin latent directions", escape(summary.get("reference_name", "Aspirin")) + " latent directions"
    )
    css = (ROOT / "visualizations/assets/style.css").read_text(encoding="utf-8")
    js = (TEMPLATES / "latent-viewer.js").read_text(encoding="utf-8")
    html = template.replace("/* MOSAIC STYLE */", css).replace("/* VIEWER SCRIPT */", js)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = html.replace("__RESULT_PAYLOAD__", data)
    (args.output / "index.html").write_text(html, encoding="utf-8")
    np.savez_compressed(args.output / "probabilities.npz", X=all_x, E_upper=all_e,
                        distances=distances, elements=symbols, bond_types=vae.bonds)
    write_json(args.output / "viewer-summary.json", {
        "directions": len(directions), "positions_per_direction": len(distances),
        "unique_decodes": 1 + len(directions) * (len(distances) - 1),
        "original_argmax_matches": anchor_checks, "checkpoint": vae.identity,
        "atom_shape": list(np.shape(all_x)), "bond_shape": list(np.shape(all_e)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Run on an allocated DTU HPC CPU slot")
    RDLogger.DisableLog("rdApp.error")
    build(args)
