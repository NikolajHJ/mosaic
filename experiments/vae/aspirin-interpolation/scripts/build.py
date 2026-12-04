"""Render four linear paths between saved VAE centers."""
import argparse
import base64
import gzip
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
import torch

ASPIRIN = Path("results/vae/aspirin-latent-directions/20261126T102640Z-aspirin-vae-01/samples")
AROMATIC = Path("results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01")
TARGETS = ("Ibuprofen", "Doxylamine", "Indomethacin", "Fenofibrate")


def read_center(directory):
    with np.load(directory / "latent_samples.npz", allow_pickle=False) as data:
        return torch.from_numpy(data["center"])


def render_viewer(legacy, css, payload):
    html = (legacy / "latent-viewer.html").read_text(encoding="utf-8")
    html = html.replace("Aspirin latent directions", "Aspirin VAE interpolations")
    html = html.replace('for="direction">Direction', 'for="direction">Molecule pair')
    html = html.replace('for="distance">L2 distance', 'for="distance">Interpolation position')
    html = html.replace('max="16" step="0.25"', 'max="0" step="1"')
    js = (legacy / "latent-viewer.js").read_text(encoding="utf-8")
    edits = {
        "state.ray = index;": """state.ray = index;
      state.index = Math.round(ray.segments * state.fraction);
      $('distance').max = ray.segments;""",
        "db.directions.forEach((_,i) => option($('direction'),i,'Direction '+(i+1)));":
            "db.directions.forEach((ray,i) => option($('direction'),i,ray.label));",
        "const px = d => 50 + d/16*570;":
            "const px = d => 50 + d/(db.directions[state.ray].length || 1)*570;",
        "for (const d of [0,4,8,12,16])":
            "for (const d of [0,.25,.5,.75,1].map(t=>t*db.directions[state.ray].length))",
        "'text-anchor':'middle'},d));": "'text-anchor':'middle'},d.toFixed(2)));",
        "state.index = Math.min(64,Math.max(0,index));": """const segments = db.directions[state.ray].segments;
  state.index = Math.min(segments,Math.max(0,index));
  state.fraction = state.index / segments;""",
        "$('distance').value = distance;": "$('distance').value = state.index;",
        "'d = '+distance.toFixed(2);":
            "(100 * f.fraction).toFixed(1)+'% · L2 '+distance.toFixed(2)+"
            "' / '+db.directions[state.ray].length.toFixed(2);",
        "state.index === 64": "state.index === db.directions[state.ray].segments",
        "Math.round(Number(e.target.value)*4)": "Number(e.target.value)",
        "changeDirection(0);": "state.fraction = 0;\nchangeDirection(0);",
    }
    for old, new in edits.items():
        if js.count(old) != 1:
            raise ValueError(f"Viewer source has changed around {old!r}")
        js = js.replace(old, new)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (html.replace("/* MOSAIC STYLE */", css)
                .replace("/* VIEWER SCRIPT */", js)
                .replace("__RESULT_PAYLOAD__", data))



@torch.inference_mode()
def build(args):
    legacy = args.source / "experiments/vae/aspirin-latent-directions"
    sys.path.insert(0, str(legacy / "scripts"))
    from build_latent_viewer import coordinates
    from sample_latent import decoder_logits, graph_from_classes, load_provider

    vae = load_provider(args.source / "models/dbmol-vae/epoch45-runtime.pt")
    pairs = np.triu_indices(vae.capacity, 1)
    none = vae.bonds.index("NONE")
    start = read_center(args.checkout / ASPIRIN)
    symbols = [Chem.GetPeriodicTable().GetElementSymbol(a) if a else "Absent" for a in vae.atoms]
    paths = []

    for target in TARGETS:
        end = read_center(args.checkout / AROMATIC / target.lower() / "samples")
        length = torch.linalg.vector_norm(end - start).item()
        segments = min(51, max(1, math.ceil(length / 5)))
        fractions = np.linspace(0, 1, segments + 1)
        frames, probabilities, previous = [], [], None
        for fraction in fractions.tolist():
            latent = end if fraction == 1 else torch.lerp(start, end, fraction)
            atom_logits, bond_logits = decoder_logits(vae, latent.unsqueeze(0), pairs)
            atoms, bonds = atom_logits.argmax(-1).numpy(), bond_logits.argmax(-1).numpy()
            raw = graph_from_classes(vae, atoms, bonds, pairs)
            graph = Chem.Mol(raw)
            status = Chem.SanitizeMol(graph, catchErrors=True)
            valid = bool(graph.GetNumAtoms()) and status == Chem.SanitizeFlags.SANITIZE_NONE
            xy, previous, layout = coordinates(raw, previous, np.flatnonzero(atoms))
            frames.append({
                "fraction": fraction, "distance": fraction * length,
                "atoms": atoms.tolist(), "xy": xy, "layout": layout,
                "bonds": [[int(a), int(b), int(label)]
                          for a, b, label in zip(*pairs, bonds, strict=True)
                          if atoms[a] and atoms[b] and label != none],
                "heavy_atoms": graph.GetNumAtoms(),
                "fragments": len(Chem.GetMolFrags(raw, sanitizeFrags=False)),
                "sanitized": valid, "smiles": Chem.MolToSmiles(graph, isomericSmiles=False) if valid else None,
                "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(graph) if valid else None,
                "error": None if valid else str(status) if atoms.any() else "No occupied slots",
            })
            probabilities.append(np.concatenate((atom_logits.softmax(-1).numpy().ravel(),
                                                 bond_logits.softmax(-1).numpy().ravel())))
        np.savez_compressed(args.output / f"{target.lower()}.npz", probabilities=probabilities,
                            fractions=fractions, distances=fractions * length,
                            elements=symbols, bond_types=vae.bonds, slots=vae.capacity)
        packed = gzip.compress(np.asarray(probabilities, dtype="<f4").tobytes(), compresslevel=4)
        paths.append(dict(label=f"Aspirin → {target}", length=length, segments=segments,
                          frames=frames, packed=base64.b64encode(packed).decode("ascii")))

    css = (args.source / "visualizations/assets/style.css").read_text(encoding="utf-8")
    page = render_viewer(legacy / "templates", css,
                         dict(directions=paths, elements=symbols, slots=vae.capacity, bond_types=vae.bonds))
    temporary = args.output / "index.html.tmp"
    temporary.write_text(page, encoding="utf-8")
    temporary.replace(args.output / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "source", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Run on an allocated DTU HPC CPU slot")
    RDLogger.DisableLog("rdApp.error")
    build(parser.parse_args())

