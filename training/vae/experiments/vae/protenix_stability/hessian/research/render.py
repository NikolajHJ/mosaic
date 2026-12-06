"""Build a self-contained, offline research page from the committed readout."""

from pathlib import Path
import json
import sys


def structures(data):
    import base64
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    labels = {m["smiles"] for m in data["panel"]}
    for seed in data["paths"].values():
        for run in seed["arms"].values():
            labels.update(s for s in run["molecules"] if s)
    for row in data["gap"].values():
        labels.update(s for s in row["path"]["molecules"] if s)
    for row in data["anchors"]["rows"]:
        labels.update(s for s in row["molecules"] if s)
    result = {}
    for label in sorted(labels):
        mol = Chem.MolFromSmiles(label)
        if mol is None:
            raise ValueError("Invalid stored structure")
        drawer = rdMolDraw2D.MolDraw2DCairo(520, 280)
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        result[label] = base64.b64encode(drawer.GetDrawingText()).decode()
    return result


def render(readout, output, *, draw=False):
    template = Path(__file__).with_name("report.html.in").read_text(encoding="utf8")
    data = json.loads(readout.read_bytes())
    if draw:
        data["images"] = structures(data)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    assert template.count("__PAYLOAD__") == 1
    output.write_text(template.replace("__PAYLOAD__", payload), encoding="utf8")


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]), draw="--draw" in sys.argv[3:])
