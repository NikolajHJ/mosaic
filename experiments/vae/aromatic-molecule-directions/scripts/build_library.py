"""Assemble the five saved viewers without running a model."""

import argparse
import ast
import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


MOLECULES = ("ibuprofen", "doxylamine", "indomethacin", "fenofibrate")


def array_view(archive, name, shape):
    raw = archive.read(name + ".npy")
    if raw[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError(f"Unexpected NPY version for {name}")
    offset = 10 + int.from_bytes(raw[8:10], "little")
    header = ast.literal_eval(raw[10:offset].decode("ascii"))
    if header["shape"] != shape or header["descr"] != "<f4" or header["fortran_order"]:
        raise ValueError(f"Unexpected probability array format for {name}")
    return memoryview(raw)[offset:]


def verify_viewer(directory):
    summary = json.loads((directory / "viewer-summary.json").read_text())
    assert (summary["directions"], summary["unique_decodes"], summary["original_argmax_matches"]) == (10, 641, 81)
    html = (directory / "index.html").read_text(encoding="utf-8")
    data = json.loads(html.split('<script id="viewer-data" type="application/json">', 1)[1].split("</script>", 1)[0])
    assert len(data["directions"]) == 10 and data["slots"] == 50
    assert len(data["elements"]) == 10 and len(data["bond_types"]) == 5
    with zipfile.ZipFile(directory / "probabilities.npz") as archive:
        x = array_view(archive, "X", (10, 65, 50, 10))
        e = array_view(archive, "E_upper", (10, 65, 1225, 5))
        atom_bytes, edge_bytes = 50*10*4, 1225*5*4
        stride = atom_bytes + edge_bytes
        for direction, ray in enumerate(data["directions"]):
            packed = memoryview(gzip.decompress(base64.b64decode(ray["packed"], validate=True)))
            assert len(packed) == stride*65
            assert [f["distance"] for f in ray["frames"]] == [i/4 for i in range(65)]
            for index, frame in enumerate(ray["frames"]):
                offset = direction*65 + index
                split = index*stride + atom_bytes
                assert packed[index*stride:split] == x[offset*atom_bytes:(offset+1)*atom_bytes]
                assert packed[split:(index+1)*stride] == e[offset*edge_bytes:(offset+1)*edge_bytes]
                assert len(frame["xy"]) == sum(a > 0 for a in frame["atoms"])
    return summary["checkpoint"]


def read_scan(directory, dirs, count_key):
    summary = json.loads((directory / "summary.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    with zipfile.ZipFile(directory / "latent_samples.npz") as archive:
        assert archive.read("directions.npy") == dirs
    with (directory / "samples.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    expected = [(0, 0)] + [(i, d) for i in range(1, 11) for d in config["distances"]]
    assert len(rows) == 81 and [(int(r["direction"]), float(r["distance"])) for r in rows] == expected
    for row in summary["by_distance"]:
        valid = [r for r in rows if float(r["distance"]) == row["distance"] and r["valid_connected"] == "True"]
        assert row["valid_connected"] == len(valid)
        assert row[count_key] == sum(r[count_key] == "True" for r in valid)
        assert row["with_aromatic_ring"] == sum(int(r["aromatic_rings"]) > 0 for r in valid)
    return {
        "reference_smiles": summary["reference_smiles"],
        "heavy_atoms": config.get("expected_heavy_atoms", 13),
        "center_exact": summary["center"][count_key] is True,
        "center_valid": summary["center"]["valid_connected"],
        "center_error": summary["center"]["error"],
        "center_smiles": summary["center"]["smiles"],
        "by_distance": summary["by_distance"],
    }, summary["model"]


def build(attempt, aspirin_scan, aspirin_viewer):
    with zipfile.ZipFile(aspirin_scan / "latent_samples.npz") as archive:
        directions = archive.read("directions.npy")
    catalog = {}
    pages = {}
    for key in ("aspirin", *MOLECULES):
        scan = aspirin_scan if key == "aspirin" else attempt / key / "samples"
        viewer = aspirin_viewer if key == "aspirin" else attempt / key / "viewer"
        exact_key = "exact_aspirin" if key == "aspirin" else "exact_reference"
        catalog[key], identity = read_scan(scan, directions, exact_key)
        assert verify_viewer(viewer) == identity
        pages[key] = viewer / "index.html"

    template = Path(__file__).resolve().parents[1] / "templates" / "index.html"
    html = template.read_text(encoding="utf-8")
    assert html.count("__MOLECULE_CATALOG__") == 1
    library = attempt / "library"
    molecules = library / "molecules"
    molecules.mkdir(parents=True, exist_ok=False)
    for key, path in pages.items():
        shutil.copyfile(path, molecules / (key + ".html"))
    (library / "index.html").write_text(
        html.replace("__MOLECULE_CATALOG__", json.dumps(catalog, allow_nan=False).replace("<", "\\u003c")),
        encoding="utf-8",
    )
    (library / "summary.json").write_text(json.dumps(catalog, indent=2, allow_nan=False) + "\n")
    with (library / "library.sha256").open("x", encoding="utf-8") as file:
        for path in sorted(p for p in library.rglob("*") if p.is_file() and p.name != "library.sha256"):
            file.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(library)}\n")
    for key, info in catalog.items():
        print(key, info["heavy_atoms"], info["center_exact"], info["center_valid"], info["center_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--aspirin-scan", required=True, type=Path)
    parser.add_argument("--aspirin-viewer", required=True, type=Path)
    args = parser.parse_args()
    build(args.attempt, args.aspirin_scan, args.aspirin_viewer)
