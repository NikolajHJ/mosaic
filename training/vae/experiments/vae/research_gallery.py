"""Render selected paired outcomes from saved panels, without loading a VAE."""

import argparse
import gzip
import json
from html import escape
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.Draw import rdMolDraw2D

GROUPS = (
    "First draws",
    "Validity fixes",
    "Validity regressions",
    "Aromatic gains",
    "Aromatic losses",
    "Amide gains",
    "Amide losses",
)


def includes(one, two):
    yield GROUPS[0]
    for k, label in enumerate(("smiles", "rings", "amide")):
        a, b = bool(one[label]), bool(two[label])
        if a != b:
            yield GROUPS[1 + k * 2 + int(a)]


def molecule(r):
    s = r["smiles"]
    if not s:
        return (
            '<figure class="missing"><b>Invalid</b><span>'
            + escape(str(r["reason"]))
            + "</span></figure>"
        )
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(s)
    svg = "No readable depiction"
    if mol is not None:
        draw = rdMolDraw2D.MolDraw2DSVG(460, 225)
        try:
            rdMolDraw2D.PrepareAndDrawMolecule(draw, mol)
            draw.FinishDrawing()
            content = draw.GetDrawingText()
            svg = content[content.index("<svg") :]
        except (ValueError, RuntimeError):
            pass
    tags = [
        name
        for key, name in (
            ("rings", "aromatic"),
            ("amide", "amide"),
            ("triangle", "3-membered ring"),
            ("large_ring", "ring ≥9"),
            ("normalization", "normalized"),
        )
        if r.get(key)
    ]
    return (
        "<figure>"
        + svg
        + "<b>"
        + escape(" · ".join(tags) or "Valid")
        + "</b><code>"
        + escape(s)
        + "</code></figure>"
    )


def section(root, folder, arms, labels):
    tab = "<table><thead><tr><th>Decoder</th><th>Valid</th><th>Aromatic</th><th>Amide</th><th>Exact</th></tr></thead><tbody>"
    metrics = json.loads((root / folder / "prior.json").read_text())
    path = root / folder / "test.json"
    test = json.loads(path.read_text())["results"] if path.exists() else {}
    for a, name in zip(arms, labels):
        s = metrics["results"][a]
        pct = [
            f"{100 * s[k] / s['points']:.3f}%" for k in ["valid", "aromatic", "amide"]
        ]
        pct.append(
            f"{100 * test[a]['exact'] / test[a]['points']:.3f}%" if a in test else "—"
        )
        tab += (
            "<tr><th>"
            + escape(name)
            + "</th>"
            + "".join("<td>" + v + "</td>" for v in pct)
            + "</tr>"
        )
    tab += "</tbody></table>"
    shown = {k: [] for k in GROUPS}
    seen = 0
    with gzip.open(root / folder / "prior.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            seen += 1
            first, second = [row["outputs"][a] for a in arms]
            for kind in includes(first, second):
                if len(shown[kind]) < 3:
                    shown[kind].append((row["index"], first, second))
            if all(len(x) == 3 for x in shown.values()):
                break
    options = "".join(f"<option value='{k}'>{k}</option>" for k in GROUPS)
    parts = [
        tab,
        f"<p>Seed {metrics['seed']} · {s['points']:,} random draws per decoder.</p>",
        '<label>Show examples <select onchange="choose(this)">',
        options,
        "</select></label>",
    ]
    for k, items in shown.items():
        parts.append(
            f'<article data-key="{k}"' + (" hidden" if k != GROUPS[0] else "") + ">"
        )
        if not items:
            parts.append(f"<p>No examples in {seen:,} draws.</p>")
        for index, first, second in items:
            parts.append(f'<h3>Draw {index:,}</h3><div class="pair">')
            for r, name in zip([first, second], labels):
                parts.append(
                    "<div><h4>" + escape(name) + "</h4>" + molecule(r) + "</div>"
                )
            parts.append("</div>")
        parts.append("</article>")
    return "".join(parts)


def render(root, out):
    data = [
        (
            "confirm-a",
            ("global", "AAA"),
            ("Graph only", "Competing bonds"),
            "Competing bonds",
        ),
        ("confirm", ("global", "Bggggg"), ("Graph only", "Gated bonds"), "Gated bonds"),
        (
            "final",
            ("AAA", "candidate"),
            ("Competing bonds", "Motif & topology"),
            "Motif and topology layers",
        ),
        (
            "translate",
            ("alternate", "candidate"),
            ("Competing bonds", "Motif & topology"),
            "Shifted inputs · same translation in both arms",
        ),
    ]
    panels = []
    for folder, arms, labels, title in sorted(data, key=lambda row: row[0] != "final"):
        if not (root / folder / "prior.json").exists():
            continue
        panels.append((folder, title, section(root, folder, arms, labels)))
    if not panels:
        raise ValueError("No completed panels")
    out.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Single decoder study · Mosaic</title>
<style>
body{background:#eff3f4;color:#132f42;font:16px/1.5 system-ui,sans-serif;margin:0}
main{max-width:970px;margin:auto;padding:36px 22px}
h1,h2,h3{letter-spacing:-.025em;margin:.6em 0 .3em}
h4,header>strong{color:#006960;margin:0;font-size:14px}
header p{max-width:780px}label{display:flex;align-items:center;gap:10px;font-weight:600}
select{font:inherit;max-width:75%;border:1px solid #94acae;border-radius:8px;padding:.45em;color:inherit}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
thead{background:#15374d;color:white}td,th{text-align:right;padding:.5em}th:first-child{text-align:left}
section{margin:18px 0}article{margin-top:26px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.pair>div{background:#fff;border-radius:12px;padding:14px;min-width:0}
figure{display:flex;flex-direction:column;gap:6px;margin:0}svg{width:100%;height:auto}
code{font-size:13px;overflow-wrap:anywhere}.missing{color:#8e322f;margin-top:60px;text-align:center}
@media(max-width:620px){.pair{grid-template-columns:1fr}table{font-size:12px}main{padding:16px 8px}td,th{padding:.3em}}
</style>
<main><header><strong>MOSAIC &nbsp; / &nbsp; MOLECULAR VAE &nbsp; / &nbsp; 6 DEC 2026</strong>
<h1>What changed in the decoded graphs?</h1>
<p>Choose a comparison and inspect its first three matching draws in file order.
Each pair shares a latent input. All percentages use the full panel. Exact
reconstruction uses a separate PubChem test panel when available. Aromatic and
amide yield count valid outputs only, divided by all attempts.</p>
<p>Depictions use sanitized SMILES. The saved summaries retain failure reasons for invalid graphs.
Validity alone does not establish stability, synthesis or binding.</p></header>
<label>Comparison <select onchange="choose(this)">"""
        + "".join(f'<option value="{f}">{escape(t)}</option>' for f, t, _ in panels)
        + "</select></label>"
        + "".join(
            f'<section data-key="{f}"'
            + (" hidden" if i else "")
            + f"><h2>{escape(t)}</h2>{body}</section>"
            for i, (f, t, body) in enumerate(panels)
        )
        + """</main><script>
function choose(s){for(const el of s.parentElement.parentElement.children)
 if(el.hasAttribute('data-key'))el.hidden=el.dataset.key!==s.value}
</script></html>""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    render(args.root, args.output)
