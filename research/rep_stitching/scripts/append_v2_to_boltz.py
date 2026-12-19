"""Print top Gallery-Denoised ChemMetric-v2 BRD4 hits and append top-6 de novo hits to Boltz-2 Wave 1 panel."""
import json
from pathlib import Path

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    d = json.loads((ROOT / "results/pilot2_v2_gallery_chem_v2_brd4.json").read_text())
    panel_p = ROOT / "data/boltz_panel_brd4_wave1.json"
    panel = json.loads(panel_p.read_text())
    seen = {x["smiles"] for x in panel}

    print("=== TOP DE NOVO HITS FROM PILOT 2 V2 (ChemMetric-v2 + Gallery Denoising) ===")
    added = 0
    for arm in ["B3_pareto_gal_w50_k4", "B3_pareto_pocket_w65_k1", "B3_pareto_gal_w65_k1", "B1_px_only_gal_w45_k1"]:
        for j, r in enumerate(d["summary"][arm]["top5"][:2]):
            tag = "DE_NOVO" if (not r["in_anchors"] and not r["in_gallery"]) else "GALLERY"
            print(
                f"  [{arm:24s} #{j+1}] {tag:7s} Vina={r['vina']:.3f} QED={r['qed']:.3f} SA={r['sa']:.2f} "
                f"MaxAncTan={r['max_anc_tan']:.2f} RefTan={r['ref_tan']:.3f} | {r['smiles']}"
            )
            if r["smiles"] not in seen:
                seen.add(r["smiles"])
                panel.append(
                    {
                        "label": f"p2v2_{arm}_{j}",
                        "arm": f"v2_{arm}",
                        "target": "brd4",
                        "smiles": r["smiles"],
                        "vina": r["vina"],
                        "px_contact": None,
                        "qed": r["qed"],
                    }
                )
                added += 1
    panel_p.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"Updated Boltz-2 panel: added {added} v2 hits -> total {len(panel)} candidates.")


if __name__ == "__main__":
    main()
