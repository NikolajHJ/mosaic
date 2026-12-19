"""Build independent Boltz-2 evaluation panel for DBMol target 2P15 (Elite Pareto + Gallery v2 + Controls + Cognate Ref)."""
import json
from pathlib import Path

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    p3 = json.loads((ROOT / "results/pilot3_elite_pareto_selfies_vae_chem_v2_z160_2p15.json").read_text())
    p2 = json.loads((ROOT / "results/pilot2_v2_gallery_chem_v2_2p15.json").read_text())

    panel = [
        {
            "label": "2p15_ref_cognate",
            "arm": "ref_crystal_2p15",
            "target": "2p15",
            "smiles": refs["2p15"]["smiles"],
            "vina": None,
            "qed": refs["2p15"]["qed"],
        }
    ]
    seen = {refs["2p15"]["smiles"]}

    def add(label, arm, r):
        if r["smiles"] in seen:
            return
        seen.add(r["smiles"])
        panel.append(
            {
                "label": label,
                "arm": arm,
                "target": "2p15",
                "smiles": r["smiles"],
                "vina": r.get("vina"),
                "px_contact": r.get("px_contact"),
                "qed": r.get("qed"),
            }
        )

    print("=== PILOT 3 ELITE PARETO 2P15 TOP 6 ===")
    for i, r in enumerate(p3["top20_overall"][:6], 1):
        print(f"  {i}. rd={r['round']} Vina={r['vina']:.3f} PxC={r['px_contact']:.3f} QED={r['qed']:.3f} SA={r['sa']:.2f} MaxAncTan={r['max_init_anc_tan']:.2f} | {r['smiles']}")
        add(f"p3e_2p15_top{i}", "p3_elite_pareto_2p15", r)

    for arm in ["ctrl_vae_prior", "ctrl_shuffled_w00", "B1_px_only_direct_w00", "B3_pareto_direct_w00", "B3_pareto_gal_w45_k1", "B3_pareto_gal_w50_k4"]:
        for j, r in enumerate(p2["summary"][arm]["top5"][:3]):
            add(f"p2v2_2p15_{arm}_{j}", f"v2_{arm}", r)

    out = ROOT / "data/boltz_panel_2p15_wave1.json"
    out.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"Wrote {len(panel)} 2P15 candidates to {out}")


if __name__ == "__main__":
    main()
