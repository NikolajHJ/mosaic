"""Build independent Boltz-2 evaluation panel from Pilot 2/3 BRD4 results."""
import json
from pathlib import Path

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    p3 = json.loads((ROOT / "results/pilot3_iterative_stitch_brd4.json").read_text())
    print("=== PILOT 3 BASE BRD4 TOP 8 OVERALL (by composite) ===")
    for i, r in enumerate(p3["top20_overall"][:8], 1):
        print(
            f"{i}. rd={r['round']} Vina={r['vina']:.2f} PxC={r['px_contact']:.3f} "
            f"QED={r['qed']:.3f} SA={r['sa']:.2f} MaxAncTan={r['max_init_anc_tan']:.2f} "
            f"RefTan={r['ref_tan']:.3f} | {r['smiles']}"
        )

    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    panel = [
        {
            "label": "brd4_ref_jq1",
            "arm": "ref_crystal_jq1",
            "target": "brd4",
            "smiles": refs["brd4"]["smiles"],
            "vina": None,
            "px_contact": 0.441,
            "qed": refs["brd4"]["qed"],
        }
    ]
    seen = {refs["brd4"]["smiles"]}

    def add_row(label, arm, r):
        if r["smiles"] in seen:
            return
        seen.add(r["smiles"])
        panel.append(
            {
                "label": label,
                "arm": arm,
                "target": "brd4",
                "smiles": r["smiles"],
                "vina": r.get("vina"),
                "px_contact": r.get("px_contact"),
                "qed": r.get("qed"),
            }
        )

    for j, r in enumerate(p3["top20_overall"][:8]):
        add_row(f"p3_base_top{j}", "pilot3_base_iter_stitch", r)

    p2b_path = ROOT / "results/pilot2_protenix_base_selfies_vae_chem_z128_brd4.json"
    if p2b_path.exists():
        p2b = json.loads(p2b_path.read_text())
        print("\n=== PILOT 2 BASE FOUND! Summary ===")
        for arm, s in p2b["summary"].items():
            print(
                f"  {arm:34s} | Vina {s['vina_avg']} ({s['vina_best']}) | "
                f"PxC {s['px_contact_avg']} ({s['px_contact_best']}) | QED {s['qed_avg']} | RefTan {s['ref_tan_best']}"
            )
        for arm in [
            "ctrl_vae_prior",
            "ctrl_neutral_stitch",
            "ctrl_shuffled_stitch",
            "arm_B1_px_dir_global",
            "arm_B2_vina_dir_global",
            "arm_B3_multioracle_dir_global",
            "arm_B3_multioracle_dir_local_wip",
            "arm_C_basin_pocket_anc",
        ]:
            if arm not in p2b["summary"]:
                continue
            for j, r in enumerate(p2b["summary"][arm]["top_molecules"][:3]):
                add_row(f"p2b_{arm}_{j}", f"base_{arm}", r)

    p2t = json.loads((ROOT / "results/pilot2_protenix_tiny_selfies_vae_chem_z128_brd4.json").read_text())
    # Also grab top-3 by Protenix Contact from Arm A1 Pairformer Hallucination (pocket anchors)!
    mols_t = p2t["molecules"]
    for arm in [
        "arm_A1_pairformer_halluc_pocket",
        "arm_B1_px_dir_global",
        "arm_B3_multioracle_dir_global",
    ]:
        for j, r in enumerate(p2t["summary"][arm]["top_molecules"][:3]):
            add_row(f"p2t_{arm}_{j}", f"tiny_{arm}", r)
    # Also ensure the highest-PxC molecule from Arm A1 / B1 is in the panel!
    top_px_mols = sorted(
        [v for v in mols_t.values() if v.get("px_contact") is not None],
        key=lambda x: -x["px_contact"],
    )[:3]
    for j, r in enumerate(top_px_mols):
        add_row(f"p2t_maxpx_{j}", "tiny_max_px_contact", r)

    out = ROOT / "data/boltz_panel_brd4_wave1.json"
    out.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"\nWrote {len(panel)} candidates to {out}")


if __name__ == "__main__":
    main()
