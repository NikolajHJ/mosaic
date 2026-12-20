"""Build independent Boltz-2 evaluation panel for any DBMol target (Gallery v2 + LE-Compact + Controls + Cognate Ref)."""
import argparse
import json
from pathlib import Path

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    args = ap.parse_args()
    t = args.target

    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    p2 = json.loads((ROOT / f"results/pilot2_v2_gallery_chem_v2_{t}.json").read_text())
    le_p = ROOT / f"results/pilot2_le_compact_{t}.json"
    le = json.loads(le_p.read_text()) if le_p.exists() else None

    panel = [
        {
            "label": f"{t}_ref_cognate",
            "arm": f"ref_crystal_{t}",
            "target": t,
            "smiles": refs[t]["smiles"],
            "vina": None,
            "qed": refs[t]["qed"],
        }
    ]
    seen = {refs[t]["smiles"]}

    def add(label, arm, r):
        s = r["smiles"]
        if s in seen:
            return
        seen.add(s)
        panel.append(
            {
                "label": label,
                "arm": arm,
                "target": t,
                "smiles": s,
                "vina": r.get("vina"),
                "qed": r.get("qed"),
                "sa": r.get("sa"),
                "heavy_atoms": r.get("heavy_atoms"),
            }
        )

    for arm in ["ctrl_vae_prior", "ctrl_shuffled_w00", "B1_px_only_direct_w00", "B1_px_only_gal_w45_k1", "B3_pareto_gal_w50_k4"]:
        if arm in p2["summary"]:
            for j, r in enumerate(p2["summary"][arm]["top5"][:3]):
                add(f"p2v2_{t}_{arm}_{j}", f"v2_{arm}", r)

    if le is not None:
        for arm in ["LE_local_wip_w00", "LE_global_gal_w50_k4"]:
            if arm in le["summary"]:
                for j, r in enumerate(le["summary"][arm]["top5"][:3]):
                    add(f"le_{t}_{arm}_{j}", f"le_{arm}", r)

    v3_p = ROOT / f"results/pilot2_v3_unified_{t}.json"
    if v3_p.exists():
        v3 = json.loads(v3_p.read_text())
        for arm in ["B2_linear_pareto_nogal_lc16", "B3_gp_ucb_nogal_lc16"]:
            if arm in v3["summary"]:
                for j, r in enumerate(v3["summary"][arm]["top5"][:3]):
                    add(f"v3_{t}_{arm}_{j}", f"v3_{arm}", r)

    out = ROOT / f"data/boltz_panel_{t}_wave1.json"
    out.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"Wrote {len(panel)} {t.upper()} candidates to {out}")


if __name__ == "__main__":
    main()
