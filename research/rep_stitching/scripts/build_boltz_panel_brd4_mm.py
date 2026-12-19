"""Build full Boltz-2 verification panel for Size-Residualized Boltz-2 Trunk & Multi-Model BlockRidge BRD4 hits."""
import json
from pathlib import Path

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    mm = json.loads((ROOT / "results/pilot2_multimodel_blockridge_brd4.json").read_text())
    panel = []
    seen = set()
    for arm in [
        "bz_B1_resContact_gal50",
        "bz_B3_pareto_w00",
        "bz_B3_pareto_gal50",
        "mm_BR_B1_resContact_gal50",
        "mm_BR_B3_pareto_w00",
        "mm_BR_B3_pareto_gal50",
        "mm_JointNW_B3_pareto_gal50",
    ]:
        for j, r in enumerate(mm["summary"][arm]["top5"][:2]):
            s = r["smiles"]
            if s in seen:
                continue
            seen.add(s)
            panel.append(
                {
                    "label": f"mm_brd4_{arm}_{j}",
                    "arm": arm,
                    "target": "brd4",
                    "smiles": s,
                    "vina": r.get("vina"),
                    "le": r.get("le"),
                    "heavy_atoms": r.get("heavy_atoms"),
                    "qed": r.get("qed"),
                    "sa": r.get("sa"),
                }
            )
    out = ROOT / "data/boltz_panel_brd4_mm.json"
    out.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"Wrote {len(panel)} BRD4 Boltz-2/Multi-Model candidates to {out}")


if __name__ == "__main__":
    main()
