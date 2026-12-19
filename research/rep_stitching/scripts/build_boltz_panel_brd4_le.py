"""Build independent Boltz-2 evaluation panel for BRD4 LE-Compact Pareto steering arms."""
import json
from pathlib import Path

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    le = json.loads((ROOT / "results/pilot2_le_compact_brd4.json").read_text())
    panel = []
    seen = set()
    for arm, summ in le["summary"].items():
        # Take top 3 by Vina (all compact HA ~ 20-24)
        for j, r in enumerate(summ["top5"][:3]):
            s = r["smiles"]
            if s in seen:
                continue
            seen.add(s)
            panel.append(
                {
                    "label": f"le_brd4_{arm}_{j}",
                    "arm": f"le_{arm}",
                    "target": "brd4",
                    "smiles": s,
                    "vina": r.get("vina"),
                    "le": r.get("le"),
                    "heavy_atoms": r.get("heavy_atoms"),
                    "qed": r.get("qed"),
                    "sa": r.get("sa"),
                }
            )
    out = ROOT / "data/boltz_panel_brd4_le.json"
    out.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"Wrote {len(panel)} BRD4 LE-Compact candidates to {out}")


if __name__ == "__main__":
    main()
