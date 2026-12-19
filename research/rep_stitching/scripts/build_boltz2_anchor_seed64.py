"""Select 64 maximally scaffold-diverse, high-potential ZERO-LEAKAGE BRD4 anchors for full Boltz-2 seed scoring.

These 64 anchors already have precomputed Protenix Base + Boltz-2 Trunk embeddings and GNINA Vina scores,
forming the zero-leakage seed bank for Direction 3 (Nonlinear Boltz-2-Guided Iterative Embedding-Space Optimization)!
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    args = ap.parse_args()
    tgt = args.target

    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    px = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
    bz = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
    vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    ok = px["ok"][:1536] & bz["ok"][:1536]
    idxs = [i for i in range(1536) if ok[i] and i in vina_by_idx and vina_by_idx[i]["ok"]]

    vinas = np.array([vina_by_idx[i]["vina"] for i in idxs], dtype=np.float64)
    px_c = px["contact_prob"][idxs].astype(np.float64)
    bz_c = bz["pocket_contact_mean"][idxs].astype(np.float64)
    ha = np.array([mols[i]["heavy_atoms"] for i in idxs], dtype=np.float64)
    qed = np.array([mols[i]["qed"] for i in idxs], dtype=np.float64)
    le = -vinas / np.maximum(ha, 10.0)

    # Residualize bz_c on ha
    xc = ha - ha.mean()
    bz_res = bz_c - (bz_c.mean() + (np.dot(xc, bz_c - bz_c.mean()) / max(np.dot(xc, xc), 1e-12)) * xc)
    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)

    # Multi-view priority: strong Vina + high LE + strong Protenix & resid-Boltz2 contact + QED
    prio = 0.30 * zsc(-vinas) + 0.25 * zsc(le) + 0.20 * zsc(px_c) + 0.15 * zsc(bz_res) + 0.10 * zsc(qed)

    # Pick 48 diverse top-priority anchors (Tanimoto < 0.35 to each other) + 16 diverse mid/lower anchors
    # (including negative/mid examples gives the GP/RBF surrogate crisp contrast for ipSAE & AffV gradients!)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [mfg.GetFingerprint(Chem.MolFromSmiles(mols[i]["smiles"])) for i in idxs]

    chosen_pos = []
    chosen_fps = []

    def greedy_diverse_pick(order, k_need, max_sim=0.35):
        picked = 0
        for pos in order:
            if picked >= k_need:
                break
            if pos in chosen_pos:
                continue
            if chosen_fps and max(DataStructs.BulkTanimotoSimilarity(fps[pos], chosen_fps)) >= max_sim:
                continue
            chosen_pos.append(pos)
            chosen_fps.append(fps[pos])
            picked += 1

    greedy_diverse_pick(np.argsort(-prio), 48, max_sim=0.35)
    # 16 contrast anchors evenly spaced across the middle & bottom quartiles
    mid_ord = np.argsort(prio)
    contrast_cands = mid_ord[np.linspace(0, len(mid_ord) - 1, 128, dtype=int)]
    greedy_diverse_pick(contrast_cands, 16, max_sim=0.35)

    panel = []
    for k, pos in enumerate(chosen_pos):
        ai = idxs[pos]
        tier = "top48_diverse" if k < 48 else "contrast16_diverse"
        panel.append({
            "label": f"anc_{tgt}_{ai:04d}",
            "arm": tier,
            "anchor_idx": int(ai),
            "target": tgt,
            "smiles": mols[ai]["smiles"],
            "vina": float(vina_by_idx[ai]["vina"]),
            "heavy_atoms": int(mols[ai]["heavy_atoms"]),
            "qed": float(mols[ai]["qed"]),
            "px_contact": float(px["contact_prob"][ai]),
            "bz_contact": float(bz["pocket_contact_mean"][ai]),
        })

    out = ROOT / f"data/boltz_panel_{tgt}_seed64.json"
    out.write_text(json.dumps(panel, indent=2) + "\n")
    v_top = [p["vina"] for p in panel[:48]]
    v_con = [p["vina"] for p in panel[48:]]
    print(f"Wrote {len(panel)} zero-leakage {tgt.upper()} seed anchors to {out}")
    print(f"  top48 Vina: avg={np.mean(v_top):.2f}, best={np.min(v_top):.2f} | contrast16 Vina: avg={np.mean(v_con):.2f}")


if __name__ == "__main__":
    main()
