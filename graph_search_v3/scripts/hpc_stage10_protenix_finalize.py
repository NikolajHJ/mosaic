"""Stage 10 (Phase 3 – CPU-Only on -q hpc): Parse Protenix Base v1.0.0 Outputs.

Computes exact Protenix Base v1.0.0 unseen 3rd-oracle metrics for every complex:
  - `px_ipsae_d0_2A`: exact directional protein-frame-to-ligand ipSAE (d0=2.0 A, matching scoring/protenix_pae_controls.py)
  - `px_ipsae_std`: standard Dunbrack ipSAE (PAE <= 10 A, dynamic d0 matching Boltz-2 Stage 4)
  - `px_iptm`, `px_ptm`, `px_ranking`: from summary_confidence_sample_0.json
  - `px_contact_prob`, `px_pocket_loss`: exact float32 pocket contact probability from pocket_probabilities.npy
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
STAGE10 = WORK / "stage10_protenix_base"
OUT_DIR = STAGE10 / "px_out"


def dunbrack_ipsae(pae: np.ndarray, n_prot: int) -> float:
    sub_pl = pae[:n_prot, n_prot:]
    sub_lp = pae[n_prot:, :n_prot]

    def dir_score(mat: np.ndarray) -> float:
        best = 0.0
        for row in mat:
            valid = row[row <= 10.0]
            if valid.size == 0:
                continue
            n0 = max(1.0, float(valid.size))
            d0 = max(1.0, 1.24 * (max(n0 - 15.0, 1.0) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    return round(max(dir_score(sub_pl), dir_score(sub_lp)), 4)


def parse_one(item: dict) -> dict:
    name = item["px_name"]
    t = item["target"]
    atoms = int(item["atoms"])
    pocket = json.loads((FIX / t / "pocket.json").read_text())
    n_prot = len(pocket["protein_sequence"])
    pred_dir = OUT_DIR / name / "seed_17" / "predictions"

    row = dict(item, px_status="failed")
    try:
        full_p = pred_dir / f"{name}_full_data_sample_0.json"
        summ_p = pred_dir / f"{name}_summary_confidence_sample_0.json"
        prob_p = pred_dir / "pocket_probabilities.npy"
        if not full_p.exists() or not summ_p.exists():
            raise FileNotFoundError(f"Missing outputs in {pred_dir}")

        summ = json.loads(summ_p.read_text())
        full = json.loads(full_p.read_text())
        pae = np.asarray(full["token_pair_pae"], dtype=np.float64)
        frames = np.asarray(full["token_has_frame"])[:n_prot].astype(bool)
        block = pae[:n_prot, n_prot:][frames]
        ipsae_d0_2 = float((1.0 / (1.0 + (block / 2.0) ** 2)).mean(axis=1).max())
        ipsae_std = dunbrack_ipsae(pae, n_prot)

        contact_prob = None
        pocket_loss = None
        if prob_p.exists():
            sub = np.load(prob_p, allow_pickle=False)
            loss = -np.log(np.maximum(sub, 1e-8))
            contact_prob = round(float(sub.max(axis=0).mean()), 4)
            pocket_loss = round(float((loss.min(axis=1).mean() + loss.min()) / 2.0), 4)

        row.update({
            "px_status": "ok",
            "px_ipsae_d0_2A": round(ipsae_d0_2, 4),
            "px_ipsae_std": ipsae_std,
            "px_iptm": round(float(summ.get("iptm", 0.0)), 4),
            "px_ptm": round(float(summ.get("ptm", 0.0)), 4),
            "px_ranking": round(float(summ.get("ranking_score", 0.0)), 4),
            "px_contact_prob": contact_prob,
            "px_pocket_loss": pocket_loss,
        })
    except Exception as e:
        row["px_reason"] = str(e)[:180]
    return row


def main():
    manifest = json.loads((STAGE10 / "stage10_manifest.json").read_text())
    results = []
    for it in manifest:
        r = parse_one(it)
        results.append(r)
        print(
            f"  [PX-BASE] {r['group']:20s} | {r['label']:24s} ({r['target']:4s}) | "
            f"px_ipSAE2={r.get('px_ipsae_d0_2A')} px_ipSAE={r.get('px_ipsae_std')} "
            f"px_ipTM={r.get('px_iptm')} px_Cont={r.get('px_contact_prob')} | "
            f"bz_ipSAE={r.get('boltz_ipsae_s42')} Vina={r.get('vina_2s_mean')}",
            flush=True,
        )

    out_path = STAGE10 / "stage10_protenix_base_results.json"
    out_path.write_text(json.dumps(results, indent=2))

    # Group summary
    print("\n=== STAGE 10 PROTENIX BASE v1.0.0 GROUP SUMMARY ===")
    by_g: dict[str, list[dict]] = {}
    for r in results:
        if r.get("px_status") == "ok":
            by_g.setdefault(r["group"], []).append(r)
    for g, grp in sorted(by_g.items()):
        ips2 = [r["px_ipsae_d0_2A"] for r in grp]
        iptm = [r["px_iptm"] for r in grp]
        cont = [r["px_contact_prob"] for r in grp if r.get("px_contact_prob") is not None]
        print(
            f"  {g:22s} (n={len(grp):2d}) | px_ipSAE(d0=2A)={statistics.mean(ips2):.3f} "
            f"(max {max(ips2):.3f}) | px_ipTM={statistics.mean(iptm):.3f} | "
            f"px_Contact={statistics.mean(cont):.3f}"
        )
    print(f"\nSaved {len(results)} Protenix Base results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
