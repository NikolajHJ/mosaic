"""Comprehensive MedChem (RDKit PAINS + Brenk + QED + SA + MW + LogP) & GNINA CNN (Vina, CNNscore, CNNaffinity)
Audit across ALL COATI, Non-VAE Flow-to-COATI, NF4 6-protein control, NW-Fix, and Pilot 4 / Pilot 5 tables + Peak Champions!
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED
from rdkit.Contrib.SA_Score import sascorer
from dock_pilot1_vina import dock_one

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
RES = ROOT / "results"

AUDIT_FILES = [
    # COATI 142M De Novo (4 targets)
    ("coati_denovo_brd4", "brd4", "boltz2_coati_denovo_brd4.json"),
    ("coati_denovo_2p15", "2p15", "boltz2_coati_denovo_2p15.json"),
    ("coati_denovo_3zme", "3zme", "boltz2_coati_denovo_3zme.json"),
    ("coati_denovo_4zzn", "4zzn", "boltz2_coati_denovo_4zzn.json"),
    # 100% Non-VAE Flow-to-COATI (4 targets)
    ("flow_coati_brd4", "brd4", "boltz2_flow_coati_brd4.json"),
    ("flow_coati_2p15", "2p15", "boltz2_flow_coati_2p15.json"),
    ("flow_coati_3zme", "3zme", "boltz2_flow_coati_3zme.json"),
    ("flow_coati_4zzn", "4zzn", "boltz2_flow_coati_4zzn.json"),
    # 6-Protein 5-Bridge Norm-Restoration Fairness Control (NF4)
    ("nf4_brd4", "brd4", "boltz2_nf4_brd4.json"),
    ("nf4_2p15", "2p15", "boltz2_nf4_2p15.json"),
    ("nf4_3zme", "3zme", "boltz2_nf4_3zme.json"),
    ("nf4_4zzn", "4zzn", "boltz2_nf4_4zzn.json"),
    ("nf4_2iok", "2iok", "boltz2_nf4_2iok.json"),
    ("nf4_3a2i", "3a2i", "boltz2_nf4_3a2i.json"),
    # NW-Fix (3 targets)
    ("nwfix_brd4", "brd4", "boltz2_nwfix_brd4.json"),
    ("nwfix_2p15", "2p15", "boltz2_nwfix_2p15.json"),
    ("nwfix_3zme", "3zme", "boltz2_nwfix_3zme.json"),
    # Pilot 4 & Pilot 5 (v3-Broad & v4-MS256)
    ("p5_brd4_v3", "brd4", "boltz2_p5_brd4_v3.json"),
    ("p5_2p15_v3", "2p15", "boltz2_p5_2p15_v3.json"),
    ("p5_brd4_v4", "brd4", "boltz2_p5_brd4_v4.json"),
    ("p5_2p15_v4", "2p15", "boltz2_p5_2p15_v4.json"),
    ("p4_3zme_r1_v4", "3zme", "boltz2_p4_3zme_r1_v4.json"),
    ("p4_4zzn_r1_v4", "4zzn", "boltz2_p4_4zzn_r1_v4.json"),
    ("p4_brd4_r4_v3", "brd4", "boltz2_p4_brd4_r4_v3.json"),
    ("p4_2p15_r4_v3", "2p15", "boltz2_p4_2p15_r4_v3.json"),
]


def _dock_cnn(pair):
    tgt, smi = pair
    try:
        return (tgt, smi), dock_one((0, smi, tgt, "rescore"))
    except Exception:
        return (tgt, smi), {"ok": False}


def main():
    t0 = time.time()
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    pains_cat = FilterCatalog.FilterCatalog(p_params)
    brenk_cat = FilterCatalog.FilterCatalog(b_params)

    loaded = {}
    unique_pairs = set()
    for tag, tgt, fn in AUDIT_FILES:
        p = RES / fn
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            data = data.get("rows", data.get("results", []))
        ok_rows = [r for r in data if (r.get("boltz_ok") or r.get("ok")) and r.get("smiles")]
        loaded[tag] = (tgt, fn, ok_rows)
        for r in ok_rows:
            unique_pairs.add((tgt, r["smiles"]))

    # Also include 5-seed audited champions explicitly
    for fn in ("boltz2_multiseed_5x_audit.json", "boltz2_multiseed_5x_audit_p2.json"):
        p = RES / fn
        if p.exists():
            for r in json.loads(p.read_text()):
                unique_pairs.add((r["target"], r["smiles"]))

    print(f"Auditing {len(loaded)} result files ({len(unique_pairs)} unique (target, SMILES) pairs) with RDKit PAINS/Brenk + GNINA CNN rescore...", flush=True)
    dock_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for key, res in ex.map(_dock_cnn, sorted(unique_pairs)):
            dock_map[key] = res

    def medchem_row(tgt, r):
        smi = r["smiles"]
        m = Chem.MolFromSmiles(smi)
        pains_matches = [e.GetDescription() for e in pains_cat.GetMatches(m)] if m else []
        brenk_matches = [e.GetDescription() for e in brenk_cat.GetMatches(m)] if m else []
        dr = dock_map.get((tgt, smi), {})
        return {
            "smiles": smi,
            "arm": r.get("arm", r.get("method", "?")),
            "ipsae": r.get("ipsae"),
            "aff_val": r.get("aff_val"),
            "aff_prob": r.get("aff_prob"),
            "geom_clash_pass": r.get("geom_clash_pass"),
            "vina": round(float(dr["vina"]), 3) if dr.get("vina") is not None else r.get("vina"),
            "cnn_score": round(float(dr["cnn_score"]), 4) if dr.get("cnn_score") is not None else r.get("cnn_score"),
            "cnn_aff": round(float(dr["cnn_aff"]), 3) if dr.get("cnn_aff") is not None else r.get("cnn_aff"),
            "qed": round(float(QED.qed(m)), 3) if m else None,
            "sa": round(float(sascorer.calculateScore(m)), 2) if m else None,
            "mw": round(float(Descriptors.MolWt(m)), 1) if m else None,
            "logp": round(float(Descriptors.MolLogP(m)), 2) if m else None,
            "pains_free": len(pains_matches) == 0,
            "brenk_free": len(brenk_matches) == 0,
            "pains_brenk_free": (len(pains_matches) == 0 and len(brenk_matches) == 0),
            "pains_alerts": pains_matches[:3],
            "brenk_alerts": brenk_matches[:3],
        }

    out_tables = {}
    for tag, (tgt, fn, rows) in loaded.items():
        enriched = [medchem_row(tgt, r) for r in rows]
        by_arm = {}
        for arm in dict.fromkeys(x["arm"] for x in enriched):
            sub = [x for x in enriched if x["arm"] == arm]
            cnns = [x["cnn_score"] for x in sub if x["cnn_score"] is not None]
            cnna = [x["cnn_aff"] for x in sub if x["cnn_aff"] is not None]
            vns = [x["vina"] for x in sub if x["vina"] is not None]
            avs = [x["aff_val"] for x in sub if x["aff_val"] is not None]
            ips = [x["ipsae"] for x in sub if x["ipsae"] is not None]
            pbs = [x["aff_prob"] for x in sub if x["aff_prob"] is not None]
            by_arm[arm] = {
                "n": len(sub),
                "ipsae_mean": round(float(np.mean(ips)), 3) if ips else None,
                "affv_mean": round(float(np.mean(avs)), 3) if avs else None,
                "affv_best": round(float(min(avs)), 3) if avs else None,
                "pbind_mean": round(float(np.mean(pbs)), 3) if pbs else None,
                "vina_mean": round(float(np.mean(vns)), 2) if vns else None,
                "cnn_score_mean": round(float(np.mean(cnns)), 3) if cnns else None,
                "cnn_score_best": round(float(max(cnns)), 3) if cnns else None,
                "cnn_aff_mean": round(float(np.mean(cnna)), 2) if cnna else None,
                "qed_mean": round(float(np.mean([x["qed"] for x in sub if x["qed"] is not None])), 3),
                "sa_mean": round(float(np.mean([x["sa"] for x in sub if x["sa"] is not None])), 2),
                "mw_mean": round(float(np.mean([x["mw"] for x in sub if x["mw"] is not None])), 1),
                "pains_free_pct": round(100.0 * np.mean([x["pains_free"] for x in sub]), 1),
                "brenk_free_pct": round(100.0 * np.mean([x["brenk_free"] for x in sub]), 1),
                "pains_brenk_free_pct": round(100.0 * np.mean([x["pains_brenk_free"] for x in sub]), 1),
            }
        # Top 3 peak hits per file by AffV
        peaks = sorted([x for x in enriched if x["aff_val"] is not None], key=lambda x: x["aff_val"])[:3]
        out_tables[tag] = {"target": tgt, "source_file": fn, "arms": by_arm, "top3_peaks": peaks}
        # Print concise summary
        pf = round(100.0 * np.mean([x["pains_free"] for x in enriched]), 1)
        bf = round(100.0 * np.mean([x["brenk_free"] for x in enriched]), 1)
        pbf = round(100.0 * np.mean([x["pains_brenk_free"] for x in enriched]), 1)
        cmean = round(float(np.mean([x["cnn_score"] for x in enriched if x["cnn_score"] is not None])), 3)
        print(f"[{tag:20s}] n={len(enriched):2d} | PAINS-free={pf:5.1f}% Brenk-free={bf:5.1f}% Both={pbf:5.1f}% | CNNsc={cmean:.3f}", flush=True)

    # Also build exact 5-seed champion medchem+CNN audit table
    champ_audit = []
    for fn in ("boltz2_multiseed_5x_audit.json", "boltz2_multiseed_5x_audit_p2.json"):
        p = RES / fn
        if not p.exists():
            continue
        for r in json.loads(p.read_text()):
            sd = r["seeds"]
            aff = [v["aff_val"] for v in sd.values() if v.get("aff_val") is not None]
            ips = [v["ipsae"] for v in sd.values() if v.get("ipsae") is not None]
            pb = [v["aff_prob"] for v in sd.values() if v.get("aff_prob") is not None]
            gp = [100.0 if v.get("geom_clash_pass") else 0.0 for v in sd.values() if v.get("geom_checked")]
            mc = medchem_row(r["target"], r)
            champ_audit.append({
                "name": r["name"], "target": r["target"], "source": r["source"], "smiles": r["smiles"],
                "affv_5s": f"{np.mean(aff):+.3f}±{np.std(aff):.3f}",
                "ipsae_5s": f"{np.mean(ips):.3f}±{np.std(ips):.3f}",
                "pbind_5s": f"{np.mean(pb):.3f}±{np.std(pb):.3f}",
                "geom3d_5s_pct": round(float(np.mean(gp)), 1),
                "vina": mc["vina"], "cnn_score": mc["cnn_score"], "cnn_aff": mc["cnn_aff"],
                "qed": mc["qed"], "sa": mc["sa"], "mw": mc["mw"], "logp": mc["logp"],
                "pains_free": mc["pains_free"], "brenk_free": mc["brenk_free"],
                "pains_brenk_free": mc["pains_brenk_free"],
                "pains_alerts": mc["pains_alerts"], "brenk_alerts": mc["brenk_alerts"],
            })

    out_p = RES / "exp_medchem_cnn_audit_peaks.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "tables": out_tables,
        "champions_5seed_audit": champ_audit,
    }, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
