"""Merge 4-way sharded GNINA CNN dock caches + COATI R2 delta + COATI MedChem-Clean + ALL 5-seed audits
into one authoritative exp_medchem_cnn_audit_peaks.json covering every requested table!
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
import exp_medchem_cnn_audit_peaks as base
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")
RES = Path("/work3/s224177/stitching_mol_20261219/results")

EXTRA_FILES = [
    ("coati_r2_brd4", "brd4", "boltz2_coati_r2_brd4.json"),
    ("coati_r2_2p15", "2p15", "boltz2_coati_r2_2p15.json"),
    ("coati_r2_3zme", "3zme", "boltz2_coati_r2_3zme.json"),
    ("coati_r2_4zzn", "4zzn", "boltz2_coati_r2_4zzn.json"),
    ("coati_r2_medchem_brd4", "brd4", "boltz2_coati_r2_medchem_brd4.json"),
    ("coati_r2_medchem_2p15", "2p15", "boltz2_coati_r2_medchem_2p15.json"),
    ("coati_r2_medchem_3zme", "3zme", "boltz2_coati_r2_medchem_3zme.json"),
    ("coati_r2_medchem_4zzn", "4zzn", "boltz2_coati_r2_medchem_4zzn.json"),
    ("coati_r2_medchem_2iok", "2iok", "boltz2_coati_r2_medchem_2iok.json"),
    ("coati_r2_medchem_3a2i", "3a2i", "boltz2_coati_r2_medchem_3a2i.json"),
]

AUDIT_FILES_5S = [
    "boltz2_multiseed_5x_audit.json",
    "boltz2_multiseed_5x_audit_p2.json",
    "boltz2_multiseed_5x_audit_p3_nonvae.json",
    "boltz2_multiseed_5x_audit_p4_coatir2.json",
    "boltz2_multiseed_5x_audit_p5_2iok_3a2i_nf4.json",
    "boltz2_multiseed_5x_audit_p6_coati_r2_2p15_3zme.json",
    "boltz2_multiseed_5x_audit_p7_nf4_m24.json",
    "boltz2_multiseed_5x_audit_p8_coati_mc_brd4_4zzn.json",
    "boltz2_multiseed_5x_audit_p9_coati_mc_3a2i_2p15.json",
]

def main():
    t0 = time.time()
    p_params = FilterCatalog.FilterCatalogParams(); p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b_params = FilterCatalog.FilterCatalogParams(); b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    pains_cat = FilterCatalog.FilterCatalog(p_params)
    brenk_cat = FilterCatalog.FilterCatalog(b_params)

    dock_map = {}
    for s in range(4):
        sp = RES / f"medchem_cnn_dock_shard_{s}.json"
        if sp.exists():
            for k, v in json.loads(sp.read_text()).items():
                tgt, smi = k.split("||", 1)
                dock_map[(tgt, smi)] = v

    # Also absorb delta_r2 dock values
    dp = RES / "exp_medchem_cnn_delta_r2.json"
    if dp.exists():
        dd = json.loads(dp.read_text())
        for v in dd.get("by_file", {}).values():
            tgt = v["target"]
            for r in v.get("rows", []):
                if r.get("gnina_cnn_score") is not None or r.get("gnina_vina") is not None:
                    dock_map[(tgt, r["smiles"])] = {"vina": r.get("gnina_vina"), "cnn_score": r.get("gnina_cnn_score"), "cnn_aff": r.get("gnina_cnn_aff")}
        for r in dd.get("audits", []):
            if r.get("gnina_cnn_score") is not None or r.get("gnina_vina") is not None:
                dock_map[(r["target"].lower(), r["smiles"])] = {"vina": r.get("gnina_vina"), "cnn_score": r.get("gnina_cnn_score"), "cnn_aff": r.get("gnina_cnn_aff")}

    print(f"Loaded {len(dock_map)} docked GNINA Vina+CNN entries from shards + delta", flush=True)

    def medchem_row(tgt, r):
        smi = r["smiles"]
        m = Chem.MolFromSmiles(smi)
        pains_matches = [e.GetDescription() for e in pains_cat.GetMatches(m)] if m else []
        brenk_matches = [e.GetDescription() for e in brenk_cat.GetMatches(m)] if m else []
        dr = dock_map.get((tgt, smi), {})
        vina = dr.get("vina") if dr.get("vina") is not None else r.get("vina")
        cnns = dr.get("cnn_score") if dr.get("cnn_score") is not None else r.get("cnn_score")
        cnna = dr.get("cnn_aff") if dr.get("cnn_aff") is not None else r.get("cnn_aff")
        return {
            "smiles": smi,
            "arm": r.get("arm", r.get("method", r.get("source", "?"))),
            "ipsae": r.get("ipsae"),
            "aff_val": r.get("aff_val"),
            "aff_prob": r.get("aff_prob"),
            "geom_clash_pass": r.get("geom_clash_pass"),
            "vina": round(float(vina), 3) if vina is not None else None,
            "cnn_score": round(float(cnns), 3) if cnns is not None else None,
            "cnn_aff": round(float(cnna), 3) if cnna is not None else None,
            "qed": round(float(QED.qed(m)), 3) if m else None,
            "sa": round(float(sascorer.calculateScore(m)), 2) if m else None,
            "mw": round(float(Descriptors.MolWt(m)), 1) if m else None,
            "logp": round(float(Descriptors.MolLogP(m)), 2) if m else None,
            "pains_free": len(pains_matches) == 0,
            "brenk_free": len(brenk_matches) == 0,
            "pains_brenk_free": (len(pains_matches) == 0 and len(brenk_matches) == 0),
            "pains_alerts": pains_matches,
            "brenk_alerts": brenk_matches,
        }

    out_tables = {}
    for tag, tgt, fn in list(base.AUDIT_FILES) + EXTRA_FILES:
        p = RES / fn
        if not p.exists(): continue
        data = json.loads(p.read_text())
        if isinstance(data, dict): data = data.get("rows", data.get("results", []))
        rows = [r for r in data if (r.get("boltz_ok") or r.get("ok")) and r.get("smiles")]
        if not rows: continue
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
            g3 = [100.0 if x["geom_clash_pass"] else 0.0 for x in sub if x["geom_clash_pass"] is not None]
            by_arm[arm] = {
                "n": len(sub),
                "ipsae_mean": round(float(np.mean(ips)), 3) if ips else None,
                "ipsae_best": round(float(max(ips)), 3) if ips else None,
                "affv_mean": round(float(np.mean(avs)), 3) if avs else None,
                "affv_best": round(float(min(avs)), 3) if avs else None,
                "pbind_mean": round(float(np.mean(pbs)), 3) if pbs else None,
                "geom3d_pct": round(float(np.mean(g3)), 1) if g3 else None,
                "vina_mean": round(float(np.mean(vns)), 2) if vns else None,
                "cnn_score_mean": round(float(np.mean(cnns)), 3) if cnns else None,
                "cnn_score_best": round(float(max(cnns)), 3) if cnns else None,
                "cnn_aff_mean": round(float(np.mean(cnna)), 2) if cnna else None,
                "cnn_coverage": f"{len(cnns)}/{len(sub)}",
                "qed_mean": round(float(np.mean([x["qed"] for x in sub if x["qed"] is not None])), 3),
                "sa_mean": round(float(np.mean([x["sa"] for x in sub if x["sa"] is not None])), 2),
                "mw_mean": round(float(np.mean([x["mw"] for x in sub if x["mw"] is not None])), 1),
                "pains_free_pct": round(100.0 * np.mean([x["pains_free"] for x in sub]), 1),
                "brenk_free_pct": round(100.0 * np.mean([x["brenk_free"] for x in sub]), 1),
                "pains_brenk_free_pct": round(100.0 * np.mean([x["pains_brenk_free"] for x in sub]), 1),
            }
        peaks = sorted([x for x in enriched if x["aff_val"] is not None], key=lambda x: x["aff_val"])[:3]
        out_tables[tag] = {"target": tgt, "source_file": fn, "arms": by_arm, "top3_peaks": peaks}

    champ_audit = []
    seen_c = set()
    for fn in AUDIT_FILES_5S:
        p = RES / fn
        if not p.exists(): continue
        for r in json.loads(p.read_text()):
            key = (r["target"].lower(), r["smiles"])
            if key in seen_c: continue
            seen_c.add(key)
            sd = r["seeds"]
            aff = [v["aff_val"] for v in sd.values() if v.get("aff_val") is not None]
            ips = [v["ipsae"] for v in sd.values() if v.get("ipsae") is not None]
            pb = [v["aff_prob"] for v in sd.values() if v.get("aff_prob") is not None]
            gp = [100.0 if v.get("geom_clash_pass") else 0.0 for v in sd.values() if v.get("geom_checked")]
            mc = medchem_row(r["target"].lower(), r)
            champ_audit.append({
                "name": r["name"], "target": r["target"].lower(),
                "source": r.get("source", r.get("arm", "?")), "smiles": r["smiles"],
                "affv_5s": f"{np.mean(aff):+.3f}±{np.std(aff):.3f}",
                "ipsae_5s": f"{np.mean(ips):.3f}±{np.std(ips):.3f}",
                "pbind_5s": f"{np.mean(pb):.3f}±{np.std(pb):.3f}",
                "geom3d_5s_pct": round(float(np.mean(gp)), 1) if gp else None,
                "vina": mc["vina"], "cnn_score": mc["cnn_score"], "cnn_aff": mc["cnn_aff"],
                "qed": mc["qed"], "sa": mc["sa"], "mw": mc["mw"], "logp": mc["logp"],
                "pains_free": mc["pains_free"], "brenk_free": mc["brenk_free"],
                "pains_brenk_free": mc["pains_brenk_free"],
                "pains_alerts": mc["pains_alerts"], "brenk_alerts": mc["brenk_alerts"],
            })

    out_p = RES / "exp_medchem_cnn_audit_peaks.json"
    out_p.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "n_dock_cached": len(dock_map),
        "tables": out_tables,
        "champions_5seed_audit": champ_audit,
    }, indent=2) + "\n")
    print(f"Saved {out_p} ({len(out_tables)} tables, {len(champ_audit)} 5-seed champions) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
