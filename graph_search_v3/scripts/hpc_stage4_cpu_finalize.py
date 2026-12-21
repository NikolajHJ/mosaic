"""Stage 4 (Phase 3 – CPU-Only on -q hpc): Parse Batched Boltz-2 Outputs, ipSAE, Contact Jaccard & 3D Clash Audit.

Runs purely on CPU after the single batched `boltz predict <yaml_dir>/` GPU job finishes.
Writes canonical cache entries back into stage4_heldout/boltz_s42_cache/ so all downstream
scripts stay 100% compatible, and outputs the complete merged results JSON.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

WORK = Path("/work3/s224177/research_v3_20261218")
STAGE4 = WORK / "stage4_heldout"
BZ_CACHE = STAGE4 / "boltz_s42_cache"

sys.path.insert(0, str(WORK))
import hpc_stage4_crossexam as s4
import hpc_stage8_geom_pains_audit as s8


def harvest_case(cid: str, seq_len: int, boltz_out: Path) -> dict:
    case_dir = BZ_CACHE / cid
    rpath = case_dir / "heldout_boltz42.json"
    pred_dirs = list(boltz_out.glob(f"boltz_results_*/predictions/{cid}"))
    if pred_dirs:
        pdir = pred_dirs[0]
        aff_f = list(pdir.glob("affinity_*.json"))
        cnf_f = list(pdir.glob("confidence_*.json"))
        pae_f = list(pdir.glob("pae_*.npz"))
        pdb_f = list(pdir.glob("*_model_0.pdb"))
        if cnf_f and pdb_f:
            case_dir.mkdir(exist_ok=True, parents=True)
            dst_pred = case_dir / "pred" / "predictions" / cid
            dst_pred.mkdir(exist_ok=True, parents=True)
            for f in pdir.iterdir():
                if f.is_file():
                    shutil.copy2(f, dst_pred / f.name)
            ad = json.loads(aff_f[0].read_text()) if aff_f else {}
            cd = json.loads(cnf_f[0].read_text()) if cnf_f else {}
            ipsae = s4.compute_ipsae_from_pae(pae_f[0], seq_len) if pae_f else 0.0
            contacts, hbonds = s4.parse_pdb_contacts(pdb_f[0])
            out = {
                "status": "ok",
                "ipsae_s42": ipsae,
                "iptm_s42": round(float(cd.get("iptm", 0.0)), 4),
                "conf_s42": round(float(cd.get("confidence_score", 0.0)), 4),
                "aff_prob_s42": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
                "aff_val_s42": round(float(ad.get("affinity_pred_value", 9.0)), 3),
                "contacts": sorted(contacts),
                "hbonds": hbonds,
            }
            rpath.write_text(json.dumps(out, indent=2))
            return out
    if rpath.exists():
        return json.loads(rpath.read_text())
    return {"status": "failed", "reason": "missing_boltz_output"}


def main():
    batch_dir = Path(sys.argv[1])
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else (batch_dir / "stage4_batched_results.json")
    prep = json.loads((batch_dir / "cpu_prep.json").read_text())
    boltz_out = batch_dir / "boltz_out"

    # 1. Harvest all YAML-manifest items (both crystals & ligands) into BZ_CACHE
    for cid, meta in prep["yaml_manifest"].items():
        res = harvest_case(cid, int(meta["seq_len"]), boltz_out)
        print(f"  [HARVEST {cid}] status={res.get('status')} ipSAE={res.get('ipsae_s42')} ipTM={res.get('iptm_s42')} AffP={res.get('aff_prob_s42')}", flush=True)

    # 2. Load crystal reference contact sets
    ref_contacts = {}
    for t, rcid in prep["ref_cids"].items():
        rp = BZ_CACHE / rcid / "heldout_boltz42.json"
        if rp.exists():
            ref_contacts[t] = set(json.loads(rp.read_text()).get("contacts", []))
        else:
            ref_contacts[t] = set()

    # 3. Merge everything + run exact 3D Clash / Bond-Error audit
    results = []
    for it in prep["items"]:
        t = it["target"]
        smi = it["smi"]
        cid = it["case_id"]
        bz = harvest_case(cid, int(it["seq_len"]), boltz_out)
        cset = set(bz.get("contacts", []))
        rset = ref_contacts.get(t, set())
        jacc = round(len(cset & rset) / max(len(cset | rset), 1), 4) if rset else 0.0
        pdb = s8.find_pdb_for(t, smi)
        geom = s8.check_boltz2_pdb_geometry_clash(pdb, smi)
        row = {
            "method": it["method"],
            "label": it.get("label", f"{it['method']}_{t}_{it.get('start_id','')}"),
            "target": t,
            "start_id": it.get("start_id", ""),
            "smi": smi,
            **it["chem"],
            **it["gnina_2s"],
            "ipsae_s42": bz.get("ipsae_s42"),
            "iptm_s42": bz.get("iptm_s42"),
            "conf_s42": bz.get("conf_s42"),
            "aff_prob_s42": bz.get("aff_prob_s42"),
            "aff_val_s42": bz.get("aff_val_s42"),
            "pocket_jaccard_vs_crystal": jacc,
            "n_hbonds": len(bz.get("hbonds", [])),
            "top_hbonds": bz.get("hbonds", [])[:5],
            **geom,
        }
        results.append(row)
        print(
            f"  [FINAL] {row['label']:24s} ({t:4s}) | ipSAE={row['ipsae_s42']} ipTM={row['iptm_s42']} "
            f"AffP={row['aff_prob_s42']} AffV={row['aff_val_s42']} | Vina={row['vina_2s_mean']} CNN={row['cnn_score_2s']} "
            f"| PktJ={jacc} QED={row['qed']} SA={row['ertl_sa']} | 3D={row['geom_clash_pass']} P+B={row['pains_brenk_ok']}",
            flush=True,
        )

    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} finalized held-out results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
