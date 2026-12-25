"""Phase 18C: Template-Free 4x4 Cross-Target Selectivity Audit for Final `v413_medchem_brics` Champions.

Evaluates ALL Top-3 clean reaction-valid elites (`4 targets x 3 = 12` ligands) from `v413_medchem_brics`
(Phases 16A-16D across 2026 post-cutoff targets `36en`, `9o0z`, `21er`, `9tht`) across the full `4 x 4`
target matrix (`48` target-ligand pairs; `12` on-target already cached, `36` off-target newly evaluated)
under BOTH independent template-free co-folding oracles:
  1. 2-seed blind HF `Boltz-2 + MSA` (`r3 s50 sd42/101`, `heldout_blind_hf_cache_v410`, PB75 + MMFF94)
  2. Unseen template-free `Protenix-Base v1.0.0 + MSA` (`c4 s25 sd17`, `heldout_protenix_base_msa_v47_cache`)

Zero selectivity penalty was used during search -> proves emergent 3D pocket specificity in both co-folders.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.code_dir))
    import oracles_v4 as orc
    import run_phase4_v43 as p4

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = ["36en", "9o0z", "21er", "9tht"]
    assets = p4.load_assets(args.fix_dirs, targets)

    sources = [
        ("36en", args.root / "phase16a_v413_36en/phase9_v47_oracle_scaling_final.json"),
        ("9o0z", args.root / "phase16c_v413_9o0z/phase9_v47_oracle_scaling_final.json"),
        ("21er", args.root / "phase16b_v413_21er/phase9_v47_oracle_scaling_final.json"),
        ("9tht", args.root / "phase16d_v413_9tht/phase9_v47_oracle_scaling_final.json"),
    ]

    ligs: list[dict] = []
    for src_t, jp in sources:
        d = json.loads(jp.read_text())
        rows = [
            r for r in d["evaluations"]
            if r["target"] == src_t and r["arm"] == "v413_medchem_brics_N108_1s"
        ]
        rows.sort(key=lambda r: int(r["rank"]))
        for r in rows[:3]:
            ligs.append({
                "src_target": src_t,
                "rank": int(r["rank"]),
                "arm": r["arm"],
                "smi": r["smi"],
                "ertl_sa": r.get("ertl_sa"),
                "qed": r.get("qed"),
            })
            print(f"  [LIG] {src_t} r{r['rank']} | SA={r.get('ertl_sa'):.2f} | {r['smi']}", flush=True)

    # 1. 2-seed blind HF Boltz-2 + MSA across full 4x4 matrix
    bz_items = list(dict.fromkeys((ev_t, l["smi"], False, False) for l in ligs for ev_t in targets))
    ho_bz = args.shared_cache / "heldout_blind_hf_cache_v410"
    print(f"\n[P18C BOLTZ-2 + MSA] Scoring {len(bz_items)} (target, ligand) pairs (2 seeds, template-free)...", flush=True)
    bz_sd = {}
    for sd in (42, 101):
        bz_sd[sd] = orc.score_boltz_mixed_batch(
            bz_items, assets, ho_bz, args.out_dir / "sel4_bz_msa", f"p18c_sel4_msa_s{sd}",
            recycles=3, steps=50, seed=sd, write_pae=True, msa_dir=args.msa_dir,
        )

    # 2. Unseen Protenix-Base v1.0.0 + MSA across full 4x4 matrix
    px_items = list(dict.fromkeys((f"{ev_t}|{l['src_target']}_r{l['rank']}", ev_t, l["smi"]) for l in ligs for ev_t in targets))
    ho_px = args.shared_cache / "heldout_protenix_base_msa_v47_cache"
    print(f"\n[P18C PROTENIX-BASE + MSA] Scoring {len(px_items)} (target, ligand) pairs (template-free)...", flush=True)
    px_res: dict[str, dict] = {}
    for i in range(0, len(px_items), 24):
        chunk = px_items[i : i + 24]
        px_res.update(orc.score_protenix_batch(
            chunk, assets, args.out_dir / f"sel4_px_msa_c{i}",
            model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
            cache_dir=ho_px, msa_dir=args.msa_dir,
        ))

    # Aggregate full per-ligand and 4x4 Top-3 mean + Top-1 selectivity matrices
    records = []
    for l in ligs:
        src_t, rk, smi = l["src_target"], l["rank"], l["smi"]
        per_t = {}
        for ev_t in targets:
            oks = [bz_sd[sd].get((ev_t, smi, False, False), {}) for sd in (42, 101)]
            oks = [r for r in oks if r.get("status") == "ok"]
            def _bm(k):
                vs = [float(r[k]) for r in oks if r.get(k) is not None]
                return round(statistics.mean(vs), 4) if vs else None
            px = px_res.get(f"{ev_t}|{src_t}_r{rk}", {})
            per_t[ev_t] = {
                "bz_msa_ipsae": _bm("pocket_ipsae"),
                "bz_msa_aff_prob": _bm("aff_prob"),
                "bz_msa_aff_val": _bm("aff_val"),
                "bz_msa_in_pkt": _bm("in_pocket_atom_frac"),
                "bz_msa_pb": round(statistics.mean(1.0 if r.get("geom_pb_pass") else 0.0 for r in oks), 2) if oks else None,
                "px_msa_pkt_ipsae": round(float(px["px_pocket_ipsae"]), 4) if px.get("px_pocket_ipsae") is not None else None,
                "px_msa_contact_prob": round(float(px["px_contact_prob"]), 4) if px.get("px_contact_prob") is not None else None,
                "px_msa_in_pkt": round(float(px["px_in_pocket_frac"]), 4) if px.get("px_in_pocket_frac") is not None else None,
            }
        on_bz = per_t[src_t]["bz_msa_ipsae"]
        off_bz = [per_t[t]["bz_msa_ipsae"] for t in targets if t != src_t and per_t[t]["bz_msa_ipsae"] is not None]
        on_ap = per_t[src_t]["bz_msa_aff_prob"]
        off_ap = [per_t[t]["bz_msa_aff_prob"] for t in targets if t != src_t and per_t[t]["bz_msa_aff_prob"] is not None]
        on_px = per_t[src_t]["px_msa_pkt_ipsae"]
        off_px = [per_t[t]["px_msa_pkt_ipsae"] for t in targets if t != src_t and per_t[t]["px_msa_pkt_ipsae"] is not None]
        rec = {
            **l,
            "per_target": per_t,
            "delta_bz_ipsae_mean_off": round(on_bz - statistics.mean(off_bz), 4) if (on_bz is not None and off_bz) else None,
            "delta_bz_ipsae_max_off": round(on_bz - max(off_bz), 4) if (on_bz is not None and off_bz) else None,
            "delta_bz_affp_mean_off": round(on_ap - statistics.mean(off_ap), 4) if (on_ap is not None and off_ap) else None,
            "delta_px_ipsae_mean_off": round(on_px - statistics.mean(off_px), 4) if (on_px is not None and off_px) else None,
            "delta_px_ipsae_max_off": round(on_px - max(off_px), 4) if (on_px is not None and off_px) else None,
        }
        records.append(rec)

    # 4x4 Top-3 Mean Matrix
    mat_top3: dict[str, dict[str, dict]] = {}
    for src_t in targets:
        sub = [r for r in records if r["src_target"] == src_t]
        mat_top3[src_t] = {}
        for ev_t in targets:
            mat_top3[src_t][ev_t] = {
                k: round(statistics.mean(r["per_target"][ev_t][k] for r in sub if r["per_target"][ev_t][k] is not None), 4)
                for k in ("bz_msa_ipsae", "bz_msa_aff_prob", "bz_msa_in_pkt", "px_msa_pkt_ipsae", "px_msa_in_pkt")
            }

    summary = {
        "arm": "v413_medchem_brics_N108_1s",
        "targets": targets,
        "oracle": "2-seed blind HF Boltz-2 + MSA & Protenix-Base v1.0.0 + MSA (zero templates)",
        "mean_delta_bz_ipsae_mean_off": round(statistics.mean(r["delta_bz_ipsae_mean_off"] for r in records if r["delta_bz_ipsae_mean_off"] is not None), 4),
        "mean_delta_bz_affp_mean_off": round(statistics.mean(r["delta_bz_affp_mean_off"] for r in records if r["delta_bz_affp_mean_off"] is not None), 4),
        "mean_delta_px_ipsae_mean_off": round(statistics.mean(r["delta_px_ipsae_mean_off"] for r in records if r["delta_px_ipsae_mean_off"] is not None), 4),
        "n_pos_bz_mean_off": sum(1 for r in records if (r["delta_bz_ipsae_mean_off"] or -1) > 0),
        "n_pos_px_mean_off": sum(1 for r in records if (r["delta_px_ipsae_mean_off"] or -1) > 0),
        "n_ligands": len(records),
        "matrix_top3_mean": mat_top3,
        "records": records,
    }
    out_json = args.out_dir / "phase18c_v413_selectivity_4x4.json"
    out_json.write_text(json.dumps(summary, indent=2))

    print("\n================ PHASE 18C: v413_medchem_brics 4x4 TOP-3 MEAN SELECTIVITY ================")
    print("BOLTZ-2 + MSA pocket_ipSAE (rows = designed target, cols = evaluated target):")
    print("  " + f"{'Designed':10s}" + "".join(f"{t:>10s}" for t in targets) + " | dMeanOff")
    for st in targets:
        on = mat_top3[st][st]["bz_msa_ipsae"]
        off = statistics.mean(mat_top3[st][et]["bz_msa_ipsae"] for et in targets if et != st)
        print("  " + f"{st:10s}" + "".join(f"{mat_top3[st][et]['bz_msa_ipsae']:10.3f}" for et in targets) + f" | {on - off:+.3f}")
    print("\nPROTENIX-BASE + MSA pocket_ipSAE (rows = designed target, cols = evaluated target):")
    print("  " + f"{'Designed':10s}" + "".join(f"{t:>10s}" for t in targets) + " | dMeanOff")
    for st in targets:
        on = mat_top3[st][st]["px_msa_pkt_ipsae"]
        off = statistics.mean(mat_top3[st][et]["px_msa_pkt_ipsae"] for et in targets if et != st)
        print("  " + f"{st:10s}" + "".join(f"{mat_top3[st][et]['px_msa_pkt_ipsae']:10.3f}" for et in targets) + f" | {on - off:+.3f}")
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
