"""Phase 11B: Template-Free 6x6 Cross-Target Selectivity (v4.8/v4.9) & Cross-Paradigm Peer Audit.

Two decisive thesis benchmarks in one clean GPU run (ZERO experimental templates):
  1. Template-Free 6x6 Cross-Target Selectivity (`2-seed blind HF Boltz-2 + MSA`, `r3 s50`):
     Evaluates the Top-1 champions from both `v49_comp_dual` (hybrid GP-BO) and `v49_brics_dual`
     (pure reaction-constrained BRICS-GPBO, zero atom mutations) across 6 diverse targets
     (`2p15full`, `3zmefull`, `36en`, `9o0z`, plus `21er` and `9tht` from `v48_dual_msa` / `v47_brics_msa`)
     to verify on-target vs off-target selectivity (`dIpSAE > 0`, `dAffP > 0`) with zero off-target penalty.
  2. Apples-to-Apples Cross-Paradigm Unseen Oracle Audit (`Protenix Base v1.0.0 + MSA` + `2-seed Boltz-2 + MSA`):
     Reads peer `Stitching` (`st_ood_21er_*`, `st_ood_9o0z_*`), `VAE` (`vae_sgd_*`, `vae_hessian_*`),
     and `stage2_connected_*` candidates (read-only from `unified_benchmark_summary.json`) and evaluates
     them under the EXACT same unseen MSA-folded `Protenix Base v1.0.0` (`c4 s25 sd17`) and 2-seed
     template-free `Boltz-2 + MSA` (`r3 s50 sd42/101`) protocol used across Phases 8-11A.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import chem_v4 as cv4
import oracles_v4 as orc
import run_phase4_v43 as p4

SEL6_TARGETS = ["2p15full", "3zmefull", "36en", "9o0z", "21er", "9tht"]
PEER_TARGETS = ["21er", "9o0z", "2p15full"]


def _load_best_elite(json_path: Path, target: str, arm: str, *, prefer_clean_rank: bool = True) -> dict | None:
    if not json_path.exists():
        return None
    d = json.loads(json_path.read_text())
    rows = [r for r in d.get("evaluations", []) if r.get("target", "").lower() == target and r.get("arm") == arm]
    if not rows:
        return None
    rows.sort(key=lambda r: int(r.get("rank", 99)))
    if prefer_clean_rank:
        for r in rows:
            smi = r.get("smi") or r.get("smiles") or ""
            if smi and cv4.sanitize_legal_smiles(cv4.Chem.MolFromSmiles(smi)) != "":
                return r
    return rows[0]


def run_template_free_6x6_selectivity(
    out_dir: Path, root: Path, shared_cache: Path, msa_dir: Path, fix_dirs: str
) -> None:
    out_dir.mkdir(exist_ok=True, parents=True)
    assets = p4.load_assets(fix_dirs, SEL6_TARGETS)

    p9 = root / "phase9_v47/phase9_v47_oracle_scaling_final.json"
    p9b = root / "phase9b_v48/phase9_v47_oracle_scaling_final.json"
    p10a = root / "phase10a_v49/phase9_v47_oracle_scaling_final.json"
    p10b = root / "phase10b_v49/phase9_v47_oracle_scaling_final.json"
    p11s1 = root / "phase11a_s1_v492/phase9_v47_oracle_scaling_final.json"

    # Assemble Top-1 template-free champions for Hybrid (`v49_comp_dual` / `v48_dual_msa`) & Pure BRICS (`v49_brics_dual` / `v47_brics_msa`)
    specs = {
        "hybrid_dual_msa": [
            ("2p15full", p10b, "v49_comp_dual_N108_2s"),
            ("3zmefull", p10b, "v49_comp_dual_N108_2s"),
            ("36en", p10a, "v49_comp_dual_N108_2s"),
            ("9o0z", p11s1, "v49_comp_dual_N108_2s"),
            ("21er", p9b, "v48_dual_msa_N108_2s"),
            ("9tht", p9b, "v48_dual_msa_N108_2s"),
        ],
        "pure_brics_msa": [
            ("2p15full", p10b, "v49_brics_dual_N108_2s"),
            ("3zmefull", p10b, "v49_brics_dual_N108_2s"),
            ("36en", p11s1, "v49_brics_dual_N108_2s"),
            ("9o0z", p11s1, "v49_brics_dual_N108_2s"),
            ("21er", p9, "v47_brics_msa_N108_2s"),
            ("9tht", p9, "v47_brics_msa_N108_2s"),
        ],
    }

    ligs: list[tuple[str, str, str, str]] = []
    for ptag, rows in specs.items():
        for t, jp, arm in rows:
            rec = _load_best_elite(jp, t, arm)
            if rec:
                smi = rec.get("smi") or rec.get("smiles") or ""
                if smi:
                    ligs.append((ptag, t, arm, smi))
                    print(f"  [SEL6 LIG] {ptag:16s} {t:9s} ({arm:22s}) -> {smi}", flush=True)

    bz_items = list(dict.fromkeys(
        (ev_t, smi, False, False)
        for _, _, _, smi in ligs
        for ev_t in SEL6_TARGETS
    ))
    print(f"\n[P11B 6x6 TEMPLATE-FREE SELECTIVITY] Scoring {len(bz_items)} unique target-ligand pairs (2-seed HF Boltz-2 + MSA)...", flush=True)
    ho_bz_msa = shared_cache / "heldout_blind_hf_msa_cache"
    res_sd = {}
    for sd in (42, 101):
        res_sd[sd] = orc.score_boltz_mixed_batch(
            bz_items, assets, ho_bz_msa, out_dir / "sel6_bz_msa", f"p11b_sel6_msa_s{sd}",
            recycles=3, steps=50, seed=sd, write_pae=True, msa_dir=msa_dir,
        )

    summary = {"targets": SEL6_TARGETS, "oracle": "2-seed blind HF Boltz-2 + MSA (zero templates)", "paradigms": {}}
    for ptag in ("hybrid_dual_msa", "pure_brics_msa"):
        arm_ligs = [(src_t, arm, smi) for pt, src_t, arm, smi in ligs if pt == ptag]
        mat = {}
        d_ips, d_aps = [], []
        print(f"\n=== TEMPLATE-FREE 6x6 SELECTIVITY: {ptag.upper()} (2-seed Boltz-2 + MSA) ===", flush=True)
        for src_t, arm, smi in arm_ligs:
            row = {}
            for ev_t in SEL6_TARGETS:
                oks = [res_sd[sd].get((ev_t, smi, False, False), {}) for sd in (42, 101)]
                oks = [r for r in oks if r.get("status") == "ok"]
                def _m(f):
                    vs = [float(r[f]) for r in oks if r.get(f) is not None]
                    return round(statistics.mean(vs), 4) if vs else 0.0
                row[ev_t] = {
                    "ipsae": _m("ipsae"), "pocket_ipsae": _m("pocket_ipsae"),
                    "aff_prob": _m("aff_prob"), "aff_val": _m("aff_val"),
                    "in_pkt": _m("in_pocket_atom_frac"),
                }
            on_ip = row[src_t]["ipsae"]
            off_ip = statistics.mean(row[et]["ipsae"] for et in SEL6_TARGETS if et != src_t)
            on_ap = row[src_t]["aff_prob"]
            off_ap = statistics.mean(row[et]["aff_prob"] for et in SEL6_TARGETS if et != src_t)
            d_ips.append(on_ip - off_ip)
            d_aps.append(on_ap - off_ap)
            mat[src_t] = {
                "arm": arm, "smi": smi, "scores": row,
                "on_ipsae": round(on_ip, 4), "off_mean_ipsae": round(off_ip, 4), "d_ipsae": round(on_ip - off_ip, 4),
                "on_aff_prob": round(on_ap, 4), "off_mean_aff_prob": round(off_ap, 4), "d_aff_prob": round(on_ap - off_ap, 4),
            }
            print(
                f"  {src_t:9s} | on_ipSAE={on_ip:.3f} off={off_ip:.3f} dIpSAE={on_ip-off_ip:+.3f} | "
                f"on_AffP={on_ap:.3f} off={off_ap:.3f} dAffP={on_ap-off_ap:+.3f}",
                flush=True,
            )
        print(
            f"  --> MEAN {ptag}: pos_dIpSAE={sum(1 for x in d_ips if x > 0)}/{len(d_ips)} "
            f"(mean={statistics.mean(d_ips):+.3f}), pos_dAffP={sum(1 for x in d_aps if x > 0)}/{len(d_aps)} "
            f"(mean={statistics.mean(d_aps):+.3f})",
            flush=True,
        )
        summary["paradigms"][ptag] = mat

    out_p = out_dir / "phase11b_selectivity_6x6_msa.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved -> {out_p}", flush=True)


def run_peer_cross_paradigm_audit(
    out_dir: Path, peer_summary_path: Path, shared_cache: Path, msa_dir: Path, fix_dirs: str
) -> None:
    """Evaluate peer Stitching, VAE, and stage2 candidates (read-only) on unseen MSA-Protenix + 2-seed Boltz-2 MSA."""
    if not peer_summary_path.exists():
        print(f"[P11B PEERS] Skipping: {peer_summary_path} not found.", flush=True)
        return
    out_dir.mkdir(exist_ok=True, parents=True)
    assets = p4.load_assets(fix_dirs, PEER_TARGETS)
    u = json.loads(peer_summary_path.read_text())

    panel = []
    seen_key = set()
    for r in u.get("rows", []):
        t = str(r.get("target", "")).lower()
        grp = str(r.get("group") or "")
        smi = str(r.get("smiles") or "").strip()
        if t not in PEER_TARGETS or not smi:
            continue
        if not (grp.startswith("st_ood_") or grp.startswith("vae_") or grp.startswith("stage2_")):
            continue
        k = (t, grp, smi)
        if k in seen_key:
            continue
        seen_key.add(k)
        prof = cv4.medchem_profile(smi)
        panel.append({
            "key": f"{t}__{grp}__{hashlib.sha256(smi.encode()).hexdigest()[:10]}",
            "target": t, "group": grp, "smi": smi,
            "qed": prof.get("qed"), "ertl_sa": prof.get("ertl_sa"),
            "pains_brenk_ok": prof.get("pains_brenk_ok"),
            "orig_blind_ipsae": r.get("blind_ipsae"),
        })

    print(f"\n[P11B PEERS] Scoring {len(panel)} peer Stitching/VAE/Stage2 complexes under MSA-Protenix & 2-seed Boltz-2 + MSA...", flush=True)
    ho_px_msa = shared_cache / "heldout_protenix_base_msa_cache"
    ho_bz_msa = shared_cache / "heldout_blind_hf_msa_cache"

    px_items = list({it["key"]: (it["key"], it["target"], it["smi"]) for it in panel}.values())
    all_px: dict[str, dict] = {}
    for ci in range(0, len(px_items), 24):
        res = orc.score_protenix_batch(
            px_items[ci:ci + 24], assets, out_dir / f"peers_px_msa_c{ci}",
            model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
            cache_dir=ho_px_msa, msa_dir=msa_dir,
        )
        all_px.update(res)

    bz_items = list(dict.fromkeys((it["target"], it["smi"], False, False) for it in panel))
    bz_sd = {}
    for sd in (42, 101):
        bz_sd[sd] = orc.score_boltz_mixed_batch(
            bz_items, assets, ho_bz_msa, out_dir / "peers_bz_msa", f"p11b_peers_bz_s{sd}",
            recycles=3, steps=50, seed=sd, write_pae=True, msa_dir=msa_dir,
        )

    records = []
    by_tg = defaultdict(list)
    for it in panel:
        pxd = all_px.get(it["key"], {})
        oks = [bz_sd[sd].get((it["target"], it["smi"], False, False), {}) for sd in (42, 101)]
        oks = [r for r in oks if r.get("status") == "ok"]
        def _bm(f):
            vs = [float(r[f]) for r in oks if r.get(f) is not None]
            return round(statistics.mean(vs), 4) if vs else None
        rec = {
            **it,
            "bz_msa_ipsae": _bm("ipsae"),
            "bz_msa_aff_prob": _bm("aff_prob"),
            "bz_msa_aff_val": _bm("aff_val"),
            "bz_msa_in_pkt": _bm("in_pocket_atom_frac"),
            "bz_msa_pb": round(statistics.mean(1.0 if r.get("geom_pb_pass") else 0.0 for r in oks), 3) if oks else None,
            "px_msa_pkt_ipsae": pxd.get("px_pocket_ipsae"),
            "px_msa_contact_prob": pxd.get("px_contact_prob"),
            "px_msa_in_pkt": pxd.get("px_in_pocket_frac"),
            "px_msa_iptm": pxd.get("px_iptm"),
        }
        records.append(rec)
        by_tg[(it["target"], it["group"])].append(rec)

    print("\n=== PHASE 11B PEER CROSS-PARADIGM SUMMARY (UNSEEN MSA-PROTENIX & 2-SEED BOLTZ-2 MSA) ===", flush=True)
    for (t, grp), rs in sorted(by_tg.items()):
        def _av(f):
            vs = [float(x[f]) for x in rs if x.get(f) is not None]
            return statistics.mean(vs) if vs else float("nan")
        cln = 100.0 * sum(1 for x in rs if x.get("pains_brenk_ok")) / max(1, len(rs))
        print(
            f"  {t:8s} {grp:34s} (n={len(rs):2d}) | BZ_MSA={_av('bz_msa_ipsae'):.3f} (AffP={_av('bz_msa_aff_prob'):.3f}, PB={_av('bz_msa_pb'):.2f}) | "
            f"PX_MSA={_av('px_msa_pkt_ipsae'):.3f} (pxC={_av('px_msa_contact_prob'):.2f}, inP={_av('px_msa_in_pkt'):.2f}) | "
            f"SA={_av('ertl_sa'):.2f} Clean={cln:.0f}%",
            flush=True,
        )

    out_p = out_dir / "phase11b_peer_cross_paradigm_audit.json"
    out_p.write_text(json.dumps({"targets": PEER_TARGETS, "records": records}, indent=2))
    print(f"Saved -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sel6", "peers", "all"], default="all")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--peer-summary", type=Path, default=Path("/work3/s224177/baselines_bench_20261222/results/unified_benchmark_summary.json"))
    args = ap.parse_args()
    if args.mode in ("sel6", "all"):
        run_template_free_6x6_selectivity(args.out_dir, args.root, args.shared_cache, args.msa_dir, args.fix_dirs)
    if args.mode in ("peers", "all"):
        run_peer_cross_paradigm_audit(args.out_dir, args.peer_summary, args.shared_cache, args.msa_dir, args.fix_dirs)


if __name__ == "__main__":
    main()
