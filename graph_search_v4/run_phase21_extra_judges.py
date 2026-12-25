"""Phase 21: Strictly Held-Out 3rd & 4th AF3-Class Judge Audit (OpenFold3 & Chai-1).

Evaluates our finalized Phase 12B-19 benchmark elites (`MolPAL-GP`, `Graph-GA`, `v410_1gp_dual`,
`MedChem-BRICS`, plus experimental crystal references) under completely unseen:
  - `OpenFold3` (`openfold3==0.5.1`, OpenBind-0 `of3-ob-2025-06-30-174k.pt`, local `.a3m` MSA, zero templates)
  - `Chai-1` (`chai-lab==0.6.1`, local `.aligned.pqt` MSA + ESM-2, zero templates)

Computes exact Dunbrack `pocket_ipSAE`, `ipTM`, `in_pocket_atom_frac`, official PoseBusters `PB75`,
`MMFF94` strain, crystal-normalized ratios (`elite / crystal`), and 4-way cross-model 3D ligand RMSD
across `Boltz-2`, `Protenix-Base`, `OpenFold3`, and `Chai-1`!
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
import oracles_v4 as orc
import oracles_extra_v4 as oex


DEFAULT_RESULT_SPECS = [
    # Seed 0 (4 core post-cutoff targets)
    ("S0", "36en", "phase12b_v410_36en/phase9_v47_oracle_scaling_final.json"),
    ("S0", "9o0z", "phase12b_v410_9o0z/phase9_v47_oracle_scaling_final.json"),
    ("S0", "21er", "phase13b_v411_21er/phase9_v47_oracle_scaling_final.json"),
    ("S0", "9tht", "phase14_v412_9tht/phase9_v47_oracle_scaling_final.json"),
    ("S0", "36en", "phase19c_v414_36en_s0/phase9_v47_oracle_scaling_final.json"),
    ("S0", "9o0z", "phase19d_v414_9o0z_s0/phase9_v47_oracle_scaling_final.json"),
    ("S0", "21er", "phase16b_v413_21er/phase9_v47_oracle_scaling_final.json"),
    ("S0", "9tht", "phase16d_v413_9tht/phase9_v47_oracle_scaling_final.json"),
    # Seed 1 (4 core post-cutoff targets)
    ("S1", "36en", "phase15a_s1_36en/phase9_v47_oracle_scaling_final.json"),
    ("S1", "9o0z", "phase15b_s1_9o0z/phase9_v47_oracle_scaling_final.json"),
    ("S1", "21er", "phase15c_s1_21er/phase9_v47_oracle_scaling_final.json"),
    ("S1", "9tht", "phase15d_s1_9tht/phase9_v47_oracle_scaling_final.json"),
    ("S1", "36en", "phase16a_v413_36en/phase9_v47_oracle_scaling_final.json"),
    ("S1", "9o0z", "phase16c_v413_9o0z/phase9_v47_oracle_scaling_final.json"),
    ("S1", "21er", "phase19e_v414_21er_s1/phase9_v47_oracle_scaling_final.json"),
    ("S1", "9tht", "phase19b_v414_9tht_s1/phase9_v47_oracle_scaling_final.json"),
    # Seed 2 (4 core post-cutoff targets)
    ("S2", "36en", "phase17a_s2_36en/phase9_v47_oracle_scaling_final.json"),
    ("S2", "9o0z", "phase17b_s2_9o0z/phase9_v47_oracle_scaling_final.json"),
    ("S2", "21er", "phase17c_s2_21er/phase9_v47_oracle_scaling_final.json"),
    ("S2", "9tht", "phase17d_s2_9tht/phase9_v47_oracle_scaling_final.json"),
    ("S2", "36en", "phase19a_v414_36en_s2/phase9_v47_oracle_scaling_final.json"),
    # DBMol benchmark targets (Seed 0)
    ("S0", "2p15full", "phase18a_v413_2p15/phase9_v47_oracle_scaling_final.json"),
    ("S0", "3zmefull", "phase18b_v413_3zme/phase9_v47_oracle_scaling_final.json"),
    # 2x-4x Budget scaling (36EN N=216, 324, 432) & External 7th Superfamily (4ZZN ERK2 Kinase)
    ("S0", "36en", "phase20b_v414_36en_n216/phase9_v47_oracle_scaling_final.json"),
    ("S0", "36en", "phase20c_v414_36en_n432/phase9_v47_oracle_scaling_final.json"),
    ("S0", "4zzn", "phase20a_v414_4zzn_ext/phase9_v47_oracle_scaling_final.json"),
    # Phase 22A (v4.15 in-loop Co-Folded GNINA on 9O0Z & 36EN)
    ("S0", "9o0z", "phase22a_9o0z_s0_cfgnina/phase22_v415_final.json"),
    ("S0", "36en", "phase22a_36en_s0_cfgnina/phase22_v415_final.json"),
]

CANONICAL_ARM_MAP = {
    "crystal": "crystal",
    "molpal_dual_v410_N108_1s": "MolPAL-GP",
    "ga_dual_v410_N108_1s": "Graph-GA",
    "v410_1gp_dual_N108_1s": "v410_1gp_dual",
    "v413_medchem_brics_N108_1s": "MedChem-BRICS",
    "v414_medchem_brics_N108_1s": "MedChem-BRICS",
    "v414_medchem_brics_N216_1s": "MedChem-BRICS-2x",
    "v414_medchem_brics_N324_1s": "MedChem-BRICS-3x",
    "v414_medchem_brics_N432_1s": "MedChem-BRICS-4x",
    "v415_bz_px_cfgnina": "v415_cfGNINA",
}


def collect_audit_rows(
    root_dir: Path,
    targets_filter: set[str] | None = None,
    seeds_filter: set[str] | None = None,
) -> list[dict]:
    """Collect deduplicated `(seed, target, paradigm, rank)` rows from finalized Phase 12B-19 JSONs.

    Where both `v4.13` and `v4.14` `MedChem-BRICS` exist for the same `(seed, target)` (e.g. `36en S2`),
    keeps the later upgraded `v4.14` run cleanly.
    """
    by_slot: dict[tuple[str, str, str], list[dict]] = {}
    for sd, tgt, rel in DEFAULT_RESULT_SPECS:
        if targets_filter and tgt not in targets_filter:
            continue
        if seeds_filter and sd not in seeds_filter:
            continue
        fp = root_dir / rel
        if not fp.exists():
            continue
        data = json.loads(fp.read_text())
        grouped: dict[str, list[dict]] = defaultdict(list)
        for ev in data.get("evaluations", []):
            if ev.get("target") != tgt:
                continue
            raw_arm = ev.get("arm", "")
            canon = CANONICAL_ARM_MAP.get(raw_arm)
            if not canon:
                continue
            grouped[canon].append({
                "seed": sd if canon != "crystal" else "REF",
                "target": tgt,
                "paradigm": canon,
                "source_arm": raw_arm,
                "source_phase": Path(rel).parent.name,
                "rank": int(ev.get("rank", 0)),
                "smi": ev["smi"],
                "bz_msa_ipsae": ev.get("msa_bz_ipsae"),
                "bz_msa_aff_prob": ev.get("msa_bz_aff_prob"),
                "px_msa_pkt_ipsae": ev.get("px_msa_pkt_ipsae"),
                "vina_2s_mean": ev.get("vina_2s_mean"),
                "cnn_score_2s": ev.get("cnn_score_2s"),
                "ertl_sa": ev.get("ertl_sa"),
                "qed": ev.get("qed"),
            })
        for canon, rows in grouped.items():
            slot_sd = "REF" if canon == "crystal" else sd
            rows.sort(key=lambda r: r["rank"])
            by_slot[(slot_sd, tgt, canon)] = rows

    out: list[dict] = []
    for key in sorted(by_slot.keys()):
        out.extend(by_slot[key])
    return out


def _index_existing_structures(root_dir: Path, targets: set[str]) -> tuple[dict[tuple[str, str], Path], dict[tuple[str, str], Path]]:
    """Index existing Boltz-2 (+MSA, sd42) PDBs and Protenix-Base (+MSA, sd17) mmCIFs for 4-way 3D RMSD."""
    bz_map: dict[str, Path] = {}
    px_map: dict[str, Path] = {}
    for pdir in sorted(root_dir.glob("phase*")):
        if not pdir.is_dir():
            continue
        for sub_bz in ("heldout_bz_msa", "eval_bz_msa"):
            bz_dir = pdir / sub_bz
            if bz_dir.exists():
                for p in bz_dir.rglob("*_model_0.pdb"):
                    cid = p.name.replace("_model_0.pdb", "")
                    if cid not in bz_map:
                        bz_map[cid] = p
        for px_dir in list(pdir.glob("heldout_px_msa_c*")) + ([pdir / "eval_px_msa"] if (pdir / "eval_px_msa").exists() else []):
            for p in px_dir.rglob("*_sample_0.cif"):
                nm = p.name.replace("_sample_0.cif", "")
                if nm not in px_map:
                    px_map[nm] = p
    return bz_map, px_map


def _bz_msa_cid(target: str, smi: str, seed: int = 42) -> str:
    mt = f"msa_blind_r3_s50_sd{seed}"
    return f"{target}_mb_{hashlib.sha256(f'{mt}:{target}:{smi}'.encode()).hexdigest()[:16]}"


def _px_msa_nm(target: str, smi: str) -> str:
    h = hashlib.sha256(f"protenix_base_default_v1.0.0:c4:s25:sd17:msa:{target}:{smi}".encode()).hexdigest()[:14]
    return f"{target}_{h}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["openfold3", "chai1"], required=True)
    ap.add_argument("--root-dir", type=Path, required=True, help="HPC research_v4 root containing phase* dirs")
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--targets", type=str, default="36en,9o0z,21er,9tht,2p15full,3zmefull,4zzn")
    ap.add_argument("--seeds", type=str, default="S0,S1,S2")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-size", type=int, default=24)
    ap.add_argument("--compute-rmsd", action="store_true")
    args = ap.parse_args()

    t_set = {x.strip() for x in args.targets.split(",") if x.strip()}
    s_set = {x.strip() for x in args.seeds.split(",") if x.strip()}
    rows = collect_audit_rows(args.root_dir, targets_filter=t_set, seeds_filter=s_set)
    present_targets = sorted({r["target"] for r in rows})
    roots = [Path(p.strip()) for p in args.fix_dirs.split(":") if p.strip()]
    assets = {t: orc.load_target_asset(roots[0], t, extra_roots=roots[1:]) for t in present_targets}

    uniq_pairs: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for r in rows:
        pair = (r["target"], r["smi"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            k = f"{r['target']}_{hashlib.sha256(r['smi'].encode()).hexdigest()[:12]}"
            uniq_pairs.append((k, r["target"], r["smi"]))

    print(
        f"[PHASE 21 {args.model.upper()}] {len(rows)} eval rows -> {len(uniq_pairs)} unique (target, smi) complexes "
        f"across targets={present_targets} seeds={sorted(s_set)}",
        flush=True,
    )

    score_map: dict[tuple[str, str], dict] = {}
    for ci in range(0, len(uniq_pairs), args.chunk_size):
        chunk = uniq_pairs[ci:ci + args.chunk_size]
        if args.model == "openfold3":
            res = oex.score_openfold3_batch(
                chunk, assets, args.work_dir / f"of3_c{ci:03d}",
                cache_dir=args.cache_dir, msa_dir=args.msa_dir,
                recycles=args.recycles, diffusion_steps=args.steps, seed=args.seed,
                compute_strain=True,
            )
        else:
            res = oex.score_chai1_batch(
                chunk, assets, args.work_dir / f"chai1_c{ci:03d}",
                cache_dir=args.cache_dir,
                trunk_recycles=args.recycles, diff_timesteps=args.steps, seed=args.seed,
                compute_strain=True,
            )
        for k, t, smi in chunk:
            score_map[(t, smi)] = res.get(k, {})

        # Periodic checkpoint write so partial results are never lost
        _save_report(rows, score_map, assets, args, bz_map=None, px_map=None)

    bz_map, px_map = _index_existing_structures(args.root_dir, set(present_targets)) if args.compute_rmsd else (None, None)
    _save_report(rows, score_map, assets, args, bz_map=bz_map, px_map=px_map, print_summary=True)


def _save_report(
    rows: list[dict],
    score_map: dict[tuple[str, str], dict],
    assets: dict[str, dict],
    args: argparse.Namespace,
    bz_map: dict[str, Path] | None = None,
    px_map: dict[str, Path] | None = None,
    print_summary: bool = False,
) -> None:
    out_rows = []
    for r in rows:
        t, smi = r["target"], r["smi"]
        sc = score_map.get((t, smi), {})
        rec = {**r, args.model: sc}
        if sc.get("struct_path") and (bz_map is not None or px_map is not None):
            sp = Path(sc["struct_path"])
            a = assets[t]
            if r["paradigm"] == "crystal":
                rec["rmsd_vs_crystal"] = oex.compute_complex_ligand_rmsd(
                    sp, Path(a["pdb"]), smi, a["pocket_positions"], ref_sdf=Path(a["sdf"]),
                )
            if bz_map is not None:
                bz_p = bz_map.get(_bz_msa_cid(t, smi, 42)) or bz_map.get(_bz_msa_cid(t, smi, 101))
                if bz_p:
                    rec["rmsd_vs_bz_msa"] = oex.compute_complex_ligand_rmsd(sp, bz_p, smi, a["pocket_positions"])
            if px_map is not None:
                px_p = px_map.get(_px_msa_nm(t, smi))
                if px_p:
                    rec["rmsd_vs_px_msa"] = oex.compute_complex_ligand_rmsd(sp, px_p, smi, a["pocket_positions"])
        out_rows.append(rec)

    # Build summary by (target, paradigm) anchored to crystal
    ip_key = "of3_pocket_ipsae" if args.model == "openfold3" else "chai_pocket_ipsae"
    iptm_key = "of3_iptm" if args.model == "openfold3" else "chai_iptm"
    st_key = "of3_status" if args.model == "openfold3" else "chai_status"

    summary: dict[str, dict[str, dict]] = defaultdict(dict)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in out_rows:
        grouped[(rec["target"], rec["paradigm"])].append(rec)

    cryst_anchor: dict[str, float] = {}
    for (t, p), rs in grouped.items():
        if p == "crystal":
            vs = [r[args.model].get(ip_key) for r in rs if r[args.model].get(st_key) == "ok" and r[args.model].get(ip_key) is not None]
            if vs:
                cryst_anchor[t] = float(statistics.mean(vs))

    for (t, p), rs in sorted(grouped.items()):
        ok_rs = [r for r in rs if r[args.model].get(st_key) == "ok"]
        if not ok_rs:
            continue
        def _m(k):
            vs = [r[args.model].get(k) for r in ok_rs if r[args.model].get(k) is not None]
            return round(statistics.mean(vs), 4) if vs else None
        def _rm(field):
            vs = [r.get(field, {}).get("lig_rmsd_A") for r in ok_rs if r.get(field, {}).get("rmsd_ok")]
            return round(statistics.mean(vs), 2) if vs else None
        pkt_ip = _m(ip_key)
        anc = cryst_anchor.get(t)
        pb_vals = [1.0 if r[args.model].get("geom_pb_pass") else 0.0 for r in ok_rs]
        summary[t][p] = {
            "n": len(ok_rs),
            "pocket_ipsae": pkt_ip,
            "pct_crystal": round(100.0 * pkt_ip / anc, 1) if (pkt_ip is not None and anc and anc > 0.01) else None,
            "iptm": _m(iptm_key),
            "fold_score": _m("fold_score"),
            "in_pocket_frac": _m("in_pocket_atom_frac"),
            "pb75": round(statistics.mean(pb_vals), 2),
            "mmff_strain": _m("mmff_strain_kcal"),
            "rmsd_vs_bz_A": _rm("rmsd_vs_bz_msa"),
            "rmsd_vs_px_A": _rm("rmsd_vs_px_msa"),
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "model": args.model,
        "recycles": args.recycles,
        "steps": args.steps,
        "seed": args.seed,
        "summary_by_target": summary,
        "records": out_rows,
    }, indent=2))
    tmp.replace(args.out_json)

    if print_summary:
        print(f"\n================ PHASE 21 UNSEEN JUDGE SUMMARY: {args.model.upper()} ================", flush=True)
        for t in sorted(summary.keys()):
            print(f"\n--- {t.upper()} (crystal anchor {ip_key}={cryst_anchor.get(t)}) ---", flush=True)
            for p in ("crystal", "MolPAL-GP", "Graph-GA", "v410_1gp_dual", "MedChem-BRICS", "MedChem-BRICS-2x", "MedChem-BRICS-3x", "MedChem-BRICS-4x", "v415_cfGNINA"):
                s = summary[t].get(p)
                if not s:
                    continue
                print(
                    f"  {p:16s} (n={s['n']:2d}) | pktIP={s['pocket_ipsae']:.3f} ({str(s['pct_crystal']):>5s}% cryst) "
                    f"ipTM={s['iptm']:.3f} inP={s['in_pocket_frac']:.2f} PB75={s['pb75']:.2f} "
                    f"dE={s['mmff_strain']} | rmsd_BZ={s['rmsd_vs_bz_A']}A rmsd_PX={s['rmsd_vs_px_A']}A",
                    flush=True,
                )


if __name__ == "__main__":
    main()
