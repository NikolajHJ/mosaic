#!/usr/bin/env python3
"""Independent Full-3D OpenFold3 (+MSA) Co-Folding Oracle Evaluator for Representation Stitching.

Evaluates any panel JSON (`[{"target", "arm", "smiles", ...}]`) using AlQuraishi Lab's
OpenFold3 (`openbind-2025-06-30-174k`, Apache 2.0, strictly pre-2026 training cutoff)
in a single batched `run_openfold predict` call (zero per-molecule model reload overhead):
  - `of3_ipsae`         : exact Dunbrack bidirectional ipSAE from OpenFold3 PAE matrix (pae_cut=10 A)
  - `of3_pkt_ipsae`     : pocket-localized bidirectional ipSAE restricted to pocket.json residues
  - `of3_iptm`          : OpenFold3 interface pTM (ipTM)
  - `of3_ptm`           : OpenFold3 complex pTM
  - `of3_lig_plddt`     : mean ligand heavy-atom pLDDT (0..1)
  - `of3_ranking_score` : OpenFold3 sample_ranking_score
  - `of3_has_clash`     : OpenFold3 has_clash flag (0 or 1)
  - `of3_pkt_jacc_exp`  : 3D pocket-contact Jaccard (<= 4.0 A) vs experimental crystal PDB+SDF
  - `of3_pkt_occ`       : fraction of pocket.json residues within 4.5 A of predicted ligand
  - `of3_n_contacts`    : count of protein residues within 4.0 A of predicted ligand
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def get_fixture_dir(target: str) -> Path:
    froot = Path(os.environ.get("APTS_FIXTURES", "/opt/rep_stitching_20261220/fixtures"))
    for cand in [
        froot / "dbmol7-fixtures" / target,
        froot / target,
        froot / "brd4-benchmark-20261218" / "fixture" if target == "brd4" else Path("/nonexistent"),
    ]:
        if (cand / "pocket.json").exists():
            return cand
    raise FileNotFoundError(f"Could not find pocket.json for target={target} under {froot}")


def load_target_info(target: str) -> dict:
    fdir = get_fixture_dir(target)
    pj = json.loads((fdir / "pocket.json").read_text())
    seq = pj.get("protein_sequence") or pj.get("sequence")
    if "residues" in pj and isinstance(pj["residues"], list):
        ppos = [int(r["sequence_position"]) for r in pj["residues"]]
    else:
        ppos = [int(x) for x in (pj.get("pocket_residue_positions") or pj.get("pocket_positions") or [])]

    prot_p, sdf_p = fdir / "protein.pdb", fdir / "reference.sdf"
    exp_c = set(ppos)
    if prot_p.exists() and sdf_p.exists():
        lig = next((m for m in Chem.SDMolSupplier(str(sdf_p), removeHs=True) if m is not None), None)
        if lig is not None:
            conf = lig.GetConformer()
            lxyz = np.array(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                 for i in range(lig.GetNumAtoms())],
                dtype=np.float64,
            )
            res_order, res_idx_map, c_res = [], {}, set()
            for line in prot_p.read_text().splitlines():
                if not line.startswith("ATOM  "):
                    continue
                el = line[76:78].strip() or line[12:16].strip()[0]
                if el == "H":
                    continue
                key = (line[21].strip(), line[22:26].strip(), line[26].strip())
                if key not in res_idx_map:
                    res_idx_map[key] = len(res_order) + 1
                    res_order.append(key)
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                d2 = ((lxyz - np.array([x, y, z])) ** 2).sum(axis=1)
                if float(d2.min()) <= 16.0:
                    c_res.add(res_idx_map[key])
            if c_res:
                exp_c = c_res
    return {"seq": seq, "ppos": ppos, "exp_contacts": exp_c, "fdir": fdir}


def find_msa_a3m(msa_dir: Path | None, target: str) -> Path | None:
    if msa_dir is None or not msa_dir.exists():
        return None
    for name in [f"{target}.a3m", f"{target.upper()}.a3m", f"{target.lower()}.a3m"]:
        p = msa_dir / name
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def compute_ipsae_from_pae(pae: np.ndarray, n_protein: int, pae_cut: float = 10.0) -> float:
    if pae.shape[0] <= n_protein:
        return 0.0
    p2l = pae[:n_protein, n_protein:]
    l2p = pae[n_protein:, :n_protein]
    best = 0.0
    for mat in (p2l, l2p):
        for row in mat:
            m = row < pae_cut
            n0 = int(m.sum())
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(n0, 16) - 15) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (row[m] / d0) ** 2)))
            if val > best:
                best = val
    return round(best, 4)


def compute_pkt_ipsae_from_pae(pae: np.ndarray, n_protein: int, ppos_1based: list[int], pae_cut: float = 10.0) -> float:
    if pae.shape[0] <= n_protein or not ppos_1based:
        return 0.0
    pidx = np.array([p - 1 for p in ppos_1based if 0 <= p - 1 < n_protein], dtype=int)
    if len(pidx) == 0:
        return 0.0
    p2l = pae[pidx, n_protein:]
    l2p = pae[n_protein:, :][:, pidx]
    best = 0.0
    for mat in (p2l, l2p):
        for row in mat:
            m = row < pae_cut
            n0 = int(m.sum())
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(n0, 16) - 15) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (row[m] / d0) ** 2)))
            if val > best:
                best = val
    return round(best, 4)


def parse_cif_contacts_and_lig_plddt(
    cif_path: Path, ppos_1based: list[int], exp_contacts: set[int]
) -> tuple[float, float, int, float]:
    """Compute (pkt_jacc_exp <= 4.0A, pkt_occ <= 4.5A, n_contacts <= 4.0A, lig_plddt 0..1) from mmCIF."""
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    prot_res_coords: dict[int, list[np.ndarray]] = {}
    lig_coords: list[np.ndarray] = []
    lig_bfacs: list[float] = []
    for chain in model:
        cname = chain.name.strip()
        if cname == "A":
            for r_idx, res in enumerate(chain, start=1):
                pts = []
                for atom in res:
                    if atom.element.name != "H":
                        pts.append(np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64))
                if pts:
                    prot_res_coords[r_idx] = pts
        else:
            for res in chain:
                for atom in res:
                    if atom.element.name != "H":
                        lig_coords.append(np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64))
                        lig_bfacs.append(float(atom.b_iso))
    if not lig_coords or not prot_res_coords:
        return 0.0, 0.0, 0, 0.0
    lxyz = np.stack(lig_coords, axis=0)
    c40, c45 = set(), set()
    for r_idx, pts in prot_res_coords.items():
        pxyz = np.stack(pts, axis=0)
        d2 = ((pxyz[:, None, :] - lxyz[None, :, :]) ** 2).sum(axis=-1)
        md2 = float(d2.min())
        if md2 <= 16.0:
            c40.add(r_idx)
        if md2 <= 20.25:
            c45.add(r_idx)
    ppos_set = set(ppos_1based)
    jacc = len(c40 & exp_contacts) / max(1, len(c40 | exp_contacts))
    occ = len(c45 & ppos_set) / max(1, len(ppos_set))
    lig_plddt = float(np.mean(lig_bfacs)) if lig_bfacs else 0.0
    if lig_plddt > 1.5:
        lig_plddt /= 100.0
    return round(jacc, 4), round(occ, 4), len(c40), round(lig_plddt, 4)


def run_openfold3_batch(
    pairs: list[tuple[str, str]],
    tinfos: dict[str, dict],
    msa_dir: Path | None,
    seed: int,
    num_samples: int,
    ckpt_path: str | None,
    of3_bin: str,
    save_cif_dir: Path | None,
    low_mem: bool = False,
) -> dict[tuple[str, str], dict]:
    if not pairs:
        return {}
    work = Path(tempfile.mkdtemp(prefix="of3_audit_"))
    try:
        queries: dict[str, dict] = {}
        qid_map: dict[str, tuple[str, str]] = {}
        msa_alias_map: dict[str, str] = {}
        for idx, (t, smi) in enumerate(pairs):
            qid = f"q_{idx:04d}_{t}"
            tinfo = tinfos[t]
            msa_p = find_msa_a3m(msa_dir, t)
            prot_chain: dict = {
                "molecule_type": "protein",
                "chain_ids": ["A"],
                "sequence": tinfo["seq"],
            }
            if msa_p is not None:
                if t not in msa_alias_map:
                    # OpenFold3 selects main MSAs strictly by file stem in aln_order (e.g. colabfold_main)
                    md = work / f"msa_{t}"
                    md.mkdir(parents=True, exist_ok=True)
                    dst = md / "colabfold_main.a3m"
                    try:
                        os.symlink(msa_p.resolve(), dst)
                    except OSError:
                        shutil.copy2(msa_p, dst)
                    msa_alias_map[t] = str(dst)
                prot_chain["main_msa_file_paths"] = [msa_alias_map[t]]
            lig_chain: dict = {
                "molecule_type": "ligand",
                "chain_ids": ["B"],
                "smiles": smi,
            }
            queries[qid] = {
                "use_msas": msa_p is not None,
                "use_paired_msas": False,
                "use_main_msas": msa_p is not None,
                "chains": [prot_chain, lig_chain],
            }
            qid_map[qid] = (t, smi)

        qjson_p = work / "queries.json"
        qjson_p.write_text(json.dumps({"seeds": [seed], "queries": queries}, indent=2))

        presets = ["predict", "low_mem"] if low_mem else ["predict"]
        # Detect GPU compute capability so V100 (sm_70) uses fp32 (32-true) and disables
        # legacy Triton triangle kernels (which fail under PyTorch 2.6/2.7 Triton 3.2/3.3).
        sm = 0
        try:
            import torch
            if torch.cuda.is_available():
                maj, mn = torch.cuda.get_device_capability(0)
                sm = maj * 10 + mn
        except Exception:
            pass
        precision = os.environ.get("OF3_PRECISION", "bf16-mixed" if sm >= 80 else "32-true")
        use_triton = os.environ.get("OF3_USE_TRITON", "0") in ("1", "true", "True")
        runner_p = work / "runner.yml"
        runner_p.write_text(
            "pl_trainer_args:\n"
            "  accelerator: gpu\n"
            f"  precision: {precision}\n"
            "  devices: 1\n"
            "model_update:\n"
            f"  presets: {json.dumps(presets)}\n"
            "  custom:\n"
            "    settings:\n"
            "      memory:\n"
            "        eval:\n"
            f"          use_triton_triangle_kernels: {'true' if use_triton else 'false'}\n"
            "output_writer_settings:\n"
            "  structure_format: cif\n"
            "  full_confidence_output_format: npz\n"
            "  write_full_confidence_scores: true\n"
        )
        out_dir = work / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            of3_bin, "predict",
            "--query_json", str(qjson_p),
            "--runner_yaml", str(runner_p),
            "--num_diffusion_samples", str(num_samples),
            "--num_model_seeds", "1",
            "--use_msa_server", "False",
            "--use_templates", "False",
            "--cluster_environment", "local",
            "--output_dir", str(out_dir),
        ]
        if ckpt_path:
            cmd += ["--inference_ckpt_path", ckpt_path]

        env = os.environ.copy()
        env.setdefault("OPENFOLD_CACHE", "/opt/rep_stitching_20261220/caches/openfold3")
        print(f"[OF3] Running {len(pairs)} unique queries via {of3_bin} (seed={seed}, samples={num_samples}) ...", flush=True)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[OF3] WARNING: run_openfold exited rc={proc.returncode}\nSTDERR tail:\n{proc.stderr[-1200:]}", flush=True)

        results: dict[tuple[str, str], dict] = {}
        logged_shape = False
        if not any(out_dir.rglob("*_confidences_aggregated.json")):
            print(f"[OF3] WARNING: no *_confidences_aggregated.json found under {out_dir}. Sample files: {[str(p) for p in list(out_dir.rglob('*'))[:15]]}", flush=True)
            if proc.stdout:
                print(f"[OF3] STDOUT tail:\n{proc.stdout[-800:]}", flush=True)
            if proc.stderr:
                print(f"[OF3] STDERR tail:\n{proc.stderr[-800:]}", flush=True)
        for qid, (t, smi) in qid_map.items():
            tinfo = tinfos[t]
            n_prot = len(tinfo["seq"])
            qdir = out_dir / qid
            agg_files = sorted(qdir.rglob("*_confidences_aggregated.json")) if qdir.exists() else []
            # Select best sample if num_samples > 1 by sample_ranking_score
            best_res = None
            best_rank = -1e9
            for agg_p in agg_files:
                pref = str(agg_p)[: -len("_confidences_aggregated.json")]
                npz_p = Path(f"{pref}_confidences.npz")
                cif_p = Path(f"{pref}_model.cif")
                if not (npz_p.exists() and cif_p.exists()):
                    continue
                agg = json.loads(agg_p.read_text())
                conf = np.load(npz_p)
                pae = np.asarray(conf["pae"], dtype=np.float64)
                if not logged_shape:
                    print(f"[OF3] First query {qid}: n_prot={n_prot}, pae.shape={pae.shape}, keys={list(conf.keys())}", flush=True)
                    logged_shape = True
                ipsae = compute_ipsae_from_pae(pae, n_prot)
                pkt_ipsae = compute_pkt_ipsae_from_pae(pae, n_prot, tinfo["ppos"])
                pkt_jacc, pkt_occ, n_contacts, lig_plddt = parse_cif_contacts_and_lig_plddt(
                    cif_p, tinfo["ppos"], tinfo["exp_contacts"]
                )
                rk_score = float(agg.get("sample_ranking_score", 0.0))
                cand = {
                    "of3_ok": True,
                    "of3_ipsae": ipsae,
                    "of3_pkt_ipsae": pkt_ipsae,
                    "of3_iptm": round(float(agg.get("iptm", 0.0)), 4),
                    "of3_ptm": round(float(agg.get("ptm", 0.0)), 4),
                    "of3_lig_plddt": lig_plddt,
                    "of3_ranking_score": round(rk_score, 4),
                    "of3_has_clash": int(bool(agg.get("has_clash", 0))),
                    "of3_pkt_jacc_exp": pkt_jacc,
                    "of3_pkt_occ": pkt_occ,
                    "of3_n_contacts": n_contacts,
                    "_cif_tmp": cif_p,
                }
                if rk_score > best_rank:
                    best_rank = rk_score
                    best_res = cand

            if best_res is None:
                results[(t, smi)] = {"of3_ok": False, "of3_err": f"missing_output_in_{qdir}"}
            else:
                cif_tmp = best_res.pop("_cif_tmp")
                saved_cif = None
                if save_cif_dir is not None and cif_tmp.exists():
                    save_cif_dir.mkdir(parents=True, exist_ok=True)
                    k = hashlib.sha256(f"{t}:{smi}".encode()).hexdigest()[:14]
                    dst = save_cif_dir / f"{t}_{k}_of3_model.cif"
                    shutil.copy2(cif_tmp, dst)
                    saved_cif = str(dst)
                best_res["of3_cif"] = saved_cif
                results[(t, smi)] = best_res
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--msa-dir", default=os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--ckpt-path", default=os.environ.get("OPENFOLD3_CKPT", "/opt/rep_stitching_20261220/caches/openfold3/of3-ob-2025-06-30-174k.pt"))
    ap.add_argument("--of3-bin", default=os.environ.get("OPENFOLD3_BIN", "/opt/venv-of3/bin/run_openfold"))
    ap.add_argument("--save-cif-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=64, help="Queries per run_openfold invocation for incremental checkpointing")
    ap.add_argument("--low-mem", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    panel = json.loads(Path(args.panel_json).read_text())
    msa_dir = Path(args.msa_dir) if args.msa_dir else None
    save_cif_dir = Path(args.save_cif_dir) if args.save_cif_dir else None
    ckpt_path = args.ckpt_path if (args.ckpt_path and Path(args.ckpt_path).exists()) else None

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str], dict] = {}
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            for r in prev.get("rows", []):
                if r.get("of3_ok"):
                    cache[(r["target"].lower(), r["smiles"])] = {
                        k: v for k, v in r.items() if k.startswith("of3_")
                    }
        except Exception:
            pass

    tinfos: dict[str, dict] = {}
    todo: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in panel:
        t = row["target"].lower()
        s = row["smiles"]
        if t not in tinfos:
            tinfos[t] = load_target_info(t)
        if (t, s) not in seen:
            seen.add((t, s))
            if (t, s) not in cache:
                todo.append((t, s))

    print(f"[OF3 AUDIT] panel={len(panel)} rows | uniq={len(seen)} | todo={len(todo)} | cached={len(seen)-len(todo)} | msa_dir={msa_dir}", flush=True)

    for b0 in range(0, len(todo), max(1, args.batch_size)):
        chunk = todo[b0 : b0 + max(1, args.batch_size)]
        res_map = run_openfold3_batch(
            chunk, tinfos, msa_dir, args.seed, args.num_samples,
            ckpt_path, args.of3_bin, save_cif_dir, low_mem=args.low_mem,
        )
        cache.update(res_map)
        n_ok = sum(1 for v in res_map.values() if v.get("of3_ok"))
        print(f"  [OF3 CHUNK {b0+len(chunk)}/{len(todo)}] ok={n_ok}/{len(chunk)} elapsed={time.time()-t0:.1f}s", flush=True)

    out_rows = []
    for row in panel:
        t = row["target"].lower()
        s = row["smiles"]
        out_rows.append({**row, **cache.get((t, s), {"of3_ok": False})})

    summary: dict[str, dict] = {}
    groups: dict[str, list[dict]] = {}
    for r in out_rows:
        g = f"{r['target'].upper()}::{r.get('arm', 'unknown')}"
        groups.setdefault(g, []).append(r)

    print("\n=== OPENFOLD3 (+MSA) SUMMARY ===", flush=True)
    for g, rs in sorted(groups.items()):
        ok_rs = [r for r in rs if r.get("of3_ok")]
        if not ok_rs:
            summary[g] = {"n": len(rs), "n_ok": 0}
            continue
        cf_rs = [r for r in ok_rs if r.get("of3_has_clash", 0) == 0]
        rec = {
            "n": len(rs),
            "n_ok": len(ok_rs),
            "cf_rate": round(100.0 * len(cf_rs) / len(ok_rs), 1),
            "of3_ipsae_mean": round(statistics.mean(r["of3_ipsae"] for r in ok_rs), 4),
            "of3_ipsae_max": round(max(r["of3_ipsae"] for r in ok_rs), 4),
            "of3_pkt_ipsae_mean": round(statistics.mean(r["of3_pkt_ipsae"] for r in ok_rs), 4),
            "of3_iptm_mean": round(statistics.mean(r["of3_iptm"] for r in ok_rs), 4),
            "of3_lig_plddt_mean": round(statistics.mean(r["of3_lig_plddt"] for r in ok_rs), 4),
            "of3_pkt_jacc_mean": round(statistics.mean(r["of3_pkt_jacc_exp"] for r in ok_rs), 4),
            "of3_pkt_occ_mean": round(statistics.mean(r["of3_pkt_occ"] for r in ok_rs), 4),
        }
        summary[g] = rec
        print(
            f"  {g:58s} n={rec['n_ok']}/{rec['n']} | OF3_ipSAE={rec['of3_ipsae_mean']:.4f} "
            f"(max {rec['of3_ipsae_max']:.3f}) | pkt={rec['of3_pkt_ipsae_mean']:.3f} "
            f"| ipTM={rec['of3_iptm_mean']:.3f} | pLDDT={rec['of3_lig_plddt_mean']:.3f} "
            f"| PJ={rec['of3_pkt_jacc_mean']:.3f} | occ={rec['of3_pkt_occ_mean']:.2f} | CF={rec['cf_rate']:.0f}%",
            flush=True,
        )

    out_p.write_text(json.dumps({
        "config": {
            "seed": args.seed,
            "num_samples": args.num_samples,
            "msa_dir": str(msa_dir) if msa_dir else None,
            "ckpt_path": ckpt_path,
        },
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
        "rows": out_rows,
    }, indent=2))
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
