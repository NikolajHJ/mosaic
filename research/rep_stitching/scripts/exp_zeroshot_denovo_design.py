"""Stream 6: Zero-Shot Cross-Protein De Novo Ligand Design (0 Target Anchors for the Stitcher!).

Tests the breakthrough discovery from Stream 1 (99.17% LOPO Zero-Shot R@1 across 8 unseen proteins):
Can a SINGLE universal stitcher trained ONLY on 7 other proteins — with ZERO (0) paired anchors on the held-out
target protein — actually generate high-affinity, drug-like de novo binders for a brand-new pocket?

Compares 3 strictly fair zero-gallery LC16 arms across 4 diverse targets (BRD4, 2P15, 2IOK, 3A2I):
  1. LOPO_ZeroShot_64steer  : Universal stitcher trained ONLY on the 7 OTHER proteins (0 stitcher anchors on target!).
                              Uses only 64 random molecules on the target to estimate unsupervised mean-centering
                              and steering direction (24x cheaper than 1,536 anchors!).
  2. LOPO_ZeroShot_FullSteer: Same 0-anchor universal stitcher (trained ONLY on the 7 OTHER proteins), using full
                              target steering direction (isolates exact bridge transfer gap!).
  3. Target_Oracle_1536     : Standard target-specific stitcher trained on 1,536 target anchors + full steering.

Evaluates every generated strictly novel candidate with REAL GNINA (--cnn_scoring rescore: Vina, CNNscore, CNNaff),
QED, SA, and exports a clean 32-molecule Boltz-2 verification panel (4 targets x top 4 LOPO_ZeroShot_64steer vs top 4 Target_Oracle).
"""
import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from diag1_vae_decoder_ceiling import safe_encode_selfies
from dock_pilot1_vina import dock_one
from exp_cross_protein_zeroshot import extract_universal_views
from pilot2_hallucinate_stitch import fit_whitened_direction
from pilot4_boltz2_guided_embed_opt import decode_lc
from train_selfies_vae import SelfiesVAE

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
ALL_TARGETS = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]


def steer_and_decode(Z_pool, steer_scores, bridge_fn, vae, vocab, tok2id, max_len, exclude_smis, n_starts=24):
    """Uniform continuous steering in frozen Protenix universal feature space -> bridge -> zero-gallery LC16."""
    # Exact dual Ridge steering direction directly in whitened Z_pool (handles N=64 or N=1,536 cleanly!)
    Z_c = (Z_pool - Z_pool.mean(0, keepdim=True)).double()
    y_c = torch.tensor(steer_scores, dtype=torch.float64)
    y_c = (y_c - y_c.mean()) / y_c.std().clamp_min(1e-8)
    K = Z_c @ Z_c.T
    lam = max(float(K.diag().mean().item()) * 0.25, 1e-3)
    alpha = torch.linalg.solve(K + lam * torch.eye(len(Z_c), dtype=torch.float64), y_c)
    z_dir = F.normalize((Z_c.T @ alpha).float(), dim=0)
    top_idx = np.argsort(-steer_scores)[:n_starts]
    alphas = [0.45, 0.70, 0.95, 1.20]
    Z_pts = []
    for k, idx in enumerate(top_idx):
        a = alphas[k % len(alphas)]
        Z_pts.append(F.normalize(Z_pool[idx : idx + 1] + a * z_dir.unsqueeze(0), dim=1))
    Z_opt = torch.cat(Z_pts, dim=0)
    Z_vae = bridge_fn(Z_opt).float()
    smis = decode_lc(vae, vocab, tok2id, max_len, Z_vae, k_samples=16, temp=0.62)

    valid_novel, seen = [], set()
    n_valid, n_over = 0, 0
    for s in smis:
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None or mol.GetNumHeavyAtoms() < 10:
            continue
        if mol.GetNumHeavyAtoms() > 45:
            n_over += 1
            continue
        n_valid += 1
        cs = Chem.MolToSmiles(mol, canonical=True)
        if cs in exclude_smis or cs in seen:
            continue
        seen.add(cs)
        valid_novel.append(cs)
    return valid_novel, n_valid, n_over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-targets", nargs="+", default=["brd4", "2p15", "2iok", "3a2i"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data/reference_ligands.json").read_text())
    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ckpt = torch.load(ROOT / "models/selfies_vae_chem_v3_broad_z192.pt", map_location="cpu", weights_only=True)
    vocab, max_len = ckpt["vocab"], ckpt["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], max_len).eval()
    vae.load_state_dict(ckpt["state_dict"])

    xt = safe_encode_selfies([m["selfies"] for m in mols], tok2id, max_len)
    zs = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            zs.append(vae.encode(xt[i : i + 512].long())[0])
    Y_vae = torch.cat(zs, dim=0)

    # Load universal Protenix features (D=1792) for ALL 8 proteins
    raw_feats = {}
    ok_all = np.ones(n_mols, dtype=bool)
    px_contacts = {}
    for tgt in ALL_TARGETS:
        arr = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        ok_all &= arr["ok"][:n_mols]
        raw_feats[tgt] = extract_universal_views(arr, n_mols)
        px_contacts[tgt] = arr["contact_prob"][:n_mols].astype(np.float64)

    tr_idx = np.array([i for i in range(1536) if ok_all[i]])
    exclude_smis = set(Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True) for m in mols) | set(r[0] for r in corpus["train"][:16384])
    qed_all = np.array([m["qed"] for m in mols], dtype=np.float64)
    ha_all = np.array([m["heavy_atoms"] for m in mols], dtype=np.float64)
    sa_all = np.array([sascorer.calculateScore(Chem.MolFromSmiles(m["smiles"])) for m in mols], dtype=np.float64)
    zsc = lambda a: (a - a.mean()) / max(a.std(), 1e-8)

    boltz_panel = []
    results = {}

    for tgt in args.eval_targets:
        print(f"\n================ ZERO-SHOT DE NOVO DESIGN: {tgt.upper()} ================", flush=True)
        other_tgts = [t for t in ALL_TARGETS if t != tgt]
        vina_rows = json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())
        vina_by_idx = {r["idx"]: r for r in vina_rows}
        vina_tr = np.array([vina_by_idx[i]["vina"] if (i in vina_by_idx and vina_by_idx[i]["ok"]) else -6.0 for i in tr_idx], dtype=np.float64)
        le_tr = -vina_tr / np.maximum(ha_all[tr_idx], 10.0)
        score_full = 0.30 * zsc(-vina_tr) + 0.25 * zsc(le_tr) + 0.20 * zsc(px_contacts[tgt][tr_idx]) + 0.15 * zsc(qed_all[tr_idx]) + 0.10 * zsc(-sa_all[tr_idx])

        # Fixed deterministic 64-mol random probe subset on the unseen target (ONLY 64 molecules total!)
        rng = np.random.default_rng(42)
        sub64_pos = np.sort(rng.choice(len(tr_idx), size=64, replace=False))
        sub64_idx = tr_idx[sub64_pos]
        v64 = vina_tr[sub64_pos]
        le64 = le_tr[sub64_pos]
        score_64 = 0.30 * zsc(-v64) + 0.25 * zsc(le64) + 0.20 * zsc(px_contacts[tgt][sub64_idx]) + 0.15 * zsc(qed_all[sub64_idx]) + 0.10 * zsc(-sa_all[sub64_idx])

        # 1) Fit LOPO Universal Stitcher on ONLY the 7 OTHER proteins (0 target anchors!)
        X_other_c = torch.cat([raw_feats[t][tr_idx] - raw_feats[t][tr_idx].mean(0, keepdim=True) for t in other_tgts], dim=0)
        Y_other = torch.cat([Y_vae[tr_idx] for _ in other_tgts], dim=0)
        st_lopo = maps.Stats(X_other_c)
        W_lopo, _ = st_lopo.whitener(0.10)
        Z_other_lopo = F.normalize((X_other_c.to(maps.DT) @ W_lopo).float(), dim=1)
        M_lopo = maps.fit_wridge(Z_other_lopo, Y_other, maps.Stats(Z_other_lopo), maps.Stats(Y_other), gamma=0.10)

        # Unsupervised mean-centering on unseen target using ONLY the 64 probe molecules vs full 1,536
        mu_tgt_64 = raw_feats[tgt][sub64_idx].mean(0, keepdim=True)
        Z_tgt_lopo_64 = F.normalize(((raw_feats[tgt][sub64_idx] - mu_tgt_64).to(maps.DT) @ W_lopo).float(), dim=1)

        mu_tgt_full = raw_feats[tgt][tr_idx].mean(0, keepdim=True)
        Z_tgt_lopo_full = F.normalize(((raw_feats[tgt][tr_idx] - mu_tgt_full).to(maps.DT) @ W_lopo).float(), dim=1)

        # 2) Fit Target-Specific Oracle Stitcher on all 1,536 target anchors
        st_orc = maps.Stats(raw_feats[tgt][tr_idx])
        W_orc, _ = st_orc.whitener(0.10)
        Z_tgt_orc = F.normalize(((raw_feats[tgt][tr_idx].to(maps.DT) - st_orc.mu) @ W_orc).float(), dim=1)
        M_orc = maps.fit_wridge(Z_tgt_orc, Y_vae[tr_idx], maps.Stats(Z_tgt_orc), maps.Stats(Y_vae[tr_idx]), gamma=0.10)

        # Generate strictly novel de novo candidates from all 3 arms!
        arms_cfg = [
            ("LOPO_ZeroShot_64probe", Z_tgt_lopo_64, score_64, M_lopo),
            ("LOPO_ZeroShot_FullSteer", Z_tgt_lopo_full, score_full, M_lopo),
            ("Target_Oracle_1536", Z_tgt_orc, score_full, M_orc),
        ]
        decoded = {}
        unique_smis = set()
        dec_stats = {}
        for arm, Zp, sc, Mf in arms_cfg:
            smis, nv, no = steer_and_decode(Zp, sc, Mf, vae, vocab, tok2id, max_len, exclude_smis, n_starts=24)
            decoded[arm] = smis
            unique_smis.update(smis)
            dec_stats[arm] = {"n_drug_sized": nv, "n_oversized": no, "n_unique_novel": len(smis)}
            print(f"  [{arm:25s}] drug_sized={nv:2d}/24 (over={no}), novel_unique={len(smis):2d}", flush=True)

        unique_list = sorted(unique_smis)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            dres = list(ex.map(dock_one, [(i, s, tgt, "rescore") for i, s in enumerate(unique_list)], chunksize=1))
        dmap = {r["smiles"]: r for r in dres}

        ref_fp = mfg.GetFingerprint(Chem.MolFromSmiles(refs[tgt]["smiles"]))
        tgt_res = {}
        for arm, smis in decoded.items():
            scored = []
            for cs in smis:
                dr = dmap.get(cs, {})
                if not dr.get("ok") or dr.get("vina") is None:
                    continue
                mol = Chem.MolFromSmiles(cs)
                ha = mol.GetNumHeavyAtoms()
                qv = float(QED.qed(mol))
                sv = float(sascorer.calculateScore(mol))
                vv = float(dr["vina"])
                cs_c = float(dr["cnn_score"]) if dr.get("cnn_score") is not None else 0.0
                ca_c = float(dr["cnn_aff"]) if dr.get("cnn_aff") is not None else 0.0
                blind = (-vv) + 1.0 * ca_c + 3.0 * qv - 0.5 * sv
                scored.append({
                    "arm": f"{tgt}_{arm}",
                    "raw_arm": arm,
                    "target": tgt,
                    "smiles": cs,
                    "heavy_atoms": ha,
                    "qed": round(qv, 4),
                    "sa": round(sv, 3),
                    "vina": round(vv, 4),
                    "le": round(-vv / max(ha, 1), 4),
                    "cnn_score": round(cs_c, 4),
                    "cnn_aff": round(ca_c, 4),
                    "tan_to_crystal": round(float(DataStructs.TanimotoSimilarity(mfg.GetFingerprint(mol), ref_fp)), 4),
                    "blind_rank": round(blind, 4),
                })
            scored.sort(key=lambda r: -r["blind_rank"])
            tgt_res[arm] = {
                **dec_stats[arm],
                "n_dock_ok": len(scored),
                "vina_avg": round(float(np.mean([r["vina"] for r in scored])), 3) if scored else None,
                "vina_best": round(float(np.min([r["vina"] for r in scored])), 3) if scored else None,
                "le_avg": round(float(np.mean([r["le"] for r in scored])), 3) if scored else None,
                "cnn_score_avg": round(float(np.mean([r["cnn_score"] for r in scored])), 3) if scored else None,
                "qed_avg": round(float(np.mean([r["qed"] for r in scored])), 3) if scored else None,
                "sa_avg": round(float(np.mean([r["sa"] for r in scored])), 2) if scored else None,
                "top4": scored[:4],
            }
            print(
                f"  GNINA {arm:25s} | ok={len(scored):2d} | Vina={tgt_res[arm]['vina_avg']} ({tgt_res[arm]['vina_best']}) "
                f"| LE={tgt_res[arm]['le_avg']} | CNNsc={tgt_res[arm]['cnn_score_avg']} | QED={tgt_res[arm]['qed_avg']} SA={tgt_res[arm]['sa_avg']}",
                flush=True,
            )
            if arm in ("LOPO_ZeroShot_64probe", "Target_Oracle_1536"):
                for k, row in enumerate(scored[:4]):
                    boltz_panel.append({"label": f"zs_{tgt}_{arm}_{k}", **row})

        results[tgt] = tgt_res

    out_p = ROOT / "results/exp_zeroshot_denovo_design.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "targets": results}, indent=2) + "\n")
    panel_p = ROOT / "data/boltz_panel_zeroshot_denovo.json"
    panel_p.write_text(json.dumps(boltz_panel, indent=2) + "\n")
    print(f"Saved {out_p} and {len(boltz_panel)}-cand panel {panel_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
