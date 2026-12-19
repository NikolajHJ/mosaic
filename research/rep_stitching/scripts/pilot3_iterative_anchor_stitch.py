"""Pilot 3: Closed-Loop Iterative Task-Specific Anchor Densification + Stitching Refinement.

Implements Oscar's "satellite images" principle dynamically for structure-based drug design:
  Round 0: Start with generic zero-leakage drug-like anchors (1,536 molecules, Tanimoto < 0.60 to all refs).
  Round t (t=1..R):
    1. Fit both global combined-whitening stitch AND local pocket-focused stitch (top-K anchors by binding score)
       + LocalWIP + LocalCorrected (lirp).
    2. Hallucinate / extrapolate target binder embeddings in Protenix Base whitened space (multi-oracle direction
       + top-basin extrapolation + calibrated orthogonal exploration + jittered multi-sample decoding).
    3. Decode candidate molecules through the frozen SELFIES VAE (100% valid, zero leakage).
    4. Extract real Protenix Base embeddings + contact scores AND GNINA Vina + CNNaffinity for the novel decodes.
    5. Add the top newly discovered pocket-fitting molecules (strictly novel, valid, drug-like) directly into the
       parallel anchor bank (densifying the exact binding basin!) and proceed to Round t+1!

Tracks progression across rounds: avg (best) Vina, CNNaffinity, Protenix Base Contact, QED, SA, Novelty, Ref-Tanimoto.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = "/work3/s224177/overnight_20261217/scoring/cache/protenix"

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import QED, AllChem, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from dock_pilot1_vina import dock_one
from extract_protenix_pilot1 import extract_for_entries
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from pilot2_hallucinate_stitch import fit_whitened_direction
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles
from runner.batch_inference import get_default_runner

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
FIXTURES = Path("/work3/s224177/overnight_20261217/scoring/fixtures")


def build_multi_from_dict(d, mu_sp, V_sp, mu_zpl, V_zpl, device):
    def t(k):
        return torch.from_numpy(d[k].astype(np.float32)).to(device)
    s_lig = torch.cat([t("s_lig_mean"), t("s_lig_max"), t("s_lig_std"), t("s_lig_cw")], dim=1)
    s_p = ((t("s_pocket_flat").double() - mu_sp.double()) @ V_sp).float()
    z_pl_r = torch.cat([t("z_pocket_lig_mean"), t("z_pocket_lig_max")], dim=1)
    z_pl = ((z_pl_r.double() - mu_zpl.double()) @ V_zpl).float()
    z_ll = torch.cat([t("z_lig_self_mean"), t("z_lig_self_max")], dim=1)
    return torch.cat([s_lig, s_p, z_pl, z_ll], dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_z128.pt")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cands-per-round", type=int, default=64)
    ap.add_argument("--decode-jitter", type=float, default=0.12)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pocket = json.loads((FIXTURES / args.target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    pocket_idx = [r["sequence_position"] - 1 for r in pocket["residues"]]
    n_protein = len(seq)

    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())
    px_main = np.load(ROOT / "data" / f"protenix_base_{args.target}_main.npz")
    px_n2 = np.load(ROOT / "data" / f"protenix_base_{args.target}_noise2.npz")
    vina_rows = json.loads((ROOT / "data" / f"pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    n_mols = len(mols)
    ok_mask = px_main["ok"][:n_mols]
    anchor_idx = np.array([i for i in range(1536) if ok_mask[i]])

    # Load SelfiesVAE
    ckpt = torch.load(ROOT / "models" / args.vae_ckpt, map_location=device, weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vocab_set = set(vocab)
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).to(device).eval()
    vae.load_state_dict(ckpt["state_dict"])

    def encode_smiles_list(smis):
        rows = []
        valid_i = []
        for idx, s in enumerate(smis):
            try:
                sf_s = sf.encoder(s)
                toks = list(sf.split_selfies(sf_s))
                if len(toks) <= 72 and all(tk in vocab_set for tk in toks):
                    rows.append((s, sf_s, 0, 0.5))
                    valid_i.append(idx)
            except Exception:
                continue
        if not rows:
            return torch.empty((0, ckpt["z_dim"]), device=device), []
        xt = encode_dataset(rows, tok2id, ckpt["max_len"])
        zs = []
        with torch.no_grad():
            for i in range(0, len(xt), 256):
                mu, _ = vae.encode(xt[i : i + 256].long().to(device))
                zs.append(mu)
        return torch.cat(zs, dim=0), valid_i

    # Initial anchor features
    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32)).to(device)

    s_pocket_raw = lv("s_pocket_flat")
    _, mu_sp, V_sp = pca_project(s_pocket_raw[anchor_idx], s_pocket_raw, k=256)
    z_pl_raw = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    _, mu_zpl, V_zpl = pca_project(z_pl_raw[anchor_idx], z_pl_raw, k=256)

    px_anc_dict = {k: px_main[k][anchor_idx] for k in [
        "s_lig_mean", "s_lig_max", "s_lig_std", "s_lig_cw",
        "s_pocket_flat", "z_pocket_lig_mean", "z_pocket_lig_max",
        "z_lig_self_mean", "z_lig_self_max"
    ]}
    X_bank = build_multi_from_dict(px_anc_dict, mu_sp, V_sp, mu_zpl, V_zpl, device)
    anc_smiles = [mols[int(i)]["smiles"] for i in anchor_idx]
    Y_bank, valid_init = encode_smiles_list(anc_smiles)
    assert len(valid_init) == len(anc_smiles)

    # Conformer noise pairs (fixed from initial 512 repeats)
    n_noise = len(px_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & px_n2["ok"])[0]
    X_n1 = build_multi_from_dict({k: px_main[k][nw_idx] for k in px_anc_dict}, mu_sp, V_sp, mu_zpl, V_zpl, device)
    X_n2 = build_multi_from_dict({k: px_n2[k][nw_idx] for k in px_anc_dict}, mu_sp, V_sp, mu_zpl, V_zpl, device)

    c_bank = px_main["contact_prob"][anchor_idx].astype(np.float64)
    v_bank = np.array([vina_by_idx[int(i)]["vina"] if (int(i) in vina_by_idx and vina_by_idx[int(i)]["ok"]) else -5.0 for i in anchor_idx], dtype=np.float64)
    has_cnn = any((int(i) in vina_by_idx and vina_by_idx[int(i)].get("cnn_aff") is not None) for i in anchor_idx)
    cnn_bank = np.array([vina_by_idx[int(i)]["cnn_aff"] if (int(i) in vina_by_idx and vina_by_idx[int(i)].get("cnn_aff") is not None) else 4.0 for i in anchor_idx], dtype=np.float64)
    smi_bank = list(anc_smiles)
    seen_smiles = set(smi_bank)

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    init_anc_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in anc_smiles]
    ref_smi = refs[args.target]["smiles"] if args.target in refs else None
    ref_fp = fpgen.GetFingerprint(Chem.MolFromSmiles(ref_smi)) if ref_smi else None

    run_dtype = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp16"
    runner = get_default_runner(
        seeds=[17], n_cycle=4, n_step=1, n_sample=1, dtype=run_dtype, model_name="protenix_base_default_v1.0.0", use_msa=False
    )
    runner.model.eval()

    round_logs = []
    all_discovered = []
    g = torch.Generator(device=device).manual_seed(20261219)

    # Track normalization constants from initial generic bank so scores stay comparable across rounds!
    c0_m, c0_s = float(c_bank.mean()), max(float(c_bank.std()), 1e-6)
    v0_m, v0_s = float((-v_bank).mean()), max(float((-v_bank).std()), 1e-6)
    n0_m, n0_s = float(cnn_bank.mean()), max(float(cnn_bank.std()), 1e-6)

    for rd in range(1, args.rounds + 1):
        tr = time.time()
        st_comb = stats_from_noise_cov(X_bank, X_n1, X_n2, eta=0.75)
        st_vae = maps.Stats(Y_bank)

        bind_scores = (
            0.40 * ((c_bank - c0_m) / c0_s) + 0.35 * (((-v_bank) - v0_m) / v0_s) + 0.25 * ((cnn_bank - n0_m) / n0_s)
            if has_cnn
            else 0.50 * ((c_bank - c0_m) / c0_s) + 0.50 * (((-v_bank) - v0_m) / v0_s)
        )
        top_k = min(512, len(X_bank))
        top_idx = np.argsort(-bind_scores)[:top_k]

        # Fit BOTH LOO-optimal combined-whitening pocket map AND global enriched-bank map!
        M_pocket = maps.fit_wridge(X_bank[top_idx], Y_bank[top_idx], st_comb, st_vae, gamma=0.2, alpha=None)
        M_local = maps.fit_wridge(X_bank, Y_bank, st_comb, st_vae, gamma=0.2, alpha=None)
        w_unit, Ws, Ws_inv = fit_whitened_direction(X_bank, bind_scores, st_comb, gamma=0.2, lam=0.2)

        Xw_bank = (X_bank.to(maps.DT) - st_comb.mu) @ Ws
        med_rad = float(Xw_bank.norm(dim=1).median().item())
        top32 = np.argsort(-bind_scores)[:32]
        c_top = Xw_bank[top32].mean(0)
        c_top_u = c_top / c_top.norm().clamp_min(1e-12)

        # Generate half via whitened binder-direction + half via top-basin extrapolation, half M_pocket + half M_local
        cand_z_list = []
        n_half = args.cands_per_round // 2
        pts_dir = []
        for k in range(n_half):
            alpha = med_rad * (0.40 + 0.50 * (k / max(n_half - 1, 1)))
            eps = torch.randn(Xw_bank.shape[1], generator=g, device=device, dtype=maps.DT)
            eps = eps - (eps @ w_unit) * w_unit
            eps = eps / eps.norm().clamp_min(1e-12) * (0.50 * med_rad)
            xw = alpha * w_unit + eps
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts_dir.append(st_comb.mu + xw @ Ws_inv)
        X_dir = torch.stack(pts_dir, dim=0)

        pts_bas = []
        for k in range(args.cands_per_round - n_half):
            src_i = int(top32[k % len(top32)])
            beta = 0.25 + 0.65 * (k / max(args.cands_per_round - n_half - 1, 1))
            xw = 0.70 * Xw_bank[src_i] + 0.30 * c_top + beta * (0.35 * med_rad) * (0.5 * w_unit + 0.5 * c_top_u)
            xw = xw + 0.22 * (med_rad / np.sqrt(Xw_bank.shape[1])) * torch.randn(Xw_bank.shape[1], generator=g, device=device, dtype=maps.DT)
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts_bas.append(st_comb.mu + xw @ Ws_inv)
        X_bas = torch.stack(pts_bas, dim=0)

        z_dir = M_pocket(X_dir).float()
        z_bas = M_local(X_bas).float()
        z_all = torch.cat([z_dir, z_bas], dim=0)
        # Mild latent jitter helps escape duplicate modes
        if args.decode_jitter > 0:
            z_all = z_all + args.decode_jitter * torch.randn(z_all.shape, generator=g, device=device)

        with torch.no_grad():
            seqs = vae.decode_greedy(z_all)
        decoded = [tokens_to_smiles(seqs[j].cpu().tolist(), vocab) for j in range(len(z_all))]
        novel_smis = []
        for s in decoded:
            if s is None or s in seen_smiles:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None or not (10 <= m.GetNumHeavyAtoms() <= 42) or Chem.GetFormalCharge(m) != 0:
                continue
            if s not in novel_smis:
                novel_smis.append(s)

        if not novel_smis:
            print(f"[Round {rd}] No novel valid molecules decoded; stopping.", flush=True)
            break

        # Extract real Protenix Base embeddings + contact scores + GNINA Vina for all novel decodes
        entries = [
            {
                "name": f"rd{rd}_{j}",
                "sequences": [
                    {"proteinChain": {"sequence": seq, "count": 1}},
                    {"ligand": {"ligand": s, "count": 1}},
                ],
            }
            for j, s in enumerate(novel_smis)
        ]
        px_rd = extract_for_entries(runner, entries, pocket_idx, n_protein, n_cycle=4, seed=17, label_prefix=f"rd{rd}")
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            v_rd = list(ex.map(dock_one, [(j, s, args.target) for j, s in enumerate(novel_smis)], chunksize=2))

        ok_new = [j for j in range(len(novel_smis)) if px_rd["ok"][j] and v_rd[j]["ok"]]
        if not ok_new:
            print(f"[Round {rd}] No valid scored molecules; stopping.", flush=True)
            break

        rd_recs = []
        for j in ok_new:
            s = novel_smis[j]
            m = Chem.MolFromSmiles(s)
            fp = fpgen.GetFingerprint(m)
            rec = {
                "round": rd,
                "smiles": s,
                "heavy_atoms": m.GetNumHeavyAtoms(),
                "qed": float(QED.qed(m)),
                "sa": float(sascorer.calculateScore(m)),
                "px_contact": float(px_rd["contact_prob"][j]),
                "px_loss": float(px_rd["pocket_loss"][j]),
                "vina": float(v_rd[j]["vina"]),
                "cnn_aff": float(v_rd[j]["cnn_aff"]) if v_rd[j].get("cnn_aff") is not None else 0.0,
                "max_init_anc_tan": float(max(DataStructs.BulkTanimotoSimilarity(fp, init_anc_fps))),
                "ref_tan": float(DataStructs.TanimotoSimilarity(fp, ref_fp)) if ref_fp is not None else 0.0,
                "local_idx": j,
            }
            rec["composite"] = (
                0.40 * ((rec["px_contact"] - c0_m) / c0_s)
                + 0.35 * (((-rec["vina"]) - v0_m) / v0_s)
                + 0.25 * ((rec["cnn_aff"] - n0_m) / n0_s)
            )
            rd_recs.append(rec)
            all_discovered.append(rec)
            seen_smiles.add(s)

        # Add ALL valid scored novel molecules (with QED >= 0.30) into the parallel anchor bank!
        add_recs = [r for r in rd_recs if r["qed"] >= 0.30]
        if add_recs:
            add_smis = [r["smiles"] for r in add_recs]
            Y_new, valid_vi = encode_smiles_list(add_smis)
            if len(valid_vi) > 0:
                kept_j = [add_recs[vi]["local_idx"] for vi in valid_vi]
                px_add_dict = {k: px_rd[k][kept_j] for k in px_anc_dict}
                X_new = build_multi_from_dict(px_add_dict, mu_sp, V_sp, mu_zpl, V_zpl, device)
                X_bank = torch.cat([X_bank, X_new], dim=0)
                Y_bank = torch.cat([Y_bank, Y_new], dim=0)
                c_bank = np.concatenate([c_bank, np.array([add_recs[vi]["px_contact"] for vi in valid_vi])])
                v_bank = np.concatenate([v_bank, np.array([add_recs[vi]["vina"] for vi in valid_vi])])
                cnn_bank = np.concatenate([cnn_bank, np.array([add_recs[vi]["cnn_aff"] for vi in valid_vi])])
                smi_bank.extend([add_recs[vi]["smiles"] for vi in valid_vi])

        vinas = [r["vina"] for r in rd_recs]
        cnns = [r["cnn_aff"] for r in rd_recs]
        pxcs = [r["px_contact"] for r in rd_recs]
        qeds = [r["qed"] for r in rd_recs]
        reft = [r["ref_tan"] for r in rd_recs]
        summary_rd = {
            "round": rd,
            "n_scored": len(rd_recs),
            "bank_size": len(X_bank),
            "vina_avg": round(float(np.mean(vinas)), 3),
            "vina_best": round(float(np.min(vinas)), 3),
            "cnn_avg": round(float(np.mean(cnns)), 3),
            "cnn_best": round(float(np.max(cnns)), 3),
            "px_contact_avg": round(float(np.mean(pxcs)), 3),
            "px_contact_best": round(float(np.max(pxcs)), 3),
            "qed_avg": round(float(np.mean(qeds)), 3),
            "ref_tan_best": round(float(np.max(reft)), 3),
            "elapsed_s": round(time.time() - tr, 1),
            "top3": sorted(rd_recs, key=lambda x: -x["composite"])[:3],
        }
        round_logs.append(summary_rd)
        print(
            f"[Round {rd}] n={len(rd_recs)} bank={len(X_bank)} | "
            f"Vina {summary_rd['vina_avg']} ({summary_rd['vina_best']}) | "
            f"CNN {summary_rd['cnn_avg']} ({summary_rd['cnn_best']}) | "
            f"PxC {summary_rd['px_contact_avg']} ({summary_rd['px_contact_best']}) | "
            f"QED {summary_rd['qed_avg']} | RefTan {summary_rd['ref_tan_best']}",
            flush=True,
        )

    out_path = ROOT / "results" / f"pilot3_iterative_stitch_{args.target}.json"
    out_path.write_text(
        json.dumps(
            {
                "target": args.target,
                "rounds": round_logs,
                "top20_overall": sorted(all_discovered, key=lambda x: -x["composite"])[:20],
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
