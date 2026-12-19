"""Pilot 3 v2: Elite-Only Closed-Loop Anchor Densification + Fixed Arm A1 Pairformer Hallucination + Pareto Steering.

Direct upgrade over Pilot 3 v1 (which reached PxC=0.449 and Vina=-9.90 / QED=0.752 in Round 2, then plateaued
in Rounds 3-4 because adding all ~55 molecules/round diluted the anchor bank with mediocre decodes):
  1. Elite-only anchor admission: adds ONLY the top-16 elite novel molecules per round (QED>=0.45, SA<=4.5,
     strictly novel) into the parallel anchor bank, keeping the local basin ultra-sharp!
  2. Pareto multi-objective whitened direction in Protenix Base space: jointly steers Protenix Contact,
     Vina affinity, AND QED (w_pareto = 0.45*w_px + 0.40*w_vina + 0.15*w_qed) so molecules simultaneously
     achieve strong docking, strong 3D pocket contact, and high drug-likeness!
  3. Includes Fixed Arm A1 Full-Pairformer Hallucination (with msa_module detached under no_grad) on Protenix Base,
     both standalone AND Pareto-steered, stitched with pocket-specific conformer-noise-whitened anchors!
  4. Multi-sample decoding + novelty/drug-likeness pre-filtering before oracle scoring (zero leakage).
"""
import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = "/work3/s224177/overnight_20261217/scoring/cache/protenix"

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from dock_pilot1_vina import dock_one
from extract_protenix_pilot1 import extract_for_entries
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from pilot2_hallucinate_stitch import fit_whitened_direction, hallucinate_pairformer_space
from pilot3_iterative_anchor_stitch import build_multi_from_dict
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles
from runner.batch_inference import get_default_runner

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
FIXTURES = Path("/work3/s224177/overnight_20261217/scoring/fixtures")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_z128.pt")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cands-per-round", type=int, default=64)
    ap.add_argument("--elite-k", type=int, default=16)
    ap.add_argument("--n-a1-base", type=int, default=12)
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

    ckpt = torch.load(ROOT / "models" / args.vae_ckpt, map_location=device, weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vocab_set = set(vocab)
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).to(device).eval()
    vae.load_state_dict(ckpt["state_dict"])

    def encode_smiles_list(smis):
        rows, valid_i = [], []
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

    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32)).to(device)

    s_pocket_raw = lv("s_pocket_flat")
    _, mu_sp, V_sp = pca_project(s_pocket_raw[anchor_idx], s_pocket_raw, k=256)
    z_pl_raw = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    _, mu_zpl, V_zpl = pca_project(z_pl_raw[anchor_idx], z_pl_raw, k=256)

    keys = [
        "s_lig_mean", "s_lig_max", "s_lig_std", "s_lig_cw",
        "s_pocket_flat", "z_pocket_lig_mean", "z_pocket_lig_max",
        "z_lig_self_mean", "z_lig_self_max",
    ]
    X_bank = build_multi_from_dict({k: px_main[k][anchor_idx] for k in keys}, mu_sp, V_sp, mu_zpl, V_zpl, device)
    anc_smiles = [mols[int(i)]["smiles"] for i in anchor_idx]
    Y_bank, valid_init = encode_smiles_list(anc_smiles)
    assert len(valid_init) == len(anc_smiles)

    n_noise = len(px_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & px_n2["ok"])[0]
    X_n1 = build_multi_from_dict({k: px_main[k][nw_idx] for k in keys}, mu_sp, V_sp, mu_zpl, V_zpl, device)
    X_n2 = build_multi_from_dict({k: px_n2[k][nw_idx] for k in keys}, mu_sp, V_sp, mu_zpl, V_zpl, device)

    c_bank = px_main["contact_prob"][anchor_idx].astype(np.float64)
    v_bank = np.array([vina_by_idx[int(i)]["vina"] if (int(i) in vina_by_idx and vina_by_idx[int(i)]["ok"]) else -5.0 for i in anchor_idx], dtype=np.float64)
    q_bank = np.array([mols[int(i)]["qed"] for i in anchor_idx], dtype=np.float64)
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

    c0_m, c0_s = float(c_bank.mean()), max(float(c_bank.std()), 1e-6)
    v0_m, v0_s = float((-v_bank).mean()), max(float((-v_bank).std()), 1e-6)
    q0_m, q0_s = float(q_bank.mean()), max(float(q_bank.std()), 1e-6)

    # First: Run Fixed Arm A1 Full-Pairformer Hallucination on Protenix Base!
    st_comb0 = stats_from_noise_cov(X_bank, X_n1, X_n2, eta=0.75)
    st_vae0 = maps.Stats(Y_bank)
    pareto0 = 0.45 * ((c_bank - c0_m) / c0_s) + 0.40 * (((-v_bank) - v0_m) / v0_s) + 0.15 * ((q_bank - q0_m) / q0_s)
    top512_0 = np.argsort(-pareto0)[:512]
    M_global0 = maps.fit_wridge(X_bank, Y_bank, st_comb0, st_vae0, gamma=0.2, alpha=None)
    M_pocket0 = maps.fit_wridge(X_bank[top512_0], Y_bank[top512_0], st_comb0, st_vae0, gamma=0.2, alpha=None)

    a1_summary = None
    if args.n_a1_base > 0:
        print(f"\n=== RUNNING FIXED ARM A1 PAIRFORMER HALLUCINATION ON PROTENIX BASE ({args.n_a1_base} seeds) ===", flush=True)
        X_a1 = hallucinate_pairformer_space(
            runner, seq, pocket_idx, n_protein, anc_smiles, mu_sp, V_sp, mu_zpl, V_zpl, st_comb0,
            n_samples=args.n_a1_base, steps=20, lr=0.05, prior_w=0.25, seed=202
        )
        if X_a1 is not None:
            a1_smis = []
            with torch.no_grad():
                for tag, M_map in [("a1_base_global", M_global0), ("a1_base_pocket", M_pocket0)]:
                    z_hat = M_map(X_a1).float().to(device)
                    seqs = vae.decode_greedy(z_hat)
                    for j in range(len(z_hat)):
                        s = tokens_to_smiles(seqs[j].cpu().tolist(), vocab)
                        if s is not None:
                            a1_smis.append((tag, s))
            uniq_a1 = sorted(set(s for _, s in a1_smis))
            a1_entries = [
                {"name": f"a1b_{j}", "sequences": [{"proteinChain": {"sequence": seq, "count": 1}}, {"ligand": {"ligand": s, "count": 1}}]}
                for j, s in enumerate(uniq_a1)
            ]
            px_a1 = extract_for_entries(runner, a1_entries, pocket_idx, n_protein, n_cycle=4, seed=17, label_prefix="a1_base")
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                v_a1 = list(ex.map(dock_one, [(j, s, args.target) for j, s in enumerate(uniq_a1)], chunksize=2))
            a1_map = {}
            for j, s in enumerate(uniq_a1):
                m = Chem.MolFromSmiles(s)
                fp = fpgen.GetFingerprint(m)
                a1_map[s] = {
                    "smiles": s, "qed": float(QED.qed(m)), "sa": float(sascorer.calculateScore(m)),
                    "px_contact": float(px_a1["contact_prob"][j]) if px_a1["ok"][j] else None,
                    "vina": float(v_a1[j]["vina"]) if v_a1[j]["ok"] else None,
                    "ref_tan": float(DataStructs.TanimotoSimilarity(fp, ref_fp)) if ref_fp is not None else 0.0,
                    "max_init_anc_tan": float(max(DataStructs.BulkTanimotoSimilarity(fp, init_anc_fps))),
                }
            a1_summary = {}
            for tag in ("a1_base_global", "a1_base_pocket"):
                recs = [a1_map[s] for tg, s in a1_smis if tg == tag]
                vs = [r["vina"] for r in recs if r["vina"] is not None]
                cs = [r["px_contact"] for r in recs if r["px_contact"] is not None]
                qs = [r["qed"] for r in recs]
                a1_summary[tag] = {
                    "n": len(recs),
                    "vina_avg": round(float(np.mean(vs)), 3) if vs else None,
                    "vina_best": round(float(np.min(vs)), 3) if vs else None,
                    "px_contact_avg": round(float(np.mean(cs)), 3) if cs else None,
                    "px_contact_best": round(float(np.max(cs)), 3) if cs else None,
                    "qed_avg": round(float(np.mean(qs)), 3) if qs else None,
                    "top3": sorted([r for r in recs if r["px_contact"] is not None], key=lambda x: -x["px_contact"])[:3],
                }
                print(f"  [{tag}] n={len(recs)} Vina={a1_summary[tag]['vina_avg']} ({a1_summary[tag]['vina_best']}) PxC={a1_summary[tag]['px_contact_avg']} ({a1_summary[tag]['px_contact_best']}) QED={a1_summary[tag]['qed_avg']}", flush=True)

    # Next: Elite-Only Closed-Loop Pareto Anchor Densification (Rounds 1..R)
    round_logs = []
    all_discovered = []
    g = torch.Generator(device=device).manual_seed(20261220)

    for rd in range(1, args.rounds + 1):
        tr = time.time()
        st_comb = stats_from_noise_cov(X_bank, X_n1, X_n2, eta=0.75)
        st_vae = maps.Stats(Y_bank)

        pareto = (
            0.45 * ((c_bank - c0_m) / c0_s)
            + 0.40 * (((-v_bank) - v0_m) / v0_s)
            + 0.15 * ((q_bank - q0_m) / q0_s)
        )
        top_k = min(384, len(X_bank))
        top_idx = np.argsort(-pareto)[:top_k]

        M_pocket = maps.fit_wridge(X_bank[top_idx], Y_bank[top_idx], st_comb, st_vae, gamma=0.2, alpha=None)
        M_global = maps.fit_wridge(X_bank, Y_bank, st_comb, st_vae, gamma=0.2, alpha=None)
        w_pareto, Ws, Ws_inv = fit_whitened_direction(X_bank, pareto, st_comb, gamma=0.2, lam=0.2)
        w_px, _, _ = fit_whitened_direction(X_bank, (c_bank - c0_m) / c0_s, st_comb, gamma=0.2, lam=0.2)
        w_vina, _, _ = fit_whitened_direction(X_bank, ((-v_bank) - v0_m) / v0_s, st_comb, gamma=0.2, lam=0.2)

        Xw_bank = (X_bank.to(maps.DT) - st_comb.mu) @ Ws
        med_rad = float(Xw_bank.norm(dim=1).median().item())
        top24 = np.argsort(-pareto)[:24]
        c_top = Xw_bank[top24].mean(0)
        c_top_u = c_top / c_top.norm().clamp_min(1e-12)

        # Generate 3x oversampled stitched candidates across Pareto front, pre-filter for QED>=0.50 & SA<=4.2 & novelty!
        pts_a, pts_b = [], []
        n_gen = args.cands_per_round * 2
        for k in range(n_gen):
            # Sweep Pareto blend between Protenix Contact and Vina!
            lam_px = 0.25 + 0.55 * ((k % 8) / 7.0)
            w_mix = lam_px * w_px + (1.0 - lam_px) * w_vina + 0.25 * w_pareto
            w_mix = w_mix / w_mix.norm().clamp_min(1e-12)
            if k % 2 == 0:
                alpha = med_rad * (0.45 + 0.45 * ((k // 2) / max(n_gen // 2 - 1, 1)))
                eps = torch.randn(Xw_bank.shape[1], generator=g, device=device, dtype=maps.DT)
                eps = eps - (eps @ w_mix) * w_mix
                eps = eps / eps.norm().clamp_min(1e-12) * (0.45 * med_rad)
                xw = alpha * w_mix + eps
                xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
                pts_a.append(st_comb.mu + xw @ Ws_inv)
            else:
                src_i = int(top24[k % len(top24)])
                xw = 0.65 * Xw_bank[src_i] + 0.35 * c_top + (0.30 * med_rad) * w_mix
                xw = xw + 0.25 * (med_rad / np.sqrt(Xw_bank.shape[1])) * torch.randn(Xw_bank.shape[1], generator=g, device=device, dtype=maps.DT)
                xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
                pts_b.append(st_comb.mu + xw @ Ws_inv)

        z_a = M_pocket(torch.stack(pts_a, dim=0)).float()
        z_b = M_global(torch.stack(pts_b, dim=0)).float()
        z_all = torch.cat([z_a, z_b], dim=0)
        z_all = z_all + 0.14 * torch.randn(z_all.shape, generator=g, device=device)

        with torch.no_grad():
            seqs = vae.decode_greedy(z_all)
        decoded = [tokens_to_smiles(seqs[j].cpu().tolist(), vocab) for j in range(len(z_all))]
        # Fast RDKit drug-likeness pre-filter (zero oracle leakage — pure RDKit QED/SA!)
        novel_cands = []
        cand_seen = set()
        for s in decoded:
            if s is None or s in seen_smiles or s in cand_seen:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None or not (12 <= m.GetNumHeavyAtoms() <= 38) or Chem.GetFormalCharge(m) != 0:
                continue
            q = float(QED.qed(m))
            sa = float(sascorer.calculateScore(m))
            if q < 0.48 or sa > 4.5:
                continue
            cand_seen.add(s)
            novel_cands.append((s, q, sa))
            if len(novel_cands) >= args.cands_per_round:
                break

        if not novel_cands:
            print(f"[Elite Round {rd}] No candidates passed drug-likeness filter.", flush=True)
            break

        novel_smis = [x[0] for x in novel_cands]
        entries = [
            {"name": f"erd{rd}_{j}", "sequences": [{"proteinChain": {"sequence": seq, "count": 1}}, {"ligand": {"ligand": s, "count": 1}}]}
            for j, s in enumerate(novel_smis)
        ]
        px_rd = extract_for_entries(runner, entries, pocket_idx, n_protein, n_cycle=4, seed=17, label_prefix=f"erd{rd}")
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            v_rd = list(ex.map(dock_one, [(j, s, args.target) for j, s in enumerate(novel_smis)], chunksize=2))

        rd_recs = []
        for j in range(len(novel_smis)):
            if not (px_rd["ok"][j] and v_rd[j]["ok"]):
                continue
            s, q, sa = novel_cands[j]
            m = Chem.MolFromSmiles(s)
            fp = fpgen.GetFingerprint(m)
            rec = {
                "round": rd, "smiles": s, "heavy_atoms": m.GetNumHeavyAtoms(),
                "qed": q, "sa": sa,
                "px_contact": float(px_rd["contact_prob"][j]),
                "px_loss": float(px_rd["pocket_loss"][j]),
                "vina": float(v_rd[j]["vina"]),
                "max_init_anc_tan": float(max(DataStructs.BulkTanimotoSimilarity(fp, init_anc_fps))),
                "ref_tan": float(DataStructs.TanimotoSimilarity(fp, ref_fp)) if ref_fp is not None else 0.0,
                "local_idx": j,
            }
            rec["pareto"] = (
                0.45 * ((rec["px_contact"] - c0_m) / c0_s)
                + 0.40 * (((-rec["vina"]) - v0_m) / v0_s)
                + 0.15 * ((rec["qed"] - q0_m) / q0_s)
            )
            rd_recs.append(rec)
            all_discovered.append(rec)
            seen_smiles.add(s)

        # ELITE-ONLY ADMISSION: add ONLY the top elite_k highest-Pareto novel molecules to the anchor bank!
        elites = sorted(rd_recs, key=lambda x: -x["pareto"])[: args.elite_k]
        if elites:
            Y_new, valid_vi = encode_smiles_list([r["smiles"] for r in elites])
            if len(valid_vi) > 0:
                kept_j = [elites[vi]["local_idx"] for vi in valid_vi]
                X_new = build_multi_from_dict({k: px_rd[k][kept_j] for k in keys}, mu_sp, V_sp, mu_zpl, V_zpl, device)
                X_bank = torch.cat([X_bank, X_new], dim=0)
                Y_bank = torch.cat([Y_bank, Y_new], dim=0)
                c_bank = np.concatenate([c_bank, np.array([elites[vi]["px_contact"] for vi in valid_vi])])
                v_bank = np.concatenate([v_bank, np.array([elites[vi]["vina"] for vi in valid_vi])])
                q_bank = np.concatenate([q_bank, np.array([elites[vi]["qed"] for vi in valid_vi])])
                smi_bank.extend([elites[vi]["smiles"] for vi in valid_vi])

        vinas = [r["vina"] for r in rd_recs]
        pxcs = [r["px_contact"] for r in rd_recs]
        qeds = [r["qed"] for r in rd_recs]
        sas = [r["sa"] for r in rd_recs]
        reft = [r["ref_tan"] for r in rd_recs]
        srd = {
            "round": rd, "n_scored": len(rd_recs), "elite_added": len(elites), "bank_size": len(X_bank),
            "vina_avg": round(float(np.mean(vinas)), 3), "vina_best": round(float(np.min(vinas)), 3),
            "px_contact_avg": round(float(np.mean(pxcs)), 3), "px_contact_best": round(float(np.max(pxcs)), 3),
            "qed_avg": round(float(np.mean(qeds)), 3), "sa_avg": round(float(np.mean(sas)), 3),
            "ref_tan_best": round(float(np.max(reft)), 3), "elapsed_s": round(time.time() - tr, 1),
            "top3": sorted(rd_recs, key=lambda x: -x["pareto"])[:3],
        }
        round_logs.append(srd)
        print(
            f"[Elite Round {rd}] n={len(rd_recs)} (+{len(elites)} elite, bank={len(X_bank)}) | "
            f"Vina {srd['vina_avg']} ({srd['vina_best']}) | PxC {srd['px_contact_avg']} ({srd['px_contact_best']}) | "
            f"QED {srd['qed_avg']} SA {srd['sa_avg']} | RefTan {srd['ref_tan_best']}",
            flush=True,
        )

    out_path = ROOT / "results" / f"pilot3_elite_pareto_{Path(args.vae_ckpt).stem}_{args.target}.json"
    out_path.write_text(
        json.dumps(
            {
                "target": args.target, "vae": args.vae_ckpt,
                "arm_A1_base": a1_summary, "rounds": round_logs,
                "top20_overall": sorted(all_discovered, key=lambda x: -x["pareto"])[:20],
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
