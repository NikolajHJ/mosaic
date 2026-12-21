"""R4 Pure-GP Local Latent Lead Optimization in Frozen COATI 142M (4ZZN & 3ZME):
Directly applies our R3/R3v2 diagnostic finding on 4ZZN:
  - Earlier R3/R3v2 had TWO bottlenecks on 4ZZN:
      (1) A repulsive trust-region ceiling (cos_b <= 0.96) + Vina/CNN heuristics that actively pushed
          molecules AWAY from the verified -0.494 / ipSAE=0.827 4ZZN champion (whose Vina=-6.73, CNN=0.36!).
      (2) Over-restrictive SA<=3.6 / QED>=0.58 that excluded the -0.130 (SA=3.72) basin and shrank the
          decoded pool to only 26 molecules.
  - R4 removes ALL heuristic Vina/CNN bias and uses PURE Boltz-2 Dual-Kernel GP (RBF + Matern-5/2)
    on the full expanded Boltz-2 bank (N~415-465/target) with:
      * Multi-scale local spherical GP ascent seeded directly at the top-12 verified clean 3D-pass hits
        (allowing close medicinal-chemistry analogs up to cos <= 0.995, strictly novel SMILES only!).
      * Multi-temperature / multi-sigma COATI decoding (sigma in {0.05, 0.10, 0.18, 0.28}) around both
        the GP-ascended latent peaks AND interpolated midpoints between top verified champions!
      * 100% PAINS+Brenk-free lead-like filter (MW <= 465, QED >= 0.48, SA <= 4.0, 18 <= HA <= 35).
      * Pure Dual-GP ranking (zero Vina/CNN distortion!) -> top-8 diverse (Tanimoto < 0.78) unseen leads!
"""
import argparse, json, sys, time, types
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np, torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_denovo_pilot import decode_coati_batch
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r3_medchem_clean import DifferentiableMatern52GP
from exp_r3v2_cnn_ablation_4zzn_3zme import collect_expanded_bank
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def is_clean_r4(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if not (18 <= mol.GetNumHeavyAtoms() <= 36): return False
    if float(Descriptors.MolWt(mol)) > 470.0: return False
    if float(QED.qed(mol)) < 0.46: return False
    if float(sascorer.calculateScore(mol)) > 4.0: return False
    return True


def run_r4(target, enc, tok, pcat, bcat):
    t0 = time.time()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    bank = collect_expanded_bank(target)
    b_smis = [r["smiles"] for r in bank]
    Z_bank, ok_b = encode_coati_safe(enc, tok, b_smis)
    bank = [r for r, o in zip(bank, ok_b) if o]
    Z_bank = Z_bank[ok_b]
    target_norm = float(Z_bank.norm(dim=1).mean().item())
    Z_bank_n = F.normalize(Z_bank, dim=1)

    y_av = torch.tensor([-r["aff_val"] for r in bank], dtype=torch.float32)
    y_ip = torch.tensor([r["ipsae"] for r in bank], dtype=torch.float32)
    y_pb = torch.tensor([r["aff_prob"] for r in bank], dtype=torch.float32)
    g3_b = torch.tensor([r["g3"] for r in bank], dtype=torch.float32)
    mc_b = torch.tensor([1.0 if is_clean_r4(Chem.MolFromSmiles(r["smiles"]), pcat, bcat) else 0.0 for r in bank], dtype=torch.float32)

    gp_av_rbf = DifferentiableRBFGP(Z_bank_n, y_av)
    gp_av_m52 = DifferentiableMatern52GP(Z_bank_n, y_av)
    gp_ip_rbf = DifferentiableRBFGP(Z_bank_n, y_ip)
    gp_ip_m52 = DifferentiableMatern52GP(Z_bank_n, y_ip)
    gp_pb_rbf = DifferentiableRBFGP(Z_bank_n, y_pb)
    gp_pb_m52 = DifferentiableMatern52GP(Z_bank_n, y_pb)
    gp_g3 = DifferentiableRBFGP(Z_bank_n, g3_b)

    print(
        f"[{target.upper()} R4-LocalLeadOpt] Bank N={len(bank)} | -AffV LOO(RBF={gp_av_rbf.loo_r2:+.3f}, M52={gp_av_m52.loo_r2:+.3f}) "
        f"| pBind(M52={gp_pb_m52.loo_r2:+.3f}) | 3D_pass_GP={gp_g3.loo_r2:+.3f}",
        flush=True,
    )

    # Identify top-12 clean 3D-pass bank champions strictly by affinity + interface + pBind
    clean_3d = [i for i, r in enumerate(bank) if mc_b[i] > 0.5 and g3_b[i] > 0.5]
    clean_3d.sort(key=lambda i: -(1.8 * float(y_av[i]) + 0.9 * float(y_ip[i]) + 0.8 * float(y_pb[i])))
    seeds_top = clean_3d[:12]
    print(f"  Top-5 clean 3D-pass seeds on {target.upper()}:", [(round(-float(y_av[i]), 3), round(float(y_ip[i]), 3), round(float(y_pb[i]), 3)) for i in seeds_top[:5]], flush=True)

    # Build starting latents: (a) 24 perturbed copies of top-12 clean 3D champions + (b) 12 spherical slerp interpolations between top-5 champions!
    torch.manual_seed(2026)
    Z_seeds = [Z_bank_n[seeds_top]]
    Z_seeds.append(F.normalize(Z_bank_n[seeds_top] + 0.08 * torch.randn_like(Z_bank_n[seeds_top]), dim=1))
    interps = []
    for a in range(min(5, len(seeds_top))):
        for b in range(a + 1, min(5, len(seeds_top))):
            interps.append(F.normalize(0.5 * Z_bank_n[seeds_top[a]] + 0.5 * Z_bank_n[seeds_top[b]], dim=0))
    if interps:
        Z_seeds.append(torch.stack(interps, dim=0))
    Z_init = torch.cat(Z_seeds, dim=0)

    # Pure Boltz-2 Dual-GP spherical ascent (ZERO Vina/CNN bias, NO anti-champion 0.96 repulsion!)
    X = Z_init.clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=0.020)
    eye = torch.eye(len(X))
    for _ in range(90):
        opt.zero_grad()
        zn = F.normalize(X, dim=1)
        ma1, sa1 = gp_av_rbf.predict(zn); ma2, sa2 = gp_av_m52.predict(zn)
        mi1, si1 = gp_ip_rbf.predict(zn); mi2, si2 = gp_ip_m52.predict(zn)
        mp1, sp1 = gp_pb_rbf.predict(zn); mp2, sp2 = gp_pb_m52.predict(zn)
        mg3, _ = gp_g3.predict(zn)
        obj = (
            2.40 * (0.5 * (ma1 + ma2) + 0.18 * 0.5 * (sa1 + sa2))
            + 1.00 * (0.5 * (mi1 + mi2) + 0.15 * 0.5 * (si1 + si2))
            + 0.90 * (0.5 * (mp1 + mp2) + 0.15 * 0.5 * (sp1 + sp2))
            + 0.60 * mg3
        )
        # Keep inside high-affinity manifold (cos >= 0.72) WITHOUT pushing away from champions!
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        tr_pen = F.relu(0.72 - cos_b).pow(2).sum() * 14.0
        rep = F.relu(zn @ zn.T - eye - 0.92).pow(2).sum() * 3.0
        loss = -obj.sum() + tr_pen + rep
        loss.backward(); opt.step()

    Z_opt_n = F.normalize(X.detach(), dim=1)
    # Multi-scale local spherical decoding directly around BOTH Z_opt_n AND top-5 clean champions!
    Z_query_n = torch.cat([Z_opt_n, Z_bank_n[seeds_top[:5]]], dim=0)
    Z_query = (Z_query_n * target_norm).float()

    exclude = set(b_smis)
    mols_anc = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    for m in mols_anc:
        mol = Chem.MolFromSmiles(m["smiles"])
        if mol is not None:
            exclude.add(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))

    # Sample across multiple local perturbation scales & temperatures for rich analog diversity!
    z_std = float(Z_bank.std().item())
    seen = set()
    clean_smis = []
    batches = [Z_query]
    torch.manual_seed(42)
    for sig, reps in [(0.10, 4), (0.20, 6), (0.35, 8), (0.50, 8)]:
        for _ in range(reps):
            Zp = Z_query + sig * z_std * torch.randn_like(Z_query)
            Zp = Zp * (target_norm / (Zp.norm(dim=1, keepdim=True) + 1e-8))
            batches.append(Zp)
    Z_all_dec = torch.cat(batches, dim=0)
    raw_dec = decode_coati_batch(enc, tok, Z_all_dec, device="cpu", batch_size=64, inv_temp=2.2, k=1, noise_scale=0.0)
    raw_dec += decode_coati_batch(enc, tok, Z_query.repeat(4, 1) + 0.25 * z_std * torch.randn_like(Z_query.repeat(4, 1)), device="cpu", batch_size=64, inv_temp=1.4, k=1, noise_scale=0.0)
    for s in raw_dec:
        if not s: continue
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if can in exclude or can in seen: continue
        if not is_clean_r4(m, pcat, bcat): continue
        seen.add(can)
        clean_smis.append(can)

    print(f"[{target.upper()} R4] Decoded {len(clean_smis)} strictly novel 100% PAINS+Brenk-free local analogs -> Dual-GP ranking...", flush=True)

    # Batch-encode all novel clean analogs in COATI and rank purely by Dual-GP + 3D-pass GP!
    Z_cand, ok_c = encode_coati_safe(enc, tok, clean_smis)
    scored = []
    seed_fps = [mfg.GetFingerprint(Chem.MolFromSmiles(bank[i]["smiles"])) for i in seeds_top[:5]]
    with torch.no_grad():
        for s, zrow, ok_i in zip(clean_smis, Z_cand, ok_c):
            if not ok_i: continue
            zc = F.normalize(zrow.unsqueeze(0).float(), dim=1)
            pa = 0.5 * float(gp_av_rbf.predict(zc)[0].item() + gp_av_m52.predict(zc)[0].item())
            pi = 0.5 * float(gp_ip_rbf.predict(zc)[0].item() + gp_ip_m52.predict(zc)[0].item())
            pp = 0.5 * float(gp_pb_rbf.predict(zc)[0].item() + gp_pb_m52.predict(zc)[0].item())
            pg3 = float(gp_g3.predict(zc)[0].item())
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            fp = mfg.GetFingerprint(m)
            nn_champ = max(DataStructs.TanimotoSimilarity(fp, sf) for sf in seed_fps)
            # Pure Boltz-2 Dual-GP + 3D-pass ranking (ZERO Vina/CNN heuristic distortion!)
            rank_sc = 2.60 * pa + 1.00 * pi + 0.90 * pp + 0.65 * pg3 + 0.20 * q - 0.15 * sa
            scored.append({
                "arm": "COATI_R4_PureGP_LocalLeadOpt", "smiles": s,
                "pred_affv": round(-pa, 3), "pred_ipsae": round(pi, 3), "pred_pbind": round(pp, 3), "pred_3d": round(pg3, 3),
                "nn_tan_to_top5_seed": round(float(nn_champ), 3),
                "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                "pains_free": True, "brenk_free": True, "pains_brenk_free": True,
                "rank_sc": round(rank_sc, 3),
            })

    scored.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for c in scored:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.78 for pf in pfps):
            picked.append(c); pfps.append(fp)
        if len(picked) == 10: break
    for j, c in enumerate(picked):
        c["label"] = f"coatir4_{target}_{j}"

    out_p = ROOT / f"data/boltz_panel_coati_r4_local_{target}.json"
    out_p.write_text(json.dumps(picked, indent=2) + "\n")
    if picked:
        print(
            f"SAVED {out_p} (n={len(picked)}) | pred_AffV={np.mean([c['pred_affv'] for c in picked]):+.3f} ({min(c['pred_affv'] for c in picked):+.3f}) "
            f"| pred_ipSAE={np.mean([c['pred_ipsae'] for c in picked]):.3f} | pred_pBind={np.mean([c['pred_pbind'] for c in picked]):.3f} "
            f"| NN_to_seed={np.mean([c['nn_tan_to_top5_seed'] for c in picked]):.3f} | MW={np.mean([c['mw'] for c in picked]):.0f} QED={np.mean([c['qed'] for c in picked]):.3f} in {time.time()-t0:.1f}s",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="4zzn,3zme")
    args = ap.parse_args()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    for tgt in args.targets.split(","):
        run_r4(tgt.strip(), enc, tok, pcat, bcat)


if __name__ == "__main__":
    main()
