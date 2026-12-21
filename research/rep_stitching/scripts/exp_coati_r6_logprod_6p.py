"""Upgrade 2 + 4 (COATI R6 Log-Product Multi-Objective + Strict Hygiene Gate across ALL 6 DBMol Targets):
Adopts two key lessons from the Graph Search calibration & clean-gate findings directly into
our continuous latent-space COATI optimization:
  1. Differentiable Log-Product Multi-Objective inside COATI 142M latent space:
         L_logprod(z) = w_a * log(sigmoid((0.5 - pred_AffV(z)) / 0.65))
                      + w_i * log(clamp(pred_ipSAE(z), 0.05, 0.99))
                      + w_p * log(clamp(pred_pBind(z), 0.05, 0.99))
                      + w_g * log(clamp(pred_3D(z),    0.15, 0.99))
     Prevents single-metric exploitation (e.g., linear weighting trading ipSAE down to 0.26 on
     3ZME and 2IOK in R5v2 to chase raw AffV) by forcing ALL FOUR axes jointly high!
  2. Strict Hygiene Gate:
       - 100% PAINS + Brenk free
       - Strained-ring SMARTS filter ([r3]=[r3], [r3]#[r3], [r4]=[r4], C=C=C)
       - Hypervalent sulfur filter ([#16;X3,X4;H1,H2]) (Graph Search Stage 9A finding)
       - Tight medicinal-chemistry envelope: 18 <= heavy <= 34, MW <= 455, QED >= 0.55, Ertl SA <= 3.60!
  3. Zero crystal leakage (strictly excluded by arm, label & canonical SMILES) and exact 5-seed
     means overlaid onto the expanded Boltz-2 bank for all 6 well-folded DBMol targets!

Emits 6 clean 8-molecule panels (`data/boltz_panel_coati_r6_logprod_{t}.json`, 48 total).
"""
import json, sys, time, types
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

from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from exp_coati_denovo_pilot import decode_coati_batch
from exp_coati_r2_medchem_clean import build_cats, encode_coati_safe
from exp_coati_r3_medchem_clean import DifferentiableMatern52GP
from exp_coati_r5_5seed_champion_push import overlay_5seed_means
from exp_r3v2_cnn_ablation_4zzn_3zme import collect_expanded_bank
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]

HYGIENE_SMARTS = [
    Chem.MolFromSmarts("[r3]=[r3]"),
    Chem.MolFromSmarts("[r3]#[r3]"),
    Chem.MolFromSmarts("[r4]=[r4]"),
    Chem.MolFromSmarts("C=C=C"),
    Chem.MolFromSmarts("[#16;X3,X4;H1,H2]"),  # hypervalent [SH] artifact filter
]


def is_hygiene_clean(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if any(mol.HasSubstructMatch(p) for p in HYGIENE_SMARTS if p is not None): return False
    if not (18 <= mol.GetNumHeavyAtoms() <= 34): return False
    if float(Descriptors.MolWt(mol)) > 455.0: return False
    if float(QED.qed(mol)) < 0.55: return False
    if float(sascorer.calculateScore(mol)) > 3.60: return False
    return True


def logprod_score_t(neg_affv, ipsae, pbind, p3d):
    p_aff = torch.sigmoid((neg_affv + 0.5) / 0.65).clamp(0.03, 0.995)
    p_ip = ipsae.clamp(0.05, 0.995)
    p_pb = pbind.clamp(0.05, 0.995)
    p_3d = p3d.clamp(0.15, 0.995)
    return 1.60 * torch.log(p_aff) + 1.35 * torch.log(p_ip) + 1.00 * torch.log(p_pb) + 1.15 * torch.log(p_3d)


def run_target(target, enc, tok, pcat, bcat, anc_exclude, mfg, seed_offset):
    t0 = time.time()
    bank_raw = collect_expanded_bank(target)
    bank, verified_smis = overlay_5seed_means(target, bank_raw)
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

    gp_av_rbf = DifferentiableRBFGP(Z_bank_n, y_av)
    gp_av_m52 = DifferentiableMatern52GP(Z_bank_n, y_av)
    gp_ip_rbf = DifferentiableRBFGP(Z_bank_n, y_ip)
    gp_ip_m52 = DifferentiableMatern52GP(Z_bank_n, y_ip)
    gp_pb_rbf = DifferentiableRBFGP(Z_bank_n, y_pb)
    gp_pb_m52 = DifferentiableMatern52GP(Z_bank_n, y_pb)
    gp_g3 = DifferentiableRBFGP(Z_bank_n, g3_b)

    # Seed from top log-product hygiene-clean bank molecules (strongly favoring high AffV AND high ipSAE AND 3D!)
    bank_lp = logprod_score_t(y_av, y_ip, y_pb, g3_b).tolist()
    clean_idx = [i for i, r in enumerate(bank) if r["g3"] >= 0.8 and is_hygiene_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat)]
    clean_idx.sort(key=lambda i: -bank_lp[i])
    seeds_top = clean_idx[:8]
    print(f"[{target.upper()} R6-LogProd] Bank N={len(bank)} (5s={len(verified_smis)}) | Top-4 seeds: "
          + ", ".join(f"({bank[i]['aff_val']:+.2f}/ip={bank[i]['ipsae']:.2f})" for i in seeds_top[:4]), flush=True)

    torch.manual_seed(606 + seed_offset)
    Z_parts = [Z_bank_n[seeds_top], F.normalize(Z_bank_n[seeds_top] + 0.10 * torch.randn_like(Z_bank_n[seeds_top]), dim=1)]
    for a in range(min(5, len(seeds_top))):
        for b in range(a + 1, min(5, len(seeds_top))):
            Z_parts.append(F.normalize(0.5 * Z_bank_n[seeds_top[a]] + 0.5 * Z_bank_n[seeds_top[b]], dim=0).unsqueeze(0))
    Z_init = torch.cat(Z_parts, dim=0)

    X = Z_init.clone().detach().float().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=0.022)
    eye = torch.eye(len(X))
    for _ in range(95):
        opt.zero_grad()
        zn = F.normalize(X, dim=1)
        ma1, sa1 = gp_av_rbf.predict(zn); ma2, sa2 = gp_av_m52.predict(zn)
        mi1, si1 = gp_ip_rbf.predict(zn); mi2, si2 = gp_ip_m52.predict(zn)
        mp1, sp1 = gp_pb_rbf.predict(zn); mp2, sp2 = gp_pb_m52.predict(zn)
        mg3, _ = gp_g3.predict(zn)
        pa = 0.5 * (ma1 + ma2) + 0.15 * 0.5 * (sa1 + sa2)
        pi = 0.5 * (mi1 + mi2) + 0.15 * 0.5 * (si1 + si2)
        pp = 0.5 * (mp1 + mp2) + 0.15 * 0.5 * (sp1 + sp2)
        obj = logprod_score_t(pa, pi, pp, mg3)
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        loss = -obj.sum() + F.relu(0.66 - cos_b).pow(2).sum() * 12.0 + F.relu(zn @ zn.T - eye - 0.90).pow(2).sum() * 3.5
        loss.backward(); opt.step()

    Z_base = torch.cat([(F.normalize(X.detach(), dim=1) * target_norm).float(), (Z_bank_n[seeds_top[:5]] * target_norm).float()], dim=0)
    exclude = set(b_smis) | anc_exclude

    z_std = float(Z_bank.std().item())
    torch.manual_seed(888 + seed_offset)
    raw_dec = []
    for inv_t, sigs in [(3.0, [(0.12, 6), (0.24, 8)]), (1.8, [(0.20, 8), (0.35, 10), (0.50, 8)]), (1.2, [(0.30, 6), (0.50, 6)])]:
        batches = []
        for sig, reps in sigs:
            for _ in range(reps):
                Zp = Z_base + sig * z_std * torch.randn_like(Z_base)
                Zp = Zp * (target_norm / (Zp.norm(dim=1, keepdim=True) + 1e-8))
                batches.append(Zp)
        raw_dec.extend(decode_coati_batch(enc, tok, torch.cat(batches, dim=0), device="cpu", batch_size=64, inv_temp=inv_t, k=1, noise_scale=0.0))

    seen, clean_smis = set(), []
    for s in raw_dec:
        if not s: continue
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if can in exclude or can in seen: continue
        if not is_hygiene_clean(m, pcat, bcat): continue
        seen.add(can); clean_smis.append(can)

    Z_cand, ok_c = encode_coati_safe(enc, tok, clean_smis)
    scored = []
    with torch.no_grad():
        for s, zrow, o in zip(clean_smis, Z_cand, ok_c):
            if not o: continue
            zc = F.normalize(zrow.unsqueeze(0).float(), dim=1)
            pa = 0.5 * (gp_av_rbf.predict(zc)[0] + gp_av_m52.predict(zc)[0])
            pi = 0.5 * (gp_ip_rbf.predict(zc)[0] + gp_ip_m52.predict(zc)[0])
            pp = 0.5 * (gp_pb_rbf.predict(zc)[0] + gp_pb_m52.predict(zc)[0])
            pg3 = gp_g3.predict(zc)[0]
            lp_val = float(logprod_score_t(pa, pi, pp, pg3).item())
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            rank_sc = lp_val + 0.35 * q - 0.15 * sa
            scored.append({
                "arm": f"COATI_R6_LogProd_{target.upper()}", "smiles": s,
                "pred_affv": round(-float(pa.item()), 3), "pred_ipsae": round(float(pi.item()), 3),
                "pred_pbind": round(float(pp.item()), 3), "pred_3d": round(float(pg3.item()), 3),
                "pred_logprod": round(lp_val, 3),
                "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                "pains_free": True, "brenk_free": True, "pains_brenk_free": True, "hygiene_strict": True,
                "rank_sc": round(rank_sc, 3),
            })
    scored.sort(key=lambda x: -x["rank_sc"])
    picked, pfps = [], []
    for c in scored:
        fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
            picked.append(c); pfps.append(fp)
        if len(picked) == 8: break
    for j, c in enumerate(picked):
        c["label"] = f"coatir6lp_{target}_{j}"
    out_p = ROOT / f"data/boltz_panel_coati_r6_logprod_{target}.json"
    out_p.write_text(json.dumps(picked, indent=2) + "\n")
    print(f"SAVED {out_p} (n={len(picked)}, pool={len(clean_smis)}) | pred_AffV={np.mean([c['pred_affv'] for c in picked]):+.3f} | pred_ipSAE={np.mean([c['pred_ipsae'] for c in picked]):.3f} | SA={np.mean([c['sa'] for c in picked]):.2f} in {time.time()-t0:.1f}s", flush=True)


def main():
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    anc_exclude = set()
    for m in json.loads((ROOT / "data/pilot1_molecules.json").read_text()):
        mol = Chem.MolFromSmiles(m["smiles"])
        if mol: anc_exclude.add(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
    for k, tgt in enumerate(STD6):
        run_target(tgt, enc, tok, pcat, bcat, anc_exclude, mfg, seed_offset=100 * (k + 1))


if __name__ == "__main__":
    main()
