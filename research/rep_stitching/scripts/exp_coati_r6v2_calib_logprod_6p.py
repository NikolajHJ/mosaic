"""COATI R6v2 Target-Calibrated Log-Product Multi-Objective across ALL 6 DBMol Targets:
In Phase 11B (COATI_R6_LogProd), switching to differentiable Log-Product + strict hygiene gate
(PAINS+Brenk-free, strain-free, no hypervalent [SH], SA <= 3.60) lifted 6-target 3D pass from
71.7% -> 93.8% (100% on 5/6 targets), lifted mean ipSAE 0.495 -> 0.570, and produced our all-time
BRD4 dual record (coatir6lp_brd4_5: 5-seed -1.399±0.014 / ipSAE 0.921±0.005; High-Fidelity
5-seed -2.018±0.017 / ipSAE 0.765±0.009 / SA 3.12 / 5/5 3D!).

Diagnosed why non-BRD4 targets traded AffV in R6: the fixed sigmoid center (-0.5) was saturated
for BRD4 (-1.3) yet too gentle for 2P15/3ZME/4ZZN/2IOK/3A2I where top clean bank molecules sit
around -0.3 to -0.8. Here we calibrate the AffV sigmoid center per target to each pocket's own
90th-percentile clean bank potency (`q90_neg_affv`) with steeper temperature (0.40) and higher
potency weight (2.50 vs 1.15 ipSAE + 0.85 pBind + 1.15 P_3D), combining the 94% 3D cleanliness
and high ipSAE of R6 with the strong negative AffV of R5 across ALL 6 targets!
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
from exp_coati_r6_logprod_6p import is_hygiene_clean
from exp_r3v2_cnn_ablation_4zzn_3zme import collect_expanded_bank
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def calib_logprod(neg_affv, ipsae, pbind, p3d, center_neg_affv: float):
    p_aff = torch.sigmoid((neg_affv - center_neg_affv) / 0.42).clamp(0.02, 0.995)
    p_ip = ipsae.clamp(0.05, 0.995)
    p_pb = pbind.clamp(0.05, 0.995)
    p_3d = p3d.clamp(0.15, 0.995)
    return 2.55 * torch.log(p_aff) + 1.15 * torch.log(p_ip) + 0.85 * torch.log(p_pb) + 1.15 * torch.log(p_3d)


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

    # Target-calibrated center: 90th percentile of clean 3D-passing bank molecules' -AffV!
    clean_neg_avs = [-r["aff_val"] for r in bank if r["g3"] >= 0.8]
    center_na = float(np.percentile(clean_neg_avs, 90)) if len(clean_neg_avs) >= 10 else float(np.percentile(y_av.numpy(), 90))

    gp_av_rbf = DifferentiableRBFGP(Z_bank_n, y_av)
    gp_av_m52 = DifferentiableMatern52GP(Z_bank_n, y_av)
    gp_ip_rbf = DifferentiableRBFGP(Z_bank_n, y_ip)
    gp_ip_m52 = DifferentiableMatern52GP(Z_bank_n, y_ip)
    gp_pb_rbf = DifferentiableRBFGP(Z_bank_n, y_pb)
    gp_pb_m52 = DifferentiableMatern52GP(Z_bank_n, y_pb)
    gp_g3 = DifferentiableRBFGP(Z_bank_n, g3_b)

    bank_lp = calib_logprod(y_av, y_ip, y_pb, g3_b, center_na).tolist()
    clean_idx = [i for i, r in enumerate(bank) if r["g3"] >= 0.8 and is_hygiene_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat)]
    clean_idx.sort(key=lambda i: -bank_lp[i])
    # Also ensure the top-2 raw potency 5-seed clean leads enter the seed set so high-potency basins are explored!
    pot_idx = sorted(clean_idx, key=lambda i: bank[i]["aff_val"])[:3]
    seeds_top = list(dict.fromkeys(clean_idx[:6] + pot_idx))[:8]
    print(f"[{target.upper()} R6v2-CalibLP] Bank N={len(bank)} | q90_center={-center_na:+.3f} | Top-4 seeds: "
          + ", ".join(f"({bank[i]['aff_val']:+.2f}/ip={bank[i]['ipsae']:.2f})" for i in seeds_top[:4]), flush=True)

    torch.manual_seed(620 + seed_offset)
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
        pa = 0.5 * (ma1 + ma2) + 0.16 * 0.5 * (sa1 + sa2)
        pi = 0.5 * (mi1 + mi2) + 0.14 * 0.5 * (si1 + si2)
        pp = 0.5 * (mp1 + mp2) + 0.14 * 0.5 * (sp1 + sp2)
        obj = calib_logprod(pa, pi, pp, mg3, center_na)
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        loss = -obj.sum() + F.relu(0.66 - cos_b).pow(2).sum() * 12.0 + F.relu(zn @ zn.T - eye - 0.90).pow(2).sum() * 3.5
        loss.backward(); opt.step()

    Z_base = torch.cat([(F.normalize(X.detach(), dim=1) * target_norm).float(), (Z_bank_n[seeds_top[:5]] * target_norm).float()], dim=0)
    exclude = set(b_smis) | anc_exclude

    z_std = float(Z_bank.std().item())
    torch.manual_seed(920 + seed_offset)
    raw_dec = []
    for inv_t, sigs in [(3.0, [(0.10, 6), (0.22, 8)]), (1.8, [(0.18, 8), (0.32, 10), (0.48, 8)]), (1.2, [(0.28, 6), (0.46, 6)])]:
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
            lp_val = float(calib_logprod(pa, pi, pp, pg3, center_na).item())
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            rank_sc = lp_val + 0.30 * q - 0.15 * sa
            scored.append({
                "arm": f"COATI_R6v2_CalibLP_{target.upper()}", "smiles": s,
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
        c["label"] = f"coatir6v2_{target}_{j}"
    out_p = ROOT / f"data/boltz_panel_coati_r6v2_caliblp_{target}.json"
    out_p.write_text(json.dumps(picked, indent=2) + "\n")
    print(f"SAVED {out_p} (n={len(picked)}, pool={len(clean_smis)}) | pred_AffV={np.mean([c['pred_affv'] for c in picked]):+.3f} (best {min(c['pred_affv'] for c in picked):+.3f}) | pred_ipSAE={np.mean([c['pred_ipsae'] for c in picked]):.3f} | SA={np.mean([c['sa'] for c in picked]):.2f} in {time.time()-t0:.1f}s", flush=True)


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
