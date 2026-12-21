"""COATI R5v2 Strain-Free 4ZZN Push:
In P25, COATI R5 produced:
  - r5_4zzn_top1 (-0.731±0.111, ipSAE 0.797, pBind 0.757) -> beat the 4ZZN crystal (-0.708±0.014),
    YET failed 3D geometry (0/5) solely due to a strained 3-membered cyclopropene ring (C1=C(...)C1)!
  - r5_4zzn_top2 (-0.591±0.031, ipSAE 0.731, pBind 0.699) -> clean 5/5 (100%) 3D pass!

Here we add an explicit RDKit strained-ring filter (rejecting 3-membered unsaturated rings &
4-membered dienes/allenes) and densely sample strictly novel, 100% PAINS+Brenk-free, strain-free
analogs around our 5-seed-verified 5/5 3D 4ZZN champions (-0.607, -0.591, -0.391, -0.387) plus
the -0.731 basin (filtering out all cyclopropenes!), using our expanded N=480 5-seed-refined bank!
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
STRAINED_SMARTS = [
    Chem.MolFromSmarts("[r3]=[r3]"),   # cyclopropene / unsaturated 3-ring!
    Chem.MolFromSmarts("[r3]#[r3]"),   # cyclopropyne
    Chem.MolFromSmarts("[r4]=[r4]"),   # cyclobutene (often strained/distorted in Boltz-2!)
    Chem.MolFromSmarts("C=C=C"),       # allene
]


def is_strainfree_clean(mol, pcat, bcat):
    if mol is None: return False
    if pcat.HasMatch(mol) or bcat.HasMatch(mol): return False
    if any(mol.HasSubstructMatch(p) for p in STRAINED_SMARTS if p is not None): return False
    if not (18 <= mol.GetNumHeavyAtoms() <= 36): return False
    if float(Descriptors.MolWt(mol)) > 470.0: return False
    if float(QED.qed(mol)) < 0.50: return False
    if float(sascorer.calculateScore(mol)) > 3.8: return False
    return True


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()

    target = "4zzn"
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

    # Seed strictly from top strain-free clean 5-seed verified 4ZZN champions!
    clean_v = [i for i, r in enumerate(bank) if r["smiles"] in verified_smis and is_strainfree_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat)]
    clean_v.sort(key=lambda i: bank[i]["aff_val"])
    if len(clean_v) < 8:
        extra = [i for i, r in enumerate(bank) if i not in clean_v and r["g3"] >= 0.8 and is_strainfree_clean(Chem.MolFromSmiles(r["smiles"]), pcat, bcat)]
        extra.sort(key=lambda i: bank[i]["aff_val"])
        clean_v.extend(extra[: 8 - len(clean_v)])
    seeds_top = clean_v[:8]
    print(f"[4ZZN R5v2-StrainFree] Bank N={len(bank)} | Top-6 strain-free seeds AffV={[round(bank[i]['aff_val'], 3) for i in seeds_top[:6]]}", flush=True)

    torch.manual_seed(303)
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
        obj = (
            2.90 * (0.5 * (ma1 + ma2) + 0.18 * 0.5 * (sa1 + sa2))
            + 0.90 * (0.5 * (mi1 + mi2) + 0.15 * 0.5 * (si1 + si2))
            + 0.90 * (0.5 * (mp1 + mp2) + 0.15 * 0.5 * (sp1 + sp2))
            + 1.10 * mg3
        )
        cos_b = (zn @ Z_bank_n.T).max(dim=1).values
        loss = -obj.sum() + F.relu(0.66 - cos_b).pow(2).sum() * 12.0 + F.relu(zn @ zn.T - eye - 0.92).pow(2).sum() * 3.0
        loss.backward(); opt.step()

    Z_base = torch.cat([(F.normalize(X.detach(), dim=1) * target_norm).float(), (Z_bank_n[seeds_top[:5]] * target_norm).float()], dim=0)
    exclude = set(b_smis)
    for m in json.loads((ROOT / "data/pilot1_molecules.json").read_text()):
        mol = Chem.MolFromSmiles(m["smiles"])
        if mol: exclude.add(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))

    z_std = float(Z_bank.std().item())
    torch.manual_seed(777)
    raw_dec = []
    for inv_t, sigs in [(3.0, [(0.12, 6), (0.24, 8)]), (1.8, [(0.20, 8), (0.35, 10), (0.50, 10)]), (1.2, [(0.30, 8), (0.50, 8)])]:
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
        if not is_strainfree_clean(m, pcat, bcat): continue
        seen.add(can); clean_smis.append(can)

    print(f"[4ZZN R5v2-StrainFree] Decoded {len(clean_smis)} strictly novel strain-free clean analogs (from {len(raw_dec)} samples)...", flush=True)
    Z_cand, ok_c = encode_coati_safe(enc, tok, clean_smis)
    scored = []
    with torch.no_grad():
        for s, zrow, o in zip(clean_smis, Z_cand, ok_c):
            if not o: continue
            zc = F.normalize(zrow.unsqueeze(0).float(), dim=1)
            pa = 0.5 * float(gp_av_rbf.predict(zc)[0].item() + gp_av_m52.predict(zc)[0].item())
            pi = 0.5 * float(gp_ip_rbf.predict(zc)[0].item() + gp_ip_m52.predict(zc)[0].item())
            pp = 0.5 * float(gp_pb_rbf.predict(zc)[0].item() + gp_pb_m52.predict(zc)[0].item())
            pg3 = float(gp_g3.predict(zc)[0].item())
            m = Chem.MolFromSmiles(s)
            q = float(QED.qed(m)); sa = float(sascorer.calculateScore(m)); mw = float(Descriptors.MolWt(m))
            rank_sc = 2.90 * pa + 0.90 * pi + 0.90 * pp + 1.10 * pg3 + 0.25 * q - 0.15 * sa
            scored.append({
                "arm": "COATI_R5v2_StrainFree_4ZZN", "smiles": s,
                "pred_affv": round(-pa, 3), "pred_ipsae": round(pi, 3), "pred_pbind": round(pp, 3), "pred_3d": round(pg3, 3),
                "qed": round(q, 3), "sa": round(sa, 2), "mw": round(mw, 1),
                "pains_free": True, "brenk_free": True, "pains_brenk_free": True, "strain_free": True,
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
        c["label"] = f"coatir5sf_4zzn_{j}"
    out_p = ROOT / "data/boltz_panel_coati_r5v2_strainfree_4zzn.json"
    out_p.write_text(json.dumps(picked, indent=2) + "\n")
    print(f"SAVED {out_p} (n={len(picked)}) | pred_AffV={np.mean([c['pred_affv'] for c in picked]):+.3f} ({min(c['pred_affv'] for c in picked):+.3f}) | pred_ipSAE={np.mean([c['pred_ipsae'] for c in picked]):.3f} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
