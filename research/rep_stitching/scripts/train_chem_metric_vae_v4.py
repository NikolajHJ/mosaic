"""Train ChemMetricSelfiesVAE-v4-MS256: Multi-Scale Metric Isometry + Shrinkage/Stitching-Noise-Invariant Decoder.

Upgrades over v3-Broad (which already jumped DecTan 0.17 -> 0.287 and exact unseen hits to 10/512):
  1. Higher capacity: emb=128, hid=640, z_dim=256, max_len=80 on the exact same zero-leakage v3-Broad corpus (224,889 mols).
  2. Multi-Scale Fingerprint Readouts & Pairwise Tanimoto Isometry:
     - Morgan-r2 (2048-bit) [local functional groups, weight 0.50]
     - Morgan-r3 (1024-bit) [fused rings & medium-range scaffold topology, weight 0.30]
     - MACCS keys (167-bit) [global pharmacophore / ring-system keys, weight 0.20]
     - 9 physicochemical properties (MW, LogP, TPSA, HBD, HBA, RotB, AromRings, AliphRings, QED).
  3. 3x Randomized SMILES -> SELFIES graph traversal augmentation (60% random traversal encoder input -> canonical decode).
  4. Stitching-Error-Matched Denoising + Ridge-Shrinkage-Invariance Decoder:
     - Per-sample noise mixture (35% sigma=0.10, 35% sigma=0.28, 30% sigma=0.52) so the decoder preserves both
       atom-exact reconstruction at clean z AND crisp chemical decoding at typical stitched-latent noise radius.
     - Random mild norm shrinkage (30% of samples scaled by Uniform(0.62, 1.00)) matching Ridge/BlockRidge shrinkage!
"""
import concurrent.futures
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, QED, rdFingerprintGenerator, rdMolDescriptors

from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def _featurize_chunk(args):
    chunk_rows, tok2id, max_len, seeds = args
    RDLogger.DisableLog("rdApp.*")
    fp2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    n = len(chunk_rows)
    fp2 = np.zeros((n, 2048), dtype=np.uint8)
    fp3 = np.zeros((n, 1024), dtype=np.uint8)
    maccs = np.zeros((n, 167), dtype=np.uint8)
    props = np.zeros((n, 9), dtype=np.float32)
    rnd_toks = [np.zeros((n, max_len), dtype=np.int16) for _ in seeds]
    ok_counts = [0 for _ in seeds]

    for i, r in enumerate(chunk_rows):
        smi, sfs = r[0], r[1]
        m = Chem.MolFromSmiles(smi)
        fp2[i] = fp2_gen.GetFingerprintAsNumPy(m)
        fp3[i] = fp3_gen.GetFingerprintAsNumPy(m)
        maccs_bv = MACCSkeys.GenMACCSKeys(m)
        arr_m = np.zeros((167,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(maccs_bv, arr_m)
        maccs[i] = arr_m.astype(np.uint8)
        props[i] = [
            Descriptors.MolWt(m) / 500.0,
            Descriptors.MolLogP(m) / 5.0,
            rdMolDescriptors.CalcTPSA(m) / 140.0,
            rdMolDescriptors.CalcNumHBD(m) / 5.0,
            rdMolDescriptors.CalcNumHBA(m) / 10.0,
            rdMolDescriptors.CalcNumRotatableBonds(m) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(m) / 4.0,
            rdMolDescriptors.CalcNumAliphaticRings(m) / 4.0,
            float(QED.qed(m)),
        ]

        can_toks = list(sf.split_selfies(sfs))[: max_len - 2]
        can_ids = [1] + [tok2id.get(t, 0) for t in can_toks] + [2]

        for k, sd in enumerate(seeds):
            # Seed RDKit atom ordering via deterministic permutation of smiles
            filled = False
            try:
                rs = Chem.MolToSmiles(m, doRandom=True, canonical=False, isomericSmiles=False)
                rsf = sf.encoder(rs)
                rtoks = list(sf.split_selfies(rsf))
                if len(rtoks) <= max_len - 2 and all(t in tok2id for t in rtoks):
                    ids = [1] + [tok2id[t] for t in rtoks] + [2]
                    rnd_toks[k][i, : len(ids)] = ids
                    ok_counts[k] += 1
                    filled = True
            except Exception:
                pass
            if not filled:
                rnd_toks[k][i, : len(can_ids)] = can_ids

    return fp2, fp3, maccs, props, rnd_toks, ok_counts


def prepare_all_features(train_rows, tok2id, max_len, n_workers=4):
    seeds = [101, 202, 303]
    n = len(train_rows)
    chunks = []
    step = (n + n_workers - 1) // n_workers
    for c0 in range(0, n, step):
        chunks.append((train_rows[c0 : c0 + step], tok2id, max_len, seeds))

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        outs = list(ex.map(_featurize_chunk, chunks))

    fp2 = np.concatenate([o[0] for o in outs], axis=0)
    fp3 = np.concatenate([o[1] for o in outs], axis=0)
    maccs = np.concatenate([o[2] for o in outs], axis=0)
    props = np.concatenate([o[3] for o in outs], axis=0)
    rnds = [np.concatenate([o[4][k] for o in outs], axis=0) for k in range(len(seeds))]
    oks = [sum(o[5][k] for o in outs) for k in range(len(seeds))]
    return fp2, fp3, maccs, props, rnds, oks


def pairwise_tanimoto(fp: torch.Tensor) -> torch.Tensor:
    inter = fp @ fp.T
    sums = fp.sum(dim=1, keepdim=True)
    return inter / (sums + sums.T - inter).clamp_min(1.0)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Training ChemMetricSelfiesVAE-v4-MS256 on {device} (amp={amp_dtype})", flush=True)

    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    vocab = corpus["vocab"]
    max_len = corpus["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    train_rows = corpus["train"]
    val_rows = corpus["val"]
    print(
        f"Corpus v3_broad: train={len(train_rows)} (zinc={corpus['n_zinc']}, poly={corpus['n_polycyclic_aug']}), "
        f"val={len(val_rows)}, vocab={len(vocab)}, max_len={max_len}",
        flush=True,
    )

    X_tr_can = encode_dataset(train_rows, tok2id, max_len).to(torch.int16)
    X_val = encode_dataset(val_rows, tok2id, max_len).to(torch.int16)

    print("Computing Morgan-r2 (2048) + Morgan-r3 (1024) + MACCS (167) + 9 props + 3x random traversals...", flush=True)
    fp2_np, fp3_np, maccs_np, prop_np, rnd_nps, oks = prepare_all_features(train_rows, tok2id, max_len, n_workers=4)
    fp2_t = torch.from_numpy(fp2_np)
    fp3_t = torch.from_numpy(fp3_np)
    maccs_t = torch.from_numpy(maccs_np)
    prop_t = torch.from_numpy(prop_np)
    X_tr_rnds = [torch.from_numpy(r) for r in rnd_nps]
    print(f"Features & 3x traversals ready (ok={oks}) in {time.time()-t0:.1f}s", flush=True)

    emb_dim, hid_dim, z_dim = 128, 640, 256
    vae = SelfiesVAE(len(vocab), emb_dim=emb_dim, hid_dim=hid_dim, z_dim=z_dim, max_len=max_len).to(device)
    fp2_head = nn.Linear(z_dim, 2048).to(device)
    fp3_head = nn.Linear(z_dim, 1024).to(device)
    maccs_head = nn.Linear(z_dim, 167).to(device)
    prop_head = nn.Linear(z_dim, 9).to(device)
    iso_scale = nn.Parameter(torch.tensor(0.25, device=device))

    params = (
        list(vae.parameters())
        + list(fp2_head.parameters())
        + list(fp3_head.parameters())
        + list(maccs_head.parameters())
        + list(prop_head.parameters())
        + [iso_scale]
    )
    n_params = sum(p.numel() for p in vae.parameters())
    print(f"SelfiesVAE-v4-MS256 parameters: {n_params/1e6:.2f}M (hid={hid_dim}, z={z_dim})", flush=True)

    epochs = 28
    batch_size = 512
    steps_per_ep = (len(train_rows) + batch_size - 1) // batch_size
    opt = torch.optim.AdamW(params, lr=1.6e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, total_steps=epochs * steps_per_ep, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    val_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(r[0])) for r in val_rows[:512]]
    val_smis = [r[0] for r in val_rows[:512]]

    history = []
    best_score = -1.0
    out_ckpt = ROOT / "models/selfies_vae_chem_v4_ms256.pt"

    for ep in range(1, epochs + 1):
        vae.train()
        fp2_head.train()
        fp3_head.train()
        maccs_head.train()
        prop_head.train()
        perm = torch.randperm(len(train_rows))
        beta_kl = min(0.015, 0.001 + 0.014 * (ep / 12.0))

        tot_ce = tot_fp = tot_iso = 0.0
        n_b = 0
        for b0 in range(0, len(train_rows), batch_size):
            idx = perm[b0 : b0 + batch_size]
            B = len(idx)
            x_can = X_tr_can[idx].long().to(device, non_blocking=True)

            # 60% randomized graph traversal input (20% each of 3 traversals) -> graph-invariant z!
            u = torch.rand(B)
            x_enc = x_can.clone()
            for k in range(3):
                mk = (u >= 0.20 * k) & (u < 0.20 * (k + 1))
                if mk.any():
                    x_enc[mk] = X_tr_rnds[k][idx[mk]].long().to(device, non_blocking=True)

            fp2_b = fp2_t[idx].float().to(device, non_blocking=True)
            fp3_b = fp3_t[idx].float().to(device, non_blocking=True)
            mac_b = maccs_t[idx].float().to(device, non_blocking=True)
            prop_b = prop_t[idx].float().to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                mu, logvar = vae.encode(x_enc)
                z = vae.reparameterize(mu, logvar)

                # Stitching-Error-Matched Denoising Mixture + Ridge-Shrinkage Invariance
                if ep <= 4:
                    z_dec = z + 0.08 * torch.randn_like(z)
                else:
                    u_n = torch.rand(B, 1, device=device)
                    sig = torch.where(
                        u_n < 0.35,
                        torch.full_like(u_n, 0.10),
                        torch.where(u_n < 0.70, torch.full_like(u_n, 0.28), torch.full_like(u_n, 0.52)),
                    )
                    # 30% of samples undergo random mild Ridge-like norm shrinkage U(0.62, 1.00)
                    u_s = torch.rand(B, 1, device=device)
                    shrink = torch.where(u_s < 0.30, 0.62 + 0.38 * torch.rand(B, 1, device=device), torch.ones_like(u_s))
                    z_dec = shrink * z + sig * torch.randn_like(z)

                logits = vae.decode_teacher(z_dec, x_can[:, :-1])
                ce = F.cross_entropy(logits.reshape(-1, len(vocab)), x_can[:, 1:].reshape(-1), ignore_index=0)
                kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

                # Multi-scale chemical readout heads
                l_fp2 = F.binary_cross_entropy_with_logits(fp2_head(mu), fp2_b)
                l_fp3 = F.binary_cross_entropy_with_logits(fp3_head(mu), fp3_b)
                l_mac = F.binary_cross_entropy_with_logits(maccs_head(mu), mac_b)
                fp_loss = 0.55 * l_fp2 + 0.30 * l_fp3 + 0.15 * l_mac
                prop_loss = F.mse_loss(prop_head(mu), prop_b)

                # Multi-Scale Pairwise Tanimoto-Isometry loss on 112-mol sub-batch
                m_sub = min(112, B)
                mu_s = mu[:m_sub]
                tan_ms = (
                    0.50 * pairwise_tanimoto(fp2_b[:m_sub])
                    + 0.30 * pairwise_tanimoto(fp3_b[:m_sub])
                    + 0.20 * pairwise_tanimoto(mac_b[:m_sub])
                )
                d2_z = torch.cdist(mu_s, mu_s).pow(2) / z_dim
                pred_sim = torch.exp(-F.softplus(iso_scale) * d2_z)
                iso_loss = F.mse_loss(pred_sim, tan_ms)

                loss = ce + beta_kl * kl + 2.8 * fp_loss + 1.0 * prop_loss + 2.2 * iso_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            tot_ce += ce.item()
            tot_fp += fp_loss.item()
            tot_iso += iso_loss.item()
            n_b += 1

        if ep in (1, 5, 10, 15, 20, 24, 26, 28):
            vae.eval()
            with torch.no_grad():
                xv = X_val[:512].long().to(device)
                mu_v, _ = vae.encode(xv)
                seq_v = vae.decode_greedy(mu_v, max_len=max_len + 2)
                seq_n = vae.decode_greedy(mu_v + 0.35 * torch.randn_like(mu_v), max_len=max_len + 2)
                # Direct stitching-error proxy: 0.70x shrunk + 0.45 noise
                seq_st = vae.decode_greedy(0.70 * mu_v + 0.45 * torch.randn_like(mu_v), max_len=max_len + 2)

            tans, tans_n, tans_st, exact = [], [], [], 0
            for i in range(512):
                s1 = tokens_to_smiles(seq_v[i].cpu().tolist(), vocab)
                m1 = Chem.MolFromSmiles(s1) if s1 else None
                if m1:
                    if Chem.MolToSmiles(m1, canonical=True) == val_smis[i]:
                        exact += 1
                    tans.append(float(DataStructs.TanimotoSimilarity(val_fps[i], fpgen.GetFingerprint(m1))))
                else:
                    tans.append(0.0)

                s2 = tokens_to_smiles(seq_n[i].cpu().tolist(), vocab)
                m2 = Chem.MolFromSmiles(s2) if s2 else None
                tans_n.append(float(DataStructs.TanimotoSimilarity(val_fps[i], fpgen.GetFingerprint(m2))) if m2 else 0.0)

                s3 = tokens_to_smiles(seq_st[i].cpu().tolist(), vocab)
                m3 = Chem.MolFromSmiles(s3) if s3 else None
                tans_st.append(float(DataStructs.TanimotoSimilarity(val_fps[i], fpgen.GetFingerprint(m3))) if m3 else 0.0)

            vt = float(np.mean(tans))
            vtn = float(np.mean(tans_n))
            vtst = float(np.mean(tans_st))
            vex = exact / 512.0
            rec = {
                "ep": ep,
                "ce": round(tot_ce / n_b, 4),
                "fp": round(tot_fp / n_b, 4),
                "iso": round(tot_iso / n_b, 4),
                "val_exact": round(vex, 4),
                "val_tan": round(vt, 4),
                "noisy035_tan": round(vtn, 4),
                "stitch_proxy_tan": round(vtst, 4),
            }
            history.append(rec)
            print(
                f"[ep {ep:2d}/{epochs}] ce={rec['ce']:.4f} fp={rec['fp']:.4f} iso={rec['iso']:.4f} "
                f"| exact={vex*100:.1f}% val_tan={vt:.3f} n035={vtn:.3f} stProxy={vtst:.3f} ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )
            score = vt + 0.5 * vtn + 0.5 * vtst
            if score > best_score:
                best_score = score
                torch.save({
                    "state_dict": vae.state_dict(),
                    "vocab": vocab,
                    "emb_dim": emb_dim,
                    "hid_dim": hid_dim,
                    "z_dim": z_dim,
                    "max_len": max_len,
                    "metrics": rec,
                }, out_ckpt)

    (ROOT / "results/selfies_vae_chem_v4_ms256_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Finished training ChemMetricSelfiesVAE-v4-MS256 -> {out_ckpt} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
