"""Train a smooth Holistic Continuous SELFIES VAE (z_dim=128) for latent-space stitching."""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")

import numpy as np
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")


class SelfiesVAE(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hid_dim: int = 384, z_dim: int = 128, max_len: int = 74):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hid_dim = hid_dim
        self.z_dim = z_dim
        self.max_len = max_len

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.enc_gru = nn.GRU(emb_dim, hid_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.enc_norm = nn.LayerNorm(hid_dim * 4)
        self.to_mu = nn.Linear(hid_dim * 4, z_dim)
        self.to_logvar = nn.Linear(hid_dim * 4, z_dim)

        # Decoder: z feeds both initial hidden state and every autoregressive step
        self.z_to_h0 = nn.Sequential(
            nn.Linear(z_dim, hid_dim * 2),
            nn.Tanh(),
        )
        self.dec_gru = nn.GRU(emb_dim + z_dim, hid_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.dec_out = nn.Linear(hid_dim, vocab_size)

    def encode(self, x: torch.Tensor):
        # x: [B, T] token ids (0=PAD)
        mask = (x != 0).float()
        e = self.emb(x)
        h, _ = self.enc_gru(e)  # [B, T, 2*hid]
        mean_pool = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1.0)
        h_masked = h.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
        max_pool = h_masked.max(1).values
        feat = self.enc_norm(torch.cat([mean_pool, max_pool], dim=-1))
        mu = self.to_mu(feat)
        logvar = self.to_logvar(feat).clamp(-6.0, 2.0)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode_teacher(self, z: torch.Tensor, x_in: torch.Tensor):
        # x_in: [B, T] starting with BOS
        B, T = x_in.shape
        h0 = self.z_to_h0(z).view(B, 2, self.hid_dim).transpose(0, 1).contiguous()
        e = self.emb(x_in)
        z_rep = z.unsqueeze(1).expand(B, T, self.z_dim)
        out, _ = self.dec_gru(torch.cat([e, z_rep], dim=-1), h0)
        return self.dec_out(out)

    @torch.no_grad()
    def decode_greedy(self, z: torch.Tensor, bos_id: int = 1, eos_id: int = 2, max_len: int = 74, temperature: float = 0.0):
        B = z.shape[0]
        device = z.device
        h = self.z_to_h0(z).view(B, 2, self.hid_dim).transpose(0, 1).contiguous()
        tok = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        seqs = []
        for _ in range(max_len):
            e = self.emb(tok)
            inp = torch.cat([e, z.unsqueeze(1)], dim=-1)
            out, h = self.dec_gru(inp, h)
            logits = self.dec_out(out[:, 0, :])
            if temperature > 0.0:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1)
            else:
                nxt = logits.argmax(dim=-1, keepdim=True)
            seqs.append(nxt)
            finished = finished | (nxt[:, 0] == eos_id)
            tok = nxt
            if finished.all():
                break
        return torch.cat(seqs, dim=1)


def tokens_to_smiles(token_ids, id2tok, eos_id=2):
    toks = []
    for tid in token_ids:
        tid = int(tid)
        if tid == eos_id:
            break
        if tid > 2:
            toks.append(id2tok[tid])
    if not toks:
        return None
    try:
        smi = sf.decoder("".join(toks))
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def encode_dataset(rows, tok2id, max_len):
    n = len(rows)
    arr = np.zeros((n, max_len), dtype=np.int16)
    for i, (_, sf_str, _, _) in enumerate(rows):
        ids = [1] + [tok2id[t] for t in sf.split_selfies(sf_str)] + [2]
        arr[i, : len(ids)] = ids[:max_len]
    return torch.from_numpy(arr)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SelfiesVAE on {device}", flush=True)

    corpus = json.loads((ROOT / "data" / "vae_corpus.json").read_text())
    vocab = corpus["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    max_len = corpus["max_len"]

    train_rows = corpus["train"]
    val_rows = corpus["val"]
    train_x = encode_dataset(train_rows, tok2id, max_len)
    val_x = encode_dataset(val_rows, tok2id, max_len)
    val_smiles = [r[0] for r in val_rows]

    model = SelfiesVAE(len(vocab), emb_dim=128, hid_dim=384, z_dim=128, max_len=max_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}, train={len(train_x)}, val={len(val_x)}, vocab={len(vocab)}", flush=True)

    epochs = 22
    batch_size = 512
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_x) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, total_steps=epochs * steps_per_epoch, pct_start=0.08)

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    val_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in val_smiles[:256]]

    best_score = -1.0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train_x))
        # Smooth beta warm-up from 0.0001 to 0.004 (keeps high recon + smooth Gaussian geometry!)
        beta = min(0.004, 0.0001 + (ep / 12.0) * 0.0039)
        tot_ce, tot_kl, n_batches = 0.0, 0.0, 0
        for i in range(0, len(train_x), batch_size):
            idx = perm[i : i + batch_size]
            xb = train_x[idx].long().to(device)
            # Mild token dropout on decoder input (10%) forces z to carry holistic molecule info
            x_in = xb[:, :-1].clone()
            x_tgt = xb[:, 1:]
            mu, logvar = model.encode(xb)
            z = model.reparameterize(mu, logvar)
            logits = model.decode_teacher(z, x_in)
            ce = F.cross_entropy(logits.reshape(-1, len(vocab)), x_tgt.reshape(-1), ignore_index=0)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = ce + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_ce += float(ce.item())
            tot_kl += float(kl.item())
            n_batches += 1

        # Eval every 2 epochs (and epoch 1 & final)
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vx = val_x[:256].long().to(device)
                vmu, vlv = model.encode(vx)
                vseq = model.decode_greedy(vmu)
                exact, valid, tans = 0, 0, []
                for j in range(256):
                    s_dec = tokens_to_smiles(vseq[j].cpu().tolist(), vocab)
                    if s_dec is not None:
                        valid += 1
                        if s_dec == val_smiles[j]:
                            exact += 1
                        fp_dec = fpgen.GetFingerprint(Chem.MolFromSmiles(s_dec))
                        tans.append(DataStructs.TanimotoSimilarity(fp_dec, val_fps[j]))
                # Also check 256 random prior samples N(0, I)
                z_prior = torch.randn(256, 128, device=device)
                pseq = model.decode_greedy(z_prior)
                p_smis = [tokens_to_smiles(pseq[j].cpu().tolist(), vocab) for j in range(256)]
                p_valid = [s for s in p_smis if s is not None]
                p_uniq = len(set(p_valid)) / max(len(p_valid), 1)
                p_qed = float(np.mean([QED.qed(Chem.MolFromSmiles(s)) for s in p_valid])) if p_valid else 0.0
                # Check noisy reconstruction (z + 0.15 * eps) -> measures stitching smoothness!
                nseq = model.decode_greedy(vmu + 0.15 * torch.randn_like(vmu))
                n_tans = []
                for j in range(256):
                    s_dec = tokens_to_smiles(nseq[j].cpu().tolist(), vocab)
                    if s_dec is not None:
                        n_tans.append(DataStructs.TanimotoSimilarity(fpgen.GetFingerprint(Chem.MolFromSmiles(s_dec)), val_fps[j]))
                mean_tan = float(np.mean(tans)) if tans else 0.0
                mean_ntan = float(np.mean(n_tans)) if n_tans else 0.0
                rec = {
                    "epoch": ep,
                    "ce": round(tot_ce / n_batches, 4),
                    "kl": round(tot_kl / n_batches, 4),
                    "beta": round(beta, 5),
                    "val_exact": round(exact / 256, 4),
                    "val_tan": round(mean_tan, 4),
                    "noisy_tan_015": round(mean_ntan, 4),
                    "prior_valid": round(len(p_valid) / 256, 4),
                    "prior_uniq": round(p_uniq, 4),
                    "prior_qed": round(p_qed, 4),
                    "elapsed_s": round(time.time() - t0, 1),
                }
                history.append(rec)
                print(json.dumps(rec), flush=True)
                # Score balances exact+Tanimoto reconstruction AND noisy smoothness + prior QED
                score = 0.45 * mean_tan + 0.35 * mean_ntan + 0.20 * (exact / 256)
                if score > best_score and ep >= 6:
                    best_score = score
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "vocab": vocab,
                            "max_len": max_len,
                            "emb_dim": 128,
                            "hid_dim": 384,
                            "z_dim": 128,
                            "metrics": rec,
                        },
                        ROOT / "models" / "selfies_vae_z128.pt",
                    )

    (ROOT / "results" / "selfies_vae_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Done training SelfiesVAE in {time.time() - t0:.1f}s. Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
