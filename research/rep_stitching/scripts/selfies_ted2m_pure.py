"""Zero-dependency pure-PyTorch loader for published IBM SELFIES-TED 2M
(ibm-research/materials.selfies-ted2m: 2-layer BART + 4-layer projector/invprojector, z=128).
"""
import json
from pathlib import Path
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT_DIR = Path("/work3/s224177/stitching_mol_20261219/external/selfies_ted2m")


class _Attn(nn.Module):
    def __init__(self, d=256, heads=4):
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    def forward(self, q, kv, attn_mask=None, key_padding_mask=None):
        B, Tq, D = q.shape
        Tk = kv.shape[1]
        Q = self.q_proj(q).view(B, Tq, self.heads, self.hd).transpose(1, 2)
        K = self.k_proj(kv).view(B, Tk, self.heads, self.hd).transpose(1, 2)
        V = self.v_proj(kv).view(B, Tk, self.heads, self.hd).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) * (self.hd ** -0.5)
        if attn_mask is not None:
            scores = scores + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        w = torch.softmax(scores, dim=-1)
        out = (w @ V).transpose(1, 2).contiguous().view(B, Tq, D)
        return self.out_proj(out)


class _EncLayer(nn.Module):
    def __init__(self, d=256, heads=4, ffn=256):
        super().__init__()
        self.self_attn = _Attn(d, heads)
        self.self_attn_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn)
        self.fc2 = nn.Linear(ffn, d)
        self.final_layer_norm = nn.LayerNorm(d)

    def forward(self, x, pad_mask=None):
        x = self.self_attn_layer_norm(x + self.self_attn(x, x, key_padding_mask=pad_mask))
        x = self.final_layer_norm(x + self.fc2(F.gelu(self.fc1(x))))
        return x


class _DecLayer(nn.Module):
    def __init__(self, d=256, heads=4, ffn=256):
        super().__init__()
        self.self_attn = _Attn(d, heads)
        self.self_attn_layer_norm = nn.LayerNorm(d)
        self.encoder_attn = _Attn(d, heads)
        self.encoder_attn_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn)
        self.fc2 = nn.Linear(ffn, d)
        self.final_layer_norm = nn.LayerNorm(d)

    def forward(self, x, enc_h, causal_mask=None, enc_pad_mask=None):
        x = self.self_attn_layer_norm(x + self.self_attn(x, x, attn_mask=causal_mask))
        x = self.encoder_attn_layer_norm(x + self.encoder_attn(x, enc_h, key_padding_mask=enc_pad_mask))
        x = self.final_layer_norm(x + self.fc2(F.gelu(self.fc1(x))))
        return x


class _MLP4(nn.Module):
    def __init__(self, d_in, d_h, d_out, act="relu"):
        super().__init__()
        self.layer1 = nn.Linear(d_in, d_h)
        self.layer2 = nn.Linear(d_h, d_h)
        self.layer3 = nn.Linear(d_h, d_h)
        self.layer4 = nn.Linear(d_h, d_out)
        self.act_fn = {
            "rrelu": lambda x: F.rrelu(x, training=False),
            "relu": F.relu, "gelu": F.gelu, "tanh": torch.tanh, "silu": F.silu, "elu": F.elu
        }[act]

    def forward(self, x):
        x = self.act_fn(self.layer1(x))
        x = self.act_fn(self.layer2(x))
        x = self.act_fn(self.layer3(x))
        return self.layer4(x)


class PureSelfiesTed2M(nn.Module):
    def __init__(self, ckpt_dir=CKPT_DIR, proj_act="rrelu", use_pos_offset=2):
        super().__init__()
        ckpt_dir = Path(ckpt_dir)
        tok = json.loads((ckpt_dir / "tokenizer.json").read_text())
        self.vocab = tok["model"]["vocab"]
        self.id2tok = {v: k for k, v in self.vocab.items()}
        self.unk_id, self.cls_id, self.sep_id, self.pad_id = 0, 1, 2, 3
        self.pos_offset = use_pos_offset
        self.seq_len = 64
        self.d_model = 256

        self.enc_emb = nn.Embedding(173, 256)
        self.enc_pos = nn.Embedding(130, 256)
        self.enc_ln = nn.LayerNorm(256)
        self.enc_layers = nn.ModuleList([_EncLayer(256, 4, 256) for _ in range(2)])

        self.dec_emb = nn.Embedding(173, 256)
        self.dec_pos = nn.Embedding(130, 256)
        self.dec_ln = nn.LayerNorm(256)
        self.dec_layers = nn.ModuleList([_DecLayer(256, 4, 256) for _ in range(2)])
        self.lm_head = nn.Linear(256, 173, bias=False)
        self.register_buffer("final_logits_bias", torch.zeros(1, 173))

        sd = torch.load(ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
        self.enc_emb.weight.data.copy_(sd["model.encoder.embed_tokens.weight"])
        self.enc_pos.weight.data.copy_(sd["model.encoder.embed_positions.weight"])
        self.enc_ln.weight.data.copy_(sd["model.encoder.layernorm_embedding.weight"])
        self.enc_ln.bias.data.copy_(sd["model.encoder.layernorm_embedding.bias"])
        for i in range(2):
            pref = f"model.encoder.layers.{i}."
            sub = {k[len(pref):]: v for k, v in sd.items() if k.startswith(pref)}
            self.enc_layers[i].load_state_dict(sub, strict=True)

        self.dec_emb.weight.data.copy_(sd["model.decoder.embed_tokens.weight"])
        self.dec_pos.weight.data.copy_(sd["model.decoder.embed_positions.weight"])
        self.dec_ln.weight.data.copy_(sd["model.decoder.layernorm_embedding.weight"])
        self.dec_ln.bias.data.copy_(sd["model.decoder.layernorm_embedding.bias"])
        for i in range(2):
            pref = f"model.decoder.layers.{i}."
            sub = {k[len(pref):]: v for k, v in sd.items() if k.startswith(pref)}
            self.dec_layers[i].load_state_dict(sub, strict=True)
        self.lm_head.weight.data.copy_(sd["lm_head.weight"])
        self.final_logits_bias.copy_(sd["final_logits_bias"])

        self.projector = _MLP4(16384, 512, 128, act=proj_act)
        self.projector.load_state_dict(torch.load(ckpt_dir / "projector_2023-05-25.pth", map_location="cpu", weights_only=False), strict=True)
        self.invprojector = _MLP4(128, 512, 16384, act=proj_act)
        self.invprojector.load_state_dict(torch.load(ckpt_dir / "invprojector_2023-05-25.pth", map_location="cpu", weights_only=False), strict=True)
        self.eval()

    def tokenize_smiles(self, smiles_list, add_special=True):
        ids_batch = []
        for s in smiles_list:
            try:
                sf_str = sf.encoder(s)
                toks = list(sf.split_selfies(sf_str))
            except Exception:
                toks = []
            ids = ([self.cls_id] if add_special else []) + [self.vocab.get(t, self.unk_id) for t in toks[: self.seq_len - 2]] + ([self.sep_id] if add_special else [])
            ids = ids[: self.seq_len]
            ids = ids + [self.pad_id] * (self.seq_len - len(ids))
            ids_batch.append(ids)
        t = torch.tensor(ids_batch, dtype=torch.long)
        return t, (t == self.pad_id)

    @torch.no_grad()
    def encode_hidden(self, smiles_list, add_special=True, use_pad_mask=False):
        ids, pad_mask = self.tokenize_smiles(smiles_list, add_special=add_special)
        B, T = ids.shape
        pos = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T) + self.pos_offset
        x = self.enc_ln(self.enc_emb(ids) + self.enc_pos(pos))
        pm = pad_mask if use_pad_mask else None
        for layer in self.enc_layers:
            x = layer(x, pad_mask=pm)
        return x, pad_mask

    @torch.no_grad()
    def encode(self, smiles_list, batch_size=64, add_special=True):
        zs = []
        for i in range(0, len(smiles_list), batch_size):
            h, _ = self.encode_hidden(smiles_list[i : i + batch_size], add_special=add_special)
            zs.append(self.projector(h.reshape(h.shape[0], -1)))
        return torch.cat(zs, dim=0)

    @torch.no_grad()
    def decode_from_hidden(self, enc_h, enc_pad_mask=None, max_len=64):
        B = enc_h.shape[0]
        # BART decoder_start_token_id = 2 ([SEP]), followed by [CLS]=1 or tokens directly
        out_ids = torch.full((B, 1), self.sep_id, dtype=torch.long)
        finished = torch.zeros(B, dtype=torch.bool)
        for step in range(max_len - 1):
            T = out_ids.shape[1]
            pos = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T) + self.pos_offset
            x = self.dec_ln(self.dec_emb(out_ids) + self.dec_pos(pos))
            cm = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)[None, None, :, :]
            for layer in self.dec_layers:
                x = layer(x, enc_h, causal_mask=cm, enc_pad_mask=enc_pad_mask)
            logits = self.lm_head(x[:, -1, :]) + self.final_logits_bias
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            out_ids = torch.cat([out_ids, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == self.sep_id)
            if finished.all():
                break
        smis = []
        for row in out_ids.tolist():
            toks = []
            for tid in row[1:]:
                if tid == self.sep_id:
                    break
                if tid in (self.cls_id, self.pad_id, self.unk_id):
                    continue
                toks.append(self.id2tok[tid])
            try:
                smis.append(sf.decoder("".join(toks)))
            except Exception:
                smis.append("")
        return smis

    @torch.no_grad()
    def decode(self, Z, batch_size=64, max_len=64):
        smis = []
        for i in range(0, len(Z), batch_size):
            zb = Z[i : i + batch_size].float()
            enc_h = self.invprojector(zb).view(zb.shape[0], self.seq_len, self.d_model)
            smis.extend(self.decode_from_hidden(enc_h, enc_pad_mask=None, max_len=max_len))
        return smis
