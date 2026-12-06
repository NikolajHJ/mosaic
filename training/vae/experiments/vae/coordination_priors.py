"""Fit a train-only posterior mixture; evaluate generation, recovery and held-out identity."""
import random

import torch

from latentmol.datasets.data import collate_graphs
from latentmol.training.generated_roundtrip import canonical_generated_parents, _reconstruction
from latentmol.training.occupancy_monitor import _inspect, _motif_panel


def batches(data, rows, device):
    for start in range(0, len(rows), 16):
        ids = rows[start:start+16]
        yield collate_graphs([data[i] for i in ids]).to(device), ids


@torch.no_grad()
def evaluate(model, train, val, seed):
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    train_rows = random.Random(seed).sample(range(len(train)), 4096)
    eval_rows = random.Random(seed+1).sample(range(len(val)), 2048)
    means, variances, bins = [], [], []
    for hard, _ in batches(train, train_rows, device):
        mu, lv = model.encoder(hard, from_canonical_cache=True)
        means.append(mu.cpu())
        variances.append(lv.exp().cpu())
        bins.append((hard.atoms.ne(0).sum(1).cpu()-1)//10)
    mu, var, group = map(torch.cat, (means,variances,bins))
    chosen = group[torch.randint(len(group),(len(eval_rows),),generator=g)]
    eps = torch.randn(len(eval_rows), model.config.latent, generator=g)
    mixed = eps.clone()
    for label in group.unique():
        rows = group == label
        scale = (var[rows].mean(0) + mu[rows].var(0,unbiased=False)).sqrt()
        mixed[chosen==label] = mu[rows].mean(0) + scale*eps[chosen==label]
    posterior = []
    exact = 0
    for hard, ids in batches(val,eval_rows,device):
        m, lv = model.encoder(hard,from_canonical_cache=True)
        recovered = _inspect(model.decode(m).harden(model.spec),model.spec)
        exact += sum(x.smiles == val.smiles[i] for x,i in zip(recovered,ids))
        idx = len(posterior)*16
        posterior.append(m.cpu() + (.5*lv.cpu()).exp()*eps[idx:idx+len(ids)])
    result = dict(heldout_exact=exact, heldout_total=len(eval_rows), sources={})
    for name,zs in (("normal",eps),("train_mixture",mixed),("heldout_posterior",torch.cat(posterior))):
        smiles, counts = [], []
        encoded = recovered = 0
        for z in zs.split(16):
            hard = model.decode(z.to(device)).harden(model.spec)
            smiles.extend(x.smiles for x in _inspect(hard,model.spec))
            counts.extend(hard.atoms.ne(0).sum(1).tolist())
            canonical, info = canonical_generated_parents(hard,model.spec,include_smiles=True)
            if canonical is not None:
                encoded += len(canonical.atoms)
                m,_ = model.encoder(canonical,from_canonical_cache=True)
                second = _inspect(model.decode(m).harden(model.spec),model.spec)
                recovered += sum(x.smiles==s for x,s in zip(second,info["smiles"]))
        result["sources"][name] = dict(metrics=_motif_panel(smiles,monitor_ring_sizes=True,count_distinct_motifs=True),
            roundtrip_eligible=encoded, roundtrip_exact=recovered, smiles=smiles, atom_counts=counts)
    return result


def train_encoder(model, train, loss_config, seed):
    """Train only the encoder on fresh generated graphs and real training anchors."""
    model.eval()
    model.decoder.requires_grad_(False)
    model.encoder.requires_grad_(True)
    opt = torch.optim.AdamW(model.encoder.parameters(),lr=1e-5)
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    rows = random.Random(seed).sample(range(len(train)),128*16)
    for real,_ in batches(train,rows,device):
        with torch.no_grad():
            z = torch.randn(16,model.config.latent,generator=rng).to(device)
            generated,_ = canonical_generated_parents(model.decode(z).harden(model.spec),model.spec,max_parents=8)
        opt.zero_grad(set_to_none=True)
        targets = [real] if generated is None else [real,generated]
        for hard in targets:
            mu,_ = model.encoder(hard,from_canonical_cache=True)
            loss = _reconstruction(model.decode(mu),hard,loss_config,None,{})
            (loss/len(targets)).backward()
        torch.nn.utils.clip_grad_norm_(model.encoder.parameters(),1.,error_if_nonfinite=True)
        opt.step()
