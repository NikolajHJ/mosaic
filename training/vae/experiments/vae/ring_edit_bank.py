"""Mine independent fixed training targets and certify which edit caps select identical banks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import rdBase
import torch

from experiments.vae.ring_edit_opportunities import opportunities
from experiments.vae.whole_ring import molecule
from latentmol.evaluation.evaluate import load_model


SEED = 30112681
DRAWS = 8192
PARENT = 'd04b1ef181adeca6804fadc720201b21f6f72394d2cfeb1fd357251da1edf70e'


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@torch.inference_mode()
def mine(checkpoint, output):
    with checkpoint.open('rb') as h:
        if hashlib.file_digest(h, 'sha256').hexdigest() != PARENT:
            raise ValueError('Unexpected parent checkpoint')
    model = load_model(checkpoint, 'cpu')[0].eval()
    z = torch.randn(DRAWS, model.config.latent, generator=torch.Generator().manual_seed(SEED))
    labels = [model.spec.bond_names.index(s) for s in ('SINGLE','DOUBLE')]
    items = []
    with rdBase.BlockLogs():
        for start in range(0, DRAWS, 16):
            hard = model.decode(z[start:start+16]).harden(model.spec)
            for row, (a,c,b) in enumerate(zip(hard.atoms, hard.charges, hard.bonds, strict=True)):
                mol = molecule(a.numpy(), c.numpy(), b.numpy(), model.spec)
                if mol is None:
                    continue
                candidates = opportunities(mol)
                if not candidates:
                    continue
                item = candidates[0]
                slots = np.flatnonzero(a.numpy())[list(item.ring)].tolist()
                edges = [[i,j,labels[int(k in item.doubles)]]
                         for k,(i,j) in enumerate(zip(slots,slots[1:]+slots[:1]))]
                # Count edits in the decoder vocabulary too, before using this target.
                if sum(int(b[i,j]) != label for i,j,label in edges) != item.cost:
                    continue
                items.append(dict(row=start+row, cost=item.cost, edges=edges, product=item.product))
    banks = {cap: [x for x in items if x['cost'] <= cap] for cap in (3,4)}
    if not banks[3]:
        raise RuntimeError('No eligible training bank')
    result = dict(seed=SEED, draws=DRAWS, parent=PARENT, items=items,
                  histogram=dict(Counter(x['cost'] for x in items)),
                  fingerprints={cap:fingerprint(bank) for cap,bank in banks.items()})
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(result))
    temp.replace(output)
    print(json.dumps({k:v for k,v in result.items() if k!='items'}), flush=True)


if __name__ == '__main__':
    mine(*(Path(a) for a in sys.argv[1:]))
