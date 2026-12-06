"""Exercise the same auxiliary backward that the allocated training job calls."""
import numpy as np
import torch
from rdkit import rdBase

from experiments.vae.aromatic_margin import MarginProtocol, Positive
from experiments.vae.aromatic_replay import ReplayAnchor
from experiments.vae.ring_edit_opportunities import opportunities
from experiments.vae.ring_edit_training import BudgetSite, match_replay, verified_pattern
from experiments.vae.whole_ring import molecule
from latentmol.chemistry import encode_smiles
from latentmol.representation import DecoderOutput, GraphSpec


def test_matched_replay_changes_only_four_edit_positions():
    from types import SimpleNamespace
    sites = [SimpleNamespace(cost=cost,perimeter=range(size)) for cost,size in ((3,6),(2,5),(4,5),(3,5))]
    lower = match_replay(sites,3)
    assert match_replay(sites,4) is sites
    assert all(lower[i] is sites[i] for i in [0,1,3])
    assert lower[2] is sites[3]


def test_four_edit_site_backpropagates_only_at_permitted_distance():
    spec = GraphSpec(max_nodes=8)
    sample = encode_smiles('N1=CC=CC1',spec)
    a,c,b = (torch.as_tensor(sample[key]).long() for key in ('atom_types','charges','bond_types'))
    fields = tuple(t.numpy() for t in (a,c,b))
    with rdBase.BlockLogs():
        item, = opportunities(molecule(*fields,spec))
    slots = np.flatnonzero(fields[0])[list(item.ring)].tolist()
    edges = tuple((i,j,spec.bond_names.index('DOUBLE' if k in item.doubles else 'SINGLE'))
                  for k,(i,j) in enumerate(zip(slots,slots[1:]+slots[:1])))
    floats = [torch.nn.functional.one_hot(x,n).float() for x,n in
              zip((a,c,b),(len(spec.atomic_numbers),len(spec.formal_charges),len(spec.bond_names)))]
    anchor = ReplayAnchor(torch.zeros(2),DecoderOutput(*floats),a.ne(0))
    site = BudgetSite(anchor.latent,edges,a,c,b.ne(0),anchor,3)
    assert verified_pattern(site,fields,spec) is None
    site.cost = 4
    assert verified_pattern(site,fields,spec) == [label for _,_,label in edges]

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.spec = spec
            self.decoder = torch.nn.ParameterList([torch.nn.Parameter(x.clone()) for x in floats])

        def decode(self, z):
            return DecoderOutput(*(x.unsqueeze(0).expand(len(z),*x.shape) for x in self.decoder))

    model = Model()
    protocol = object.__new__(MarginProtocol)
    # Retention touches one edge. Verify the edit gradient on the other altered edges.
    i,j,_ = edges[0]
    protocol.seed,protocol.sites,protocol.anchors = 123,[site],[anchor]
    protocol.positives = [Positive(anchor,[(i,j,int(b[i,j]))])]
    _,stats = protocol.auxiliary('kekule',model,3,edit_scale=0.25,site_target=verified_pattern)()
    assert stats['sites'] == 4 and stats['edited_edges'] == 16
    assert torch.isfinite(model.decoder[-1].grad).all()
    for left,right,target in edges[1:]:
        if int(b[left,right]) != target:
            assert model.decoder[-1].grad[left,right,target] < 0
