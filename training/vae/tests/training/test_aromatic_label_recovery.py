import numpy as np
from experiments.vae.aromatic_label_recovery import recover
from latentmol.chemistry import encode_smiles
from latentmol.representation import GraphSpec


def graph(smiles, spec):
    g = encode_smiles(smiles, spec)
    return tuple(np.asarray(g[key]) for key in ("atom_types", "charges", "bond_types"))


def test_recovery_preserves_valid_aromatics_and_raw_failures():
    spec = GraphSpec(max_nodes=8)
    a,c,b = graph("c1ccccc1",spec)
    scores = np.zeros((*b.shape,len(spec.bond_names)))
    assert recover(a,c,b,scores,spec) == ("c1ccccc1","c1ccccc1",0,0)
    a,c,b = graph("CC",spec)
    i,j = np.flatnonzero(a)
    b[i,j] = b[j,i] = spec.bond_names.index("AROMATIC")
    original = b.copy()
    assert recover(a,c,b,scores,spec,budget=1) == (None,"CC",1,1)
    np.testing.assert_array_equal(b,original)
    assert recover(a,c,b,scores,spec,budget=0) == (None,None,0,0)
