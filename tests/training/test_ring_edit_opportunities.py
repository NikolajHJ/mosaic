from rdkit import Chem, rdBase

from experiments.vae.ring_edit_opportunities import opportunities, summarize


def products(smiles):
    with rdBase.BlockLogs():
        return {x.product: x.cost for x in opportunities(Chem.MolFromSmiles(smiles))}


def test_minimum_cost_over_resonance_and_real_four_edit_candidate():
    assert products('C1CCCCC1') == {'c1ccccc1': 3}
    assert products('C1=CCCCC1') == {'c1ccccc1': 2}
    assert products('N1=CC=CC1') == {'c1cc[nH]c1': 4}
    assert products('C1CCNC1') == {'c1cc[nH]c1': 2}
    assert products('O=C1CCCCC1') == {}
    assert products('C1CCC2CCCCC2C1') == {}


def test_same_draw_fallback_and_deduplicated_yield():
    with rdBase.BlockLogs():
        r = summarize([None, 'C1CCCCC1', 'C1CCCCC1', 'N1=CC=CC1', 'CCC', 'c1ccccc1'])
    assert (r['draws'], r['valid'], r['raw_aromatics']) == (6, 5, 1)
    assert (r['three_aromatics'], r['four_aromatics']) == (1, 2)
    assert r['only_four_ring_5'] == r['distinct_four_edit_opportunities'] == 1
