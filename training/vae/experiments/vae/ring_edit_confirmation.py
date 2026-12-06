"""Pool only the three independent fresh seeds and check paired fallback from saved rows."""
import gzip
import json
from pathlib import Path
import sys

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from experiments.vae.ring_edit_study import SEEDS


def confirm(root):
    raw, three, four = set(), set(), set()
    changed = valid = n = four_only = 0
    per_seed = {}
    for seed in SEEDS:
        prefix = root / f'fresh-{seed}'
        summary = json.loads(prefix.with_suffix('.json').read_bytes())
        count = 0
        with gzip.open(prefix.with_suffix('.jsonl.gz'), 'rt') as f:
            for line in f:
                row = json.loads(line)
                count += 1
                if not row['checked_raw']:
                    if row['three'] != row['raw'] or row['four'] != row['raw']:
                        raise ValueError('Invalid draw was replaced')
                    continue
                valid += 1
                parent = Chem.MolFromSmiles(row['checked_raw'])
                if rdMolDescriptors.CalcNumAromaticRings(parent):
                    raw.add(row['checked_raw'])
                for key, pool in [('three', three), ('four', four)]:
                    mol = Chem.MolFromSmiles(row[key])
                    if mol is None:
                        raise ValueError('A previously valid draw failed')
                    if rdMolDescriptors.CalcNumAromaticRings(mol):
                        pool.add(Chem.MolToSmiles(mol))
                if row['three'] != row['four']:
                    changed += 1
                if any(cost == 4 for cost,_,_ in row['options']):
                    four_only += 1
        if count != 8192 or count != summary['draws']:
            raise ValueError('Incomplete confirmation seed')
        per_seed[seed] = summary
        n += count
    report = dict(draws=n, valid_draws_each_budget=valid, raw_distinct_valid_aromatics=len(raw),
                  three_distinct_valid_aromatics=len(three), four_distinct_valid_aromatics=len(four),
                  different_selected_outputs=changed, draws_with_four_edit_product=four_only, seeds=per_seed)
    (root/'confirmation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='seeds'}),flush=True)


if __name__ == '__main__':
    confirm(Path(sys.argv[1]))
