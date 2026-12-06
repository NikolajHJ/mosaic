"""Summarize raw decoder endpoints and paired validity differences, including early stops."""
import json
import math
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def metrics(panel):
    c = panel['prior_categorical_motifs']
    return dict(sampled_valid=c['valid'], distinct_aromatics=c['distinct_valid_aromatic'],
                distinct_amides=c['distinct_valid_amide'], scaffolds=c['distinct_nonempty_scaffolds'],
                argmax_valid=panel['prior_valid'], exact=panel['reconstruction_exact'],
                sampled=panel['prior_points'], reconstructed=panel['validation_points'])


def compare(left, right):
    if any(left[k] != right[k] for k in ['seed','validation_rows','targets']):
        raise ValueError('Unequal evaluation membership')
    pairs = [(bool(a),bool(b)) for a,b in zip(left['categorical'],right['categorical'],strict=True)]
    n = len(pairs)
    gain,loss = pairs.count((False,True)),pairs.count((True,False))
    delta = (gain-loss)/n
    se = math.sqrt(max(0,(gain+loss)/n-delta**2)/(n-1))
    return dict(draws=n,gained=gain,lost=loss,delta_pp=100*delta,
                approximate_paired_95_pp=[100*(delta-1.96*se),100*(delta+1.96*se)])


def report(root):
    dispatch = read(root/'dispatch.json')
    output = dict(same_bank=dispatch['same_bank'], arms={})
    directories = {}
    for arm in dispatch['jobs']:
        p = root/arm/'motif-panel'
        if not (p/'quality-panel.jsonl').is_file():
            output['arms'][arm] = dict(status='no evaluation panel')
            continue
        curves = {x['updates']-647862:metrics(x) for line in (p/'quality-panel.jsonl').read_text().splitlines()
                  if (x:=json.loads(line))}
        last = max(curves)
        directories[arm] = (p, curves)
        delta = compare(read(p/'draws-0.json'),read(p/f'draws-{last}.json'))
        summary = p.parent/'summary.json'
        output['arms'][arm] = dict(last_update=last, completed=last==3072,
                                   stop_reason=read(summary)['stop_reason'] if summary.exists() else 'no summary',
                                   raw_curve=curves, paired_validity_vs_parent=delta,
                                   aromatic_gain_without_observed_validity_loss=bool(last==3072 and
                                   curves[last]['distinct_aromatics']>curves[0]['distinct_aromatics']
                                   and delta['delta_pp']>=0))
    if len(directories)==2:
        a,b = (directories[k] for k in ('cap3','cap4'))
        last = max(set(a[1]) & set(b[1]))
        output['paired_arm_validity'] = dict(update=last, **compare(*[read(p/f'draws-{last}.json') for p,_ in (a,b)]))
    (root/'training-report.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output),flush=True)


if __name__ == '__main__':
    report(Path(sys.argv[1]))
