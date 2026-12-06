"""Dispatch one or two isolated DTU arms after the shared target bank is finalized."""
import hashlib
import json
from pathlib import Path
import sys


def submit(root, digest):
    sys.path.insert(0,str(root.parent/'vae-margin-benchmark-20261126a'))
    from submit_margin_benchmark import submit_once
    read = lambda path: json.loads(path.read_bytes())
    archive = root/f'training-{digest}.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError('Training archive mismatch')
    bank = read(root/'bank.json')
    caps = [3] if bank['fingerprints']['3'] == bank['fingerprints']['4'] else [3,4]
    template = root.parent/'vae-aromatic-specificity-20261129a/a40'
    cmd = read(template/'refresh_quarter.submission.json')['argv']
    if cmd[cmd.index('-q')+1] != 'gpua40' or read(template/'refresh_quarter.launch.json')['returncode']:
        raise ValueError('Expected completed A40 launcher')
    jobs = {}
    for cap in caps:
        name = f'cap{cap}'
        argv = list(cmd)
        if '-H' in argv:
            argv.remove('-H')
        for key,value in {'-J':'ring-edit-'+name,'-W':'07:00','--run-seconds':'24600',
                          '--archive':archive,'--archive-sha256':digest,'--release':root/('release-'+name),
                          '--receipt':root/(name+'.launch.json'),'--output':root/name,
                          '-oo':root/(name+'.%J.out'),'-eo':root/(name+'.%J.err')}.items():
            argv[argv.index(key)+1] = str(value)
        flag = 'LATENTMOL_EVALUATION_MODULE=experiments.vae.'
        argv[argv.index(flag+'motif_refresh_pilot')] = flag+'ring_edit_training'
        pos = argv.index('--arm')
        argv[pos:pos+2] = ['--cap', str(cap),'--bank',str(root/'bank.json')]
        jobs[name] = submit_once(root,name,argv)
    decision = dict(jobs=jobs,training_histogram=bank['histogram'],fingerprints=bank['fingerprints'],
                    same_bank=len(caps)==1,checkpoint=bank['parent'])
    (root/'dispatch.json').write_text(json.dumps(decision,indent=2))
    print(json.dumps(decision),flush=True)


if __name__ == '__main__':
    submit(Path(__file__).resolve().parent, sys.argv[1])
