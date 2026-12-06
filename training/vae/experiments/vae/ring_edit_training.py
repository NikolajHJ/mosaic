"""3,072-update scratch continuation on frozen, verified three/four-edit opportunities."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from rdkit import rdBase
import torch

from experiments.vae.aromatic_continuation import compare_panel
from experiments.vae.aromatic_margin import MarginProtocol, sampled_positives
from experiments.vae.aromatic_replay import ReplayAnchor, build_valid_anchors
from experiments.vae.attention_next_leg import run
from experiments.vae.ring_edit_bank import DRAWS, PARENT, SEED, fingerprint
from experiments.vae.ring_edit_opportunities import opportunities
from experiments.vae.whole_ring import Ring, molecule
from latentmol.experiments import write_json
from latentmol.representation import DecoderOutput
from latentmol.training.occupancy_monitor import OccupancyMonitor
from latentmol.training.projected_continuation import projected_update


@dataclass
class BudgetSite(Ring):
    cost: int


def match_replay(sites, cap):
    """Keep identical replay indices. Replace a four-edit site at the lower cap only."""
    if cap == 4:
        return sites
    low = [s for s in sites if s.cost <= 3]
    if not low:
        raise ValueError('No eligible lower-budget control')
    result = []
    for index,site in enumerate(sites):
        if site.cost <= 3:
            result.append(site)
            continue
        # Prefer a three-edit opportunity on a ring of the same size for the control.
        pool = [s for s in low if s.cost == 3 and len(s.perimeter) == len(site.perimeter)]
        pool = pool or [s for s in low if len(s.perimeter) == len(site.perimeter)] or low
        result.append(pool[index % len(pool)])
    return result


def verified_pattern(site, fields, spec):
    """Supervise the frozen pattern only while it is still feasible on this hard graph."""
    atoms, charges, bonds = fields
    edges = site.perimeter
    edits = sum(bonds[i,j] != label for i,j,label in edges)
    if not 1 <= edits <= site.cost:
        return None
    mol = molecule(*fields, spec)
    if mol is None:
        return None
    active = np.flatnonzero(atoms)
    known = {tuple(sorted((i,j))):label for i,j,label in edges}
    labels = [spec.bond_names.index(x) for x in ('SINGLE','DOUBLE')]
    for item in opportunities(mol, sizes=(len(edges),)):
        slots = active[list(item.ring)].tolist()
        target = {tuple(sorted((i,j))):labels[int(k in item.doubles)]
                  for k,(i,j) in enumerate(zip(slots, slots[1:]+slots[:1]))}
        if target == known:
            return [label for i,j,label in edges]
    return None


class BudgetProtocol(MarginProtocol):
    @torch.inference_mode()
    def __init__(self, model, recipe, items):
        self.seed = recipe['bank_seed']
        self.sites = []
        device = next(model.parameters()).device
        points = torch.randn(DRAWS, model.config.latent, generator=torch.Generator().manual_seed(SEED))
        with rdBase.BlockLogs():
            for start in range(0, len(items), 16):
                batch = items[start:start+16]
                z = points[[x['row'] for x in batch]]
                out = model.decode(z.to(device))
                hard = out.harden(model.spec).to('cpu')
                values = [x.detach().to('cpu',torch.float16)
                          for x in (out.atoms, out.charges, out.symmetric_bond_logits)]
                for row,item in enumerate(batch):
                    a,c,b = (v[row] for v in (hard.atoms, hard.charges, hard.bonds))
                    teacher = DecoderOutput(*(v[row].clone() for v in values))
                    anchor = ReplayAnchor(z[row], teacher, a.ne(0))
                    site = BudgetSite(z[row], tuple(map(tuple,item['edges'])), a,c,b.ne(0),anchor,item['cost'])
                    if verified_pattern(site, (a.numpy(),c.numpy(),b.numpy()), model.spec) is not None:
                        self.sites.append(site)
        self.positives = sampled_positives(model, 2048, self.seed + 2)
        self.anchors = build_valid_anchors(model, draws=256, seed=self.seed + 5)
        for a in self.anchors:
            a.decoded.bonds = (a.decoded.bonds + a.decoded.bonds.transpose(0, 1)) * 0.5
        if not self.sites or not self.positives or not self.anchors:
            raise ValueError('No usable verified training or reference sites')
        self.verified_four = sum(s.cost == 4 for s in self.sites)
        self.sites = match_replay(self.sites, recipe['cap'])


class Training:
    def __init__(self, recipe, items):
        self.recipe, self.items = recipe, items
        self.last = None
        self.passed = True

    def prepare(self, validation, model, output, initial):
        self.initial = initial
        self.directory = output / 'motif-panel'
        self.directory.mkdir()
        self.monitor = OccupancyMonitor(self.recipe['panel'],validation,model,self.directory,initial)
        mode = model.training
        model.eval()
        try:
            self.protocol = BudgetProtocol(model,self.recipe,self.items)
        finally:
            model.train(mode)
        write_json(self.directory/'bank.json', dict(input_sites=len(self.items), active_sites=len(self.protocol.sites),
                   gpu_verified_four=self.protocol.verified_four,
                   four_edit_sites=sum(s.cost==4 for s in self.protocol.sites), full_fingerprint=fingerprint(self.items)))
        return self

    def record(self, model, cursor, *, force=False):
        n = cursor['updates'] - self.initial
        if self.last == n:
            return self.passed
        event = self.monitor.record(model,cursor,force=force,draws_path=self.directory/f'draws-{n}.json')
        if event is not None:
            self.last = n
            if n == 0:
                self.baseline = event
            change = compare_panel(self.baseline,event,self.recipe['tolerances'])
            self.passed = all(change['quality'].values())
            write_json(self.directory/f'decision-{n}.json',dict(passed=self.passed,**change))
        return self.passed

    def update(self, config, model, reference, optimizer, hard, training, composition, teacher,
               generators, absolute, epoch, microbatch):
        fn = self.protocol.auxiliary('kekule',model,absolute-self.initial,weight=self.recipe['weight'],
                                     edit_scale=0.25,site_target=verified_pattern)
        return projected_update(config,model,reference,optimizer,hard,training,composition,teacher,
                                generators,absolute,epoch,microbatch,auxiliary_before_clip=fn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config','source-dir','resume-expanded-from','output','policy','bank'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume-sha256',required=True)
    parser.add_argument('--cap',type=int,choices=(3,4),required=True)
    args = parser.parse_args()
    bank = json.loads(args.bank.read_bytes())
    policy = json.loads(args.policy.read_bytes())
    if (bank['parent'],args.resume_sha256,policy['checkpoint_sha256'],bank['draws'],bank['seed']) != (
        PARENT,PARENT,PARENT,DRAWS,SEED):
        raise ValueError('Unmatched bank or parent checkpoint')
    items = [x for x in bank['items'] if x['cost'] <= args.cap]
    if fingerprint(items) != bank['fingerprints'][str(args.cap)]:
        raise ValueError('Bank identity mismatch')
    panel = dict(policy['panel'],early_updates=[128,512,1000,2000,3072])
    recipe = dict(policy,panel=panel,updates=3072,wall_seconds=22900,cap=args.cap,
                  bank_fingerprint=fingerprint(items),study='ring-edit-budget-20261130')
    if fingerprint(bank['items']) != bank['fingerprints']['4']:
        raise ValueError('Full paired replay bank changed')
    experiment = Training(recipe, bank['items'])
    report = run(args,continuation=recipe,update_fn=experiment.update,evaluation_guard_factory=experiment.prepare)
    print(json.dumps(dict(completed=report['segment_updates'],stop_reason=report['stop_reason'],
                          quality=experiment.passed)),flush=True)


if __name__ == '__main__':
    main()
