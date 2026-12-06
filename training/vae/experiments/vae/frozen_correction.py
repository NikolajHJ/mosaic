"""Sequential decoder study. Selection never reads the confirmation panel."""
import argparse
from collections import Counter
import os
from pathlib import Path

import torch

from experiments.vae.bridge_confirmation import GPU, wilson
from experiments.vae.decoder_coordination_pilot import motif_yield
from experiments.vae.replay_factorial_report import effect
from experiments.vae.submit_bridge_confirmation import START, PARENTS, checkpoint, read
from latentmol.chemistry import inspect_graph
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.guidance.verified_validity import repair_target
from latentmol.models.bond_attention_correction import BondCorrection, correction_loss
from latentmol.representation import DecoderOutput
from latentmol.training.combined_continuation import _check_cuda_requirement
from latentmol.training.occupancy_monitor import OccupancyMonitor

SCREEN, FRESH, TRAIN = 26120581, 26120582, 26120583
FRACTIONS = (.125, .25, .5, .75)


def blend(base, wide, fraction):
    """Average aligned decoder parameters and require identical fixed buffers."""
    a, b = base.state_dict(), wide.state_dict()
    parameters = dict(base.named_parameters(remove_duplicate=False))
    if a.keys() != b.keys() or not 0 <= fraction <= 1:
        raise ValueError("Incompatible blend")
    out = {}
    for k, x in a.items():
        y = b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(k)
        if k in parameters and x.is_floating_point():
            out[k] = torch.lerp(x, y, fraction)
        elif torch.equal(x, y):
            out[k] = x
        else:
            raise ValueError("Different fixed buffers: "+k)
    return out


def paired(before, after):
    if any(before[k] != after[k] for k in ("seed", "validation_rows", "targets")):
        raise ValueError("Panels differ")
    fixes, losses = Counter(), Counter()
    delta = []
    for a,b,u,v in zip(before["argmax"], after["argmax"], before["argmax_failure_detail"],
                       after["argmax_failure_detail"], strict=True):
        delta.append(int(b is not None)-int(a is not None))
        if delta[-1] == 1:
            fixes[u] += 1
        if delta[-1] == -1:
            losses[v] += 1
    return dict(effect(delta), fixes=sum(fixes.values()), regressions=sum(losses.values()),
                fixes_by_failure=dict(fixes), regressions_by_failure=dict(losses))


def finite(module, inputs, output):
    if not all(x.isfinite().all() for x in (output.atoms, output.charges, output.bonds)):
        raise FloatingPointError("Nonfinite decoder output")


@torch.no_grad()
def bank(base, spec, latent, generator, out):
    """Cache fresh training-only proposals. Verify each complete repair again."""
    positive, negative, counts = [], [], Counter()
    for batch in range(6000):
        y = base(torch.randn(16, latent, generator=generator).cuda())
        finite(None, None, y)
        hard = y.harden(spec).to("cpu")
        tensors = [v.float().cpu() for v in (y.atoms,y.charges,y.symmetric_bond_logits)]
        for row in range(16):
            a,c,b = [v[row].numpy() for v in (hard.atoms,hard.charges,hard.bonds)]
            observed = inspect_graph(a,c,b,spec)
            key = observed.detail or observed.failure_reason or "valid"
            counts[key] += 1
            target = hard.bonds[row].clone()
            if observed.smiles is None:
                _, edits, family = repair_target(a,c,b,tensors[-1][row].numpy(),spec,"joint",
                                                  observed=observed)
                if not edits:
                    counts["unresolved_"+key] += 1
                    continue
                for i,j,label in edits:
                    target[i,j] = target[j,i] = label
                if not inspect_graph(a,c,target.numpy(),spec).smiles:
                    raise ValueError("Unverified target")
                counts["resolved_"+key] += 1
                counts["family_"+str(family)] += 1
                group = positive
            elif len(negative) < 16384:
                group = negative
            else:
                continue
            group.append(tuple(t[row].clone() for t in tensors)+(target.long(),))
        if (batch+1)%1000 == 0:
            print("bank", (batch+1)*16, dict(counts),flush=True)
    write_json(out/"coverage.json", dict(points=96000,verified=len(positive),
               valid_retained=len(negative),counts=dict(counts)))
    if not positive or not negative:
        raise ValueError("Empty training stratum")
    return positive, negative


def fit(model, out, measure):
    base = model.decoder
    torch.manual_seed(TRAIN+1)
    generator = torch.Generator().manual_seed(TRAIN)
    groups = bank(base, model.spec, model.config.latent, generator, out)
    head = BondCorrection(model.spec).cuda()
    model.decoder = torch.nn.Sequential(base,head).eval()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    candidates = {}
    for step in range(1,3001):
        rows = [bank_rows[i] for bank_rows,n in zip(groups,(8,24))
                for i in torch.randint(len(bank_rows),(n,),generator=generator).tolist()]
        a,c,b,t = [torch.stack(x).cuda() for x in zip(*rows)]
        raw = DecoderOutput(a,c,b)
        optimizer.zero_grad(set_to_none=True)
        predicted = head(raw)
        if step==1 and not torch.equal(predicted.bonds,raw.symmetric_bond_logits):
            raise ValueError("Initial correction must be identity")
        loss = correction_loss(raw,predicted,t)
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        if step==1 and norm<=0:
            raise ValueError("No repair gradient")
        optimizer.step()
        if step%100==0:
            print("update",step,"loss",loss.item(),"gradient",norm.item(),flush=True)
        if step in (500,1500,3000):
            torch.save(head.state_dict(),out/f"head-{step}.pt")
            candidates[step] = measure("step-"+str(step))
    winner = max(candidates,key=candidates.get)
    head.load_state_dict(torch.load(out/f"head-{winner}.pt",weights_only=True))
    return dict(step=winner,head_parameters=sum(p.numel() for p in head.parameters()))


def run(args):
    _check_cuda_requirement(dict(execution=dict(gpu_cpus=4),cuda_requirement=GPU))
    def load(name):
        path = checkpoint(args.parent.parent/name,START,PARENTS[name])
        return load_model(path,"cpu")[0].eval().requires_grad_(False)
    model = load("control").cuda()
    out = args.output
    out.mkdir(exist_ok=False)
    config = read(args.config)
    validation = BalancedSparseCorpus(config["data"],expected_sha256=config["data_sha256"]).split("val")
    policy = dict(read(args.policy)["panel"],monitor_motifs=False,failure_details=True,
                  generated_roundtrip_points=0,validation_points=2048,batch_size=16)
    results = {}
    write_json(Path(os.environ["DBMOL_LAUNCH_READY"]),dict(status="models_and_inputs_ready",
               job_id=os.environ["LSB_JOBID"],nonce=os.environ["DBMOL_LAUNCH_NONCE"]))

    def measure(tag, fresh=False):
        directory = out/tag
        directory.mkdir()
        n,seed = (50000,FRESH) if fresh else (8192,SCREEN)
        monitor = OccupancyMonitor(dict(policy,seed=seed,prior_points=n),validation,model,directory,0)
        path = directory/"draws.json"
        hook = model.decoder.register_forward_hook(finite)
        event = monitor.record(model,dict(updates=0),force=True,draws_path=path)
        hook.remove()
        yields = motif_yield(path)
        valid = event["prior_valid"]
        assert n == event["prior_points"] and valid == yields["all"]["motifs"]["valid"]["count"]
        baseline = "control-fresh" if fresh else "control-screen"
        result = dict(points=n,seed=seed,valid=valid,wilson95=wilson(valid,n),yields=yields,
                      failures=event["prior_failure_details"],exact=event["reconstruction_exact"],
                      reconstruction_valid=event["reconstruction_valid"],mean_atoms=event["prior_hard_count_mean"])
        if tag != baseline:
            result["paired"] = paired(read(out.parent/"blend"/baseline/"draws.json"),read(path))
        results[tag] = result
        write_json(directory/"summary.json",result)
        aromatic = yields["all"]["motifs"]["aromatic"]["count"]
        print(tag,valid,aromatic,result.get("paired"),flush=True)
        return valid,aromatic,result["exact"]

    if args.variant=="blend":
        original,wide = load("control"),load("wide64")
        assert original.spec == wide.spec
        measure("control-screen")
        candidates = {}
        for fraction in (*FRACTIONS,1.):
            model.decoder.load_state_dict(blend(original.decoder,wide.decoder,fraction))
            candidates[fraction] = measure("wide-"+str(fraction))
        winner = max(FRACTIONS,key=candidates.get)
        selection = dict(wide_fraction=winner)
        write_json(out/"selection.json",selection)
        model.decoder.load_state_dict(original.decoder.state_dict())
        measure("control-fresh",True)
        model.decoder.load_state_dict(blend(original.decoder,wide.decoder,winner))
    else:
        if read(out.parent/"blend.launch.json")["returncode"] != 0:
            raise ValueError("Incomplete predecessor")
        selection = fit(model,out,measure)
        write_json(out/"selection.json",selection)
    measure("selected-fresh",True)
    write_json(out/"summary.json",dict(selection=selection,parents=PARENTS,results=results))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config","source-dir","resume-expanded-from","output","policy","parent"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--resume-sha256",required=True)
    parser.add_argument("--variant",choices=("blend","correction"),required=True)
    run(parser.parse_args())
