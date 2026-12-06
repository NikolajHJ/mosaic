"""V100 forks of the identical trained coordinated decoder, with and without the bundle."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import torch

from experiments.vae.attention_next_leg import run
from experiments.vae.decoder_coordination_pilot import DecoderStudy
from experiments.vae.coordination_objectives import selective_loss
from experiments.vae.coordination_priors import evaluate, train_encoder
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.experiments import write_json
from latentmol.models import GraphAutoencoder
from latentmol.train import state_digest
from latentmol.training.projected_continuation import _read_resume


class Bundle(DecoderStudy):
    def __init__(self, policy, args):
        # The supplied checkpoint already runs entirely on the coordinated route.
        # "current" in the base updater leaves its saved transition buffer alone.
        super().__init__(policy, "current")
        self.args = args
        self.repair_mode = policy.get("repair_mode", "combined")

    def resume(self, template, parent, source, payload, size, identity):
        directory = self.args.parent
        layout = replace(template.config,coordinated_bonds=True)
        template = GraphAutoencoder(template.spec,layout)
        fork = json.loads((directory/"fork.json").read_bytes())
        receipt,state = _read_resume(directory/"latest.json",fork["config_sha256"],
            dict(source,microbatch=16),template,payload,3,size)
        if (receipt["updates"],receipt["sha256"]) != (self.policy["checkpoint_updates"],self.policy["coordinated_sha256"]):
            raise ValueError("Unexpected coordinated parent")
        return template,state

    def configure(self, model, optimizer, output):
        if not model.config.coordinated_bonds or int(model.decoder.coordination.transition_updates)!=128:
            raise RuntimeError("Both arms require the fully interleaved decoder")
        self.model = model
        self.encoder_sha = state_digest(model.encoder.state_dict())
        model.encoder.requires_grad_(False)
        if self.args.arm == "bundle":
            self.teacher = deepcopy(model.decoder).requires_grad_(False).eval()
        write_json(output/"architecture.json",dict(parent=self.policy["coordinated_sha256"],
                   encoder=self.encoder_sha,arm=self.args.arm))

    def update(self, config, model, reference, optimizer, hard, training, composition, teacher,
               generators, absolute, epoch, microbatch):
        self.loss_config = training.loss
        config = dict(config,amide_mask_after=0)
        if self.args.arm == "bundle":
            if "prior_auxiliary" not in config:
                config.update(verified_repair_mode=self.repair_mode,
                              verified_repair_weight=self.policy.get("verified_weight", .1))
            if (absolute-self.initial+1)%4 == 0:
                z = torch.randn(16,model.config.latent,
                    generator=torch.Generator().manual_seed(31020000+absolute)).to(next(model.parameters()).device)
                config["additional_auxiliary"] = lambda: selective_loss(model,self.teacher,z)
        return super().update(config,model,reference,optimizer,hard,training,composition,teacher,
                              generators,absolute,epoch,microbatch)

    def record(self, model,cursor,*,force=False):
        super().record(model,cursor,force=force)
        return True


def main(args):
    ancestor = json.loads(args.policy.read_bytes())
    settings = dict(ancestor, study="coordinated-validity-replay-recovery-v1",arm=args.arm,
                    coordinated_sha256="103799750bdd2389aa1c7fd4ad436acd50519276d07396c2a52a546db5ac2f7e",
                    updates=1536,wall_seconds=74800,allocation_queue="gpuv100",
                    cuda_requirement=dict(name_contains="V100",minimum_gib=30,maximum_gib=34),
                    fresh_seed=26120231, bank_seed=26120232)
    if args.repair_mode:
        if args.arm != "bundle":
            raise ValueError("Additional repair targets require the bundle arm")
        settings.update(study="coordinated-verified-bond-repair-v2", repair_mode=args.repair_mode, wall_seconds=26000)
    settings["panel"] = dict(ancestor["panel"],early_updates=[512,1536],seed=26120233)
    study = Bundle(dict(settings,checkpoint_updates=648374),args)
    report = run(args,continuation=settings,configure_student=study.configure,resume_study=study.resume,
                 update_fn=study.update,evaluation_guard_factory=study.prepare)
    if report["segment_updates"]!=1536:
        raise RuntimeError("Incomplete decoder leg")
    if args.repair_mode:
        return
    source=json.loads(args.config.read_bytes())
    train=BalancedSparseCorpus(source["data"],expected_sha256=source["data_sha256"]).split("train")
    write_json(args.output/"priors-before.json",evaluate(study.model,train,study.validation,9120231))
    if args.arm=="bundle":
        frozen=state_digest(study.model.decoder.state_dict())
        train_encoder(study.model,train,study.loss_config,9120232)
        if state_digest(study.model.decoder.state_dict())!=frozen:
            raise RuntimeError("Recovery phase changed decoder")
        torch.save(dict(parent=report["latest"],encoder=study.model.encoder.state_dict()),
                   args.output/"recovery-encoder.pt")
        write_json(args.output/"priors-after.json",evaluate(study.model,train,study.validation,9120231))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("config","source-dir","resume-expanded-from","output","policy","parent"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--arm",choices=("control","bundle"),required=True)
    parser.add_argument("--repair-mode", choices=("valence","joint"))
    parser.add_argument("--resume-sha256",required=True)
    main(parser.parse_args())
