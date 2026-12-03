"""A shared, founder-calibrated Protenix/Nesso loss for two serial-probe optimizers."""

import json
import math
import os
import subprocess

import numpy as np
import torch

from latentmol.design.latent_protenix import schedules
from latentmol.experiments import write_json
from latentmol.graph_policy import graph_from_decoder
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer

from .one_update import NO_REPAIR, SCALES, STEP
from .timed_nesso import TimedNesso
from .trajectory import check_model, initial_state, one_iteration, read_state


TARGET_RATIO = 2.5


def founder_weights(p_norm, n_norm):
    if not all(math.isfinite(x) and x > 0 for x in (p_norm, n_norm)):
        raise ValueError("Both founder latent gradient norms must be positive and finite")
    # The sum of the two weighted norms equals the original Protenix norm.
    return 1 / (1 + TARGET_RATIO), TARGET_RATIO / (1 + TARGET_RATIO) * p_norm / n_norm


class JointScorer:
    def __init__(self, model, active, design, protenix, nesso):
        self.model, self.active, self.design = model, active, design
        self.protenix, self.nesso = protenix, nesso
        self.weights = None

    def graph(self, point, schedule):
        return graph_from_decoder(self.model.decode(point), self.model.spec,
                                  temperature=schedule["temperature"], fixed_active=self.active)

    def loss(self, p, n):
        wp, wn = self.weights
        return wp * p + wn * n

    def __call__(self, graph):
        # Both native calls are scalar. The outer decoder VJP differentiates their weighted sum.
        p, _ = self.protenix(graph)
        n, _ = self.nesso(graph)
        return self.loss(p, n), {}

    def center(self, z, step):
        schedule = schedules(self.design, step)
        point = torch.from_numpy(z[None]).requires_grad_()
        graph = self.graph(point, schedule)
        p, _ = self.protenix(graph)
        gp, = torch.autograd.grad(p, point, retain_graph=True)
        n, _ = self.nesso(graph)
        gn, = torch.autograd.grad(n, point)
        if not all(torch.isfinite(x).all() for x in (p, n, gp, gn)):
            raise FloatingPointError("Nonfinite component loss or latent gradient")
        pv, nv = float(p.detach()), float(n.detach())
        a, b = gp.flatten().double(), gn.flatten().double()
        pn, nn = float(a.norm()), float(b.norm())
        if self.weights is None:
            self.weights = founder_weights(pn, nn)
        wp, wn = self.weights
        pm, nm = wp * pn, wn * nn
        self.center_metrics = dict(protenix_loss=pv, nesso_loss=nv, protenix_gradient_norm=pn,
                                   nesso_gradient_norm=nn, weighted_nesso_to_protenix=nm / pm if pm else None,
                                   nesso_norm_share=nm / (nm + pm) if nm + pm else None,
                                   gradient_cosine=float(torch.dot(a, b) / (pn * nn)) if pn and nn else None)
        return dict(binding=self.loss(p.detach(), n.detach()), gradient=self.loss(gp, gn),
                    graph=graph, chemistry=0., schedule=schedule, target_bundle=NO_REPAIR)

    @torch.no_grad()
    def trial(self, z, schedule):
        graph = self.graph(torch.from_numpy(z[None]), schedule)
        p = float(self.protenix(graph)[0])
        n = float(self.nesso.value(graph))
        if not all(map(math.isfinite, (p, n))):
            raise FloatingPointError("Nonfinite joint trial score")
        self.trial_losses = (p, n)
        return dict(binding=self.loss(p, n), chemistry=0., graph=graph, schedule=schedule)


def trajectory(method, scorer, start, model, active, design, rates, path, updates):
    path.mkdir()
    state = start
    with (path / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for update in range(1, updates + 1):
            state = one_iteration("hessian" if method == "rank16" else "gradient", state, update,
                                  model, scorer, active, design, path, rates=rates, hessian_proposal="block-krylov16",
                                  evaluate_trials=scorer.trial, evaluate_center=scorer.center,
                                  save_matrix=False, batch_width=1)
            center = scorer.center_metrics
            p, n = scorer.trial_losses if state["accepted"] else (center["protenix_loss"], center["nesso_loss"])
            if not math.isclose(scorer.loss(p, n), state["total"], abs_tol=1e-6, rel_tol=2e-6):
                raise ValueError("Recorded component losses do not reproduce the selected joint loss")
            sample = dict(update=update, relaxed_loss=state["total"], protenix_loss=p, nesso_loss=n,
                          center=center, accepted=state["accepted"], clipped=state["clipped"],
                          accepted_scale=next((x["scale"] for x in state["trials"] if x["accepted"]), None),
                          scored_trials=len(state["trials"]), calls_per_model=state["calls"], valid=state["valid"],
                          smiles=state["smiles"], latent=state["latent"])
            stream.write(json.dumps(sample, allow_nan=False, separators=(",", ":")) + "\n")
            if update == 1 or update % 25 == 0:
                print(f"{method} {update}/{updates}: joint {state['total']:.6f}, Protenix {p:.6f}, Nesso {n:.6f}",
                      flush=True)
    scorer.center(np.asarray(state["latent"], dtype=np.float32), updates)
    summary = dict(updates=updates, accepted=state["accepted_updates"], relaxed_loss=state["total"],
                   endpoint=scorer.center_metrics)
    write_json(path / "finished.json", summary)
    return summary


def run_pair(args, plan, model, design, rates, z, active, labels, upper, smiles, block_sha, seed, before):
    if (args.updates, args.batch_width) != (100, 1) or design.max_step_norm != .5:
        raise ValueError("The paired blend uses 100 attempts, serial probes and a 0.5 displacement cap")
    out = args.output
    command = [plan["mosaic_python"], "-m", "latentmol.guidance.mosaic_protenix_worker"]
    with TimedNesso(model, z, active, args.nesso_runtime, args.nesso_plan, out / "nesso", None) as nesso, \
            MosaicProtenixScorer(model.spec, active, command=command, config=read_state(args.native),
                                stderr_path=out / "protenix.log", startup_timeout=480, timeout=240) as protenix:
        scorer = JointScorer(model, active, design, protenix, nesso)
        center = scorer.center(z, 0)
        founder = dict(scorer.center_metrics)
        scorer.trial(z, center["schedule"])
        if any(not math.isclose(founder[key], value, rel_tol=2e-5, abs_tol=5e-6)
               for key, value in zip(("protenix_loss", "nesso_loss"), scorer.trial_losses, strict=True)):
            raise ValueError("Founder trial scores differ from component gradient evaluations")
        start = initial_state(model, design, scorer, z, active, labels, upper, expected_smiles=smiles)
        if not math.isclose(start["total"], float(center["binding"]), rel_tol=2e-5, abs_tol=5e-6):
            raise ValueError("Founder weighted loss does not replay")
        write_json(out / "founder.json", start)
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_mode",
                                       "--format=csv,noheader"], text=True).strip()
        wp, wn = scorer.weights
        write_json(out / "contract.json", dict(seed=seed, source=args.source_sha256, job=os.environ["LSB_JOBID"],
                   scorer="joint", updates=100, budget_unit="attempted_updates", batch_width=1, rank=16,
                   checkpoint=plan["checkpoint_sha256"], founder_sha256=block_sha, frozen_vae=before,
                   hardware=gpu, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   native=dict(protenix=protenix.identity, nesso=nesso.identity), target_ratio=TARGET_RATIO,
                   calibration="fixed_at_founder", weights=dict(protenix=wp, nesso=wn), founder_metrics=founder,
                   founder_loss=start["total"], learning_rates=rates, radius=design.max_step_norm,
                   effective_sgd_rates=dict(protenix=wp*rates["gradient"], nesso=wn*rates["gradient"]),
                   coordinate_step=STEP, clipping=True, backtracking_scales=SCALES))
        results = {m: trajectory(m, scorer, start, model, active, design, rates, out / m, args.updates)
                   for m in ("sgd", "rank16")}
        check_model(model, before)
    write_json(out / "finished.json", dict(results=results, sgd_minus_rank16=results["sgd"]["relaxed_loss"] -
               results["rank16"]["relaxed_loss"], shutdown=dict(nesso=nesso.shutdown_status,
                                                                protenix=protenix.shutdown_status)))
