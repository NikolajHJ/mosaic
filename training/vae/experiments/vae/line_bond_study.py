"""Train matched line-graph heads in lockstep and confirm fixed endpoints."""

import argparse
import copy
import os
from pathlib import Path

import torch

from experiments.vae.bridge_confirmation import GPU, wilson
from experiments.vae.decoder_coordination_pilot import motif_yield
from experiments.vae.frozen_correction import bank, finite, paired
from experiments.vae.replay_factorial_report import effect
from experiments.vae.submit_bridge_confirmation import PARENTS, START, checkpoint, read
from experiments.vae.validity_lab_audit import aromatic
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.models.bond_attention_correction import correction_loss
from latentmol.models.line_bond import LineBondHead
from latentmol.representation import DecoderOutput
from latentmol.training.combined_continuation import _check_cuda_requirement
from latentmol.training.occupancy_monitor import OccupancyMonitor

BANK, INIT, BATCH, SCREEN, FRESH = range(26120661, 26120666)
STEPS = 3000


def fit(spec, groups, device, out, screen, steps=STEPS):
    """Same targets and batches, independent AdamW states. No early selection."""
    torch.manual_seed(INIT)
    one = LineBondHead(spec).to(device)
    two = copy.deepcopy(one)
    two.passes = 2
    heads = dict(one=one, two=two)
    optimizers = {
        k: torch.optim.AdamW(h.parameters(), lr=0.001, weight_decay=0.0001)
        for k, h in heads.items()
    }
    generator = torch.Generator().manual_seed(BATCH)
    for step in range(1, steps + 1):
        rows = [
            group[i]
            for group, n in zip(groups, (8, 24), strict=True)
            for i in torch.randint(len(group), (n,), generator=generator).tolist()
        ]
        a, c, b, t = [torch.stack(x).to(device) for x in zip(*rows)]
        raw = DecoderOutput(a, c, b)
        for name, head in heads.items():
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            y = head(raw)
            if step == 1 and not torch.equal(raw.symmetric_bond_logits, y.bonds):
                raise ValueError("Initial head changed the base decoder")
            loss = correction_loss(raw, y, t)
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            if step == 1 and norm <= 0:
                raise ValueError("Missing gradient")
            opt.step()
            if step % 100 == 0:
                print(
                    name, step, "loss", loss.item(), "gradient", norm.item(), flush=True
                )
        if step in (500, 1500, steps):
            for name, head in heads.items():
                torch.save(
                    dict(
                        state=head.state_dict(),
                        passes=head.passes,
                        step=step,
                        parent=PARENTS["control"],
                    ),
                    out / f"{name}-{step}.pt",
                )
                screen(name, head, step)
    return heads


def native_motif_reader(decoder, monitor, spec, exceptions):
    """Rescore a serialization exception on the identical native graph.

    Rare valid RDKit graphs do not survive canonical SMILES round-tripping.
    Keep the original classification and save the slot labels for auditing.
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings
    from latentmol.chemistry import _label_molecule, inspect_graph

    @torch.inference_mode()
    def recover(index, smiles):
        start = index // monitor.batch * monitor.batch
        z = monitor.prior[start : start + monitor.batch].to(
            next(decoder.parameters()).device
        )
        graph = decoder(z).harden(spec).to("cpu")
        a, c, b = (
            t[index - start].numpy() for t in (graph.atoms, graph.charges, graph.bonds)
        )
        if inspect_graph(a, c, b, spec).smiles != smiles:
            raise ValueError("Native graph did not reproduce the recorded SMILES")
        active = np.flatnonzero(a)
        mol = _label_molecule(a, c, b[np.ix_(active, active)], spec, active)
        Chem.SanitizeMol(mol)
        exceptions[str(index)] = dict(
            smiles=smiles,
            aromatic=bool(CalcNumAromaticRings(mol)),
            atoms=a.tolist(),
            charges=c.tolist(),
            bonds=b.tolist(),
        )
        return mol

    return recover


def compare(rows, exceptions=None):
    """Rows pair the same noise coordinates. Aromatic failures stay in the denominator."""
    rings = {}
    for k, v in rows.items():
        native = (exceptions or {}).get(k, {})
        rings[k] = [
            int(native[str(i)]["aromatic"] if str(i) in native else aromatic(s))
            for i, s in enumerate(v["argmax"])
        ]
    result = {}
    for first, last in (("control", "one"), ("control", "two"), ("one", "two")):
        a, b = rows[first], rows[last]
        if a["argmax_atom_counts"] != b["argmax_atom_counts"]:
            raise ValueError("Bond-only head changed occupancy")
        delta = [y - x for x, y in zip(rings[first], rings[last], strict=True)]
        result[last + " vs " + first] = dict(
            validity=paired(a, b),
            aromatic_yield=effect(delta),
            aromatic_gains=delta.count(1),
            aromatic_losses=delta.count(-1),
        )
    return result


def run(args):
    _check_cuda_requirement(dict(execution=dict(gpu_cpus=4), cuda_requirement=GPU))
    torch.set_float32_matmul_precision("highest")
    path = checkpoint(args.parent, START, PARENTS["control"])
    model = load_model(path, "cpu")[0].cuda().eval().requires_grad_(False)
    config = read(args.config)
    val = BalancedSparseCorpus(
        config["data"], expected_sha256=config["data_sha256"]
    ).split("val")
    out = args.output
    out.mkdir(exist_ok=False)
    policy = read(args.policy)["panel"]
    write_json(
        Path(os.environ["DBMOL_LAUNCH_READY"]),
        dict(
            status="models_and_inputs_ready",
            job_id=os.environ["LSB_JOBID"],
            nonce=os.environ["DBMOL_LAUNCH_NONCE"],
        ),
    )
    run_study(model, val, policy, out)


def run_study(model, val, policy, out, heads=None):
    """Fit and measure matched heads, or confirm a supplied pair of final heads."""
    base = model.decoder
    policy = dict(
        policy,
        monitor_motifs=False,
        failure_details=True,
        generated_roundtrip_points=0,
        validation_points=2048,
        batch_size=16,
    )
    results = {}
    fresh_exceptions = {}

    def measure(name, head, step, *, fresh=False):
        tag = name + ("-fresh" if fresh else "-" + str(step))
        folder = out / tag
        folder.mkdir()
        seed, n = (FRESH, 50000) if fresh else (SCREEN, 4096)
        monitor = OccupancyMonitor(
            dict(policy, seed=seed, prior_points=n), val, model, folder, 0
        )
        decoder = base if head is None else torch.nn.Sequential(base, head)
        model.decoder = decoder.eval()
        hook = decoder.register_forward_hook(finite)
        try:
            event = monitor.record(
                model, dict(updates=step), force=True, draws_path=folder / "draws.json"
            )
        finally:
            hook.remove()
            model.decoder = base
        exceptions = {}
        yields = motif_yield(
            folder / "draws.json",
            recover=native_motif_reader(decoder, monitor, model.spec, exceptions),
        )
        write_json(folder / "smiles-exceptions.json", exceptions)
        if fresh:
            fresh_exceptions[name] = exceptions
        valid = event["prior_valid"]
        if (
            n != event["prior_points"]
            or valid != yields["all"]["motifs"]["valid"]["count"]
        ):
            raise ValueError("Inconsistent panel")
        summary = dict(
            points=n,
            seed=seed,
            valid=valid,
            smiles_readback_failures=len(exceptions),
            valid_and_readable=valid - len(exceptions),
            wilson95=wilson(valid, n),
            yields=yields,
            failures=event["prior_failure_details"],
            reconstruction_exact=event["reconstruction_exact"],
            reconstruction_valid=event["reconstruction_valid"],
            validation_points=event["validation_points"],
        )
        if name != "control":
            reference = out / ("control-fresh" if fresh else "control-0")
            summary["paired"] = paired(
                read(reference / "draws.json"), read(folder / "draws.json")
            )
        results[tag] = summary
        write_json(folder / "summary.json", summary)
        print(tag, valid, yields["all"]["motifs"]["aromatic"]["count"], flush=True)

    if heads is None:
        measure("control", None, 0)
        groups = bank(
            base,
            model.spec,
            model.config.latent,
            torch.Generator().manual_seed(BANK),
            out,
        )
        heads = fit(model.spec, groups, "cuda", out, measure)
        del groups
    arms = dict(control=None, **heads)
    for name, head in arms.items():
        measure(name, head, STEPS if head is not None else 0, fresh=True)
    rows = {k: read(out / (k + "-fresh") / "draws.json") for k in arms}
    if any(v["seed"] != FRESH or len(v["argmax"]) != 50000 for v in rows.values()):
        raise ValueError("Incomplete fresh panel")
    write_json(
        out / "comparison.json",
        dict(
            parent=PARENTS["control"],
            dataset=val.manifest["dataset_sha256"],
            steps=STEPS,
            head_parameters=sum(p.numel() for p in heads["one"].parameters()),
            results=results,
            pairs=compare(rows, fresh_exceptions),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "config",
        "source-dir",
        "resume-expanded-from",
        "output",
        "policy",
        "parent",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--resume-sha256", required=True)
    p.add_argument("--variant", choices=["matched"], required=True)
    run(p.parse_args())
