"""Channel ablation and paired Protenix Base argmax experiments."""
from time import monotonic

import torch

from .argmax_blend import (
    BLOCK_SEED, FIELDS, NO_REPAIR, SCALES, STEP, LatentDesignConfig, RelaxedGraph,
    decode, evaluate_point, file_sha256, graph_id, hard_from_graph, initial_state,
    one_iteration, read_state, score_batch, write_json,
)
from .model_assets import BASE, BASE_WEIGHTS


def verify_base(native, reference):
    expected = dict(reference, model_digest=native["model_digest"], model=dict(
        reference["model"], model_alias=BASE, model_eqx_sha256=BASE_WEIGHTS[BASE+".eqx"],
        model_skeleton_sha256=BASE_WEIGHTS[BASE+".skeleton.pkl"]))
    if native != expected or native["model_digest"] == reference["model_digest"]:
        raise ValueError("Expected only a change from Tiny to the pinned Base weights")


def sharpen(graph):
    # L8 approximates the strongest non-NONE category smoothly. Squaring
    # both sides sharpens the comparison. Keep exact NONE on masked pairs.
    p = graph.bonds
    q = p[..., 1:]
    strongest2 = q.pow(8).sum(-1, keepdim=True).clamp_min(1e-32).pow(.25)
    presence = strongest2 / (strongest2 + p[..., :1].square())
    bonded = presence * q / q.sum(-1, keepdim=True).clamp_min(1e-8)
    bonds = torch.cat(((1-bonded.sum(-1, keepdim=True)).clamp_min(0), bonded), dim=-1)
    return RelaxedGraph(graph.atoms, graph.charges, bonds)


def ablate(model, scorer, refs, out):
    rows = []
    for seed, (root, _, active) in refs.items():
        for step in range(0, 101, 10):
            path = root / ("founder.json" if step == 0 else f"hessian/step-{step:04d}.json")
            state = read_state(path)
            soft = decode(model, active, state["latent"])
            hard = hard_from_graph(soft).to_relaxed(model.spec)
            digest = graph_id(soft)
            if digest != state.get("hard_graph_sha256", digest):
                raise ValueError("Changed labels")
            graphs = [RelaxedGraph(*(getattr(hard if mask & (1<<i) else soft, k)
                                     for i,k in enumerate(FIELDS))) for mask in range(8)]
            scores = score_batch(scorer, graphs[:4], active) + score_batch(scorer, graphs[4:], active)
            aligned = score_batch(scorer, [sharpen(soft)], active)[0]
            rows.append(dict(seed=seed, step=step, valid=state["valid"], losses=scores,
                             aligned=aligned, tiny_recorded=state["contact"],
                             graph=digest, source_sha256=file_sha256(path)))
    write_json(out / "ablation.json", dict(bits=FIELDS, rows=rows))


def advance(arm, previous, step, path, model, scorer, active, design, rates):
    start = monotonic()
    transform = sharpen if arm == "bonds" else lambda graph: graph
    cache = {}

    def hard_loss(graph):
        digest = graph_id(graph)
        if digest not in cache:
            cache[digest] = scorer.value(hard_from_graph(graph).to_relaxed(model.spec))
        return cache[digest]

    def center(z, index):
        return evaluate_point(model, lambda graph: scorer(transform(graph)), torch.from_numpy(z[None]),
                              active, design, index, target_bundle=NO_REPAIR)

    def trial(z, schedule):
        graph = decode(model, active, z)
        return dict(binding=scorer.value(transform(graph)), chemistry=0., graph=graph, schedule=schedule)

    select = arm == "select" and step % 5 == 0
    row = one_iteration("gradient" if arm == "sgd" else "hessian", previous, step, model, scorer,
                        active, design, path, rates=rates, hessian_proposal="block-krylov16",
                        batch_width=4, save_matrix=False, evaluate_center=center, evaluate_trials=trial,
                        probe_transform=transform, rank_trial=(lambda v: hard_loss(v["graph"])) if select else None)
    soft = decode(model, active, row["latent"])
    warm = scorer.value(soft) if arm == "bonds" else row["contact"]
    hard = hard_loss(soft)
    row.update(warm_contact=warm, hard_contact=hard, gap=hard-warm, hard_graph_sha256=graph_id(soft),
               hard_selection=select, elapsed_seconds=monotonic()-start)
    row["calls"].update(hard=len(cache), warm=int(arm == "bonds"))
    return row


def experiment(args, model, scorer, refs, contract, seed, saved):
    _, ref, active = refs[seed]
    rates = ref["learning_rates"]
    design = LatentDesignConfig(**ref["design"])
    if design.temperature_initial != 1 or design.temperature_final != 1 or design.max_step_norm != .5:
        raise ValueError("Unexpected schedule")
    pilot = args.case == "screen"
    tiny = args.gap == "tiny"
    if tiny and not pilot:
        raise ValueError("Tiny is limited to historical replay")
    updates = 0 if tiny else (1 if pilot else 30)
    write_json(args.output / "contract.json", dict(contract, seed=seed, updates=updates, rates=rates,
               rank=16, krylov_seed=BLOCK_SEED, fd_step=STEP, scales=SCALES, cap=.5,
               backtracking=True, gpu_batch=4 if tiny else 1, rpc_batch=4, active_slots=active.nonzero().flatten().tolist()))
    if pilot:
        ablate(model, scorer, refs, args.output)
    if tiny:
        return dict(states=33)
    z, labels, upper, start = saved
    founder = initial_state(model, design, scorer, z, active, labels, upper, expected_smiles=start["smiles"])
    founder.update(warm_contact=founder["contact"], gap=founder["hard_contact"]-founder["contact"])
    write_json(args.output / "founder.json", founder)
    summaries = {}
    for arm in (("bonds",) if pilot else ("sgd", "newton", "select", "bonds")):
        path = args.output / arm
        path.mkdir()
        row = dict(founder)
        if arm == "bonds":
            row["total"] = row["contact"] = scorer.value(sharpen(decode(model, active, z)))
        write_json(path / "step-0000.json", row)
        best = row
        unique = {row["smiles"]}
        for step in range(1, updates + 1):
            row = advance(arm, row, step, path, model, scorer, active, design, rates)
            write_json(path / f"step-{step:04d}.json", row)
            if row["valid"]:
                unique.add(row["smiles"])
                if row["hard_contact"] < best["hard_contact"]:
                    best = row
            print(arm, step, row["warm_contact"], row["hard_contact"], row["valid"], flush=True)
        if pilot and (row["calls"].get("probes") != 32 or not row["gradient_norm"] > 0 or not row["accepted"]):
            raise ValueError("Base pilot did not complete a nonzero accepted rank-16 update")
        summaries[arm] = dict(best_step=best["step"], best_valid_hard=best["hard_contact"],
                              unique_valid=len(unique), accepted=row["accepted_updates"],
                              end_valid=row["valid"], end_hard=row["hard_contact"], end_gap=row["gap"])
    return dict(arms=summaries)
