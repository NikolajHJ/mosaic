"""Score discrete argmax edits in the same native contact context used by the optimizer."""

import math

import torch

from latentmol.chemistry import inspect_graph
from latentmol.design.latent_protenix import hard_from_graph
from latentmol.graph_policy import graph_from_decoder
from latentmol.trajectory_io import read_trace


def _select_edits(rows, limit):
    """Choose one occurrence per valid identity, ranked by its relaxed contact loss."""
    initial = rows[0]
    if initial["phase"] != "initial" or not initial["committed"] or not initial["valid"]:
        raise ValueError("Hard rescoring requires the recorded valid initial molecule")
    by_smiles = {}
    for row in rows[1:]:
        if not row["committed"] or not row["valid"] or row["smiles"] == initial["smiles"]:
            continue
        previous = by_smiles.get(row["smiles"])
        if previous is None or row["contact"] < previous["contact"]:
            by_smiles[row["smiles"]] = row
    return initial, sorted(by_smiles.values(), key=lambda r: (r["contact"], r["call"]))[:limit], len(by_smiles)


@torch.no_grad()
def rescore_hard_edits(model, scorer, design, start, log_path, *, limit=3):
    """Rebuild the exact source-slot argmax before each independent one-hot forward call.

    Every arm gets one baseline and up to the same number of distinct molecular
    edits. The native scorer reuses its frozen protein, slot coordinates and
    pocket. A lower score is a stronger predicted fixed-context contact.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("Require a positive limit on distinct molecular edits")
    rows = list(read_trace(log_path))
    initial, edits, available = _select_edits(rows, limit)
    active = start["active"]
    template = start["latent"]
    if design.temperature_initial != design.temperature_final:
        raise ValueError("Replaying logits requires the study's constant temperature")
    hard_scores = []
    for row in [initial, *edits]:
        z = template.new_tensor(row["latent"]).reshape_as(template)
        if row is initial and not torch.equal(z, template):
            raise ValueError("Saved initial latent differs from the paired start")
        graph = graph_from_decoder(model.decode(z), model.spec, temperature=design.temperature_initial,
                                   fixed_active=active)
        hard = hard_from_graph(graph)
        observed = inspect_graph(hard.atoms[0], hard.charges[0], hard.bonds[0], model.spec)
        if observed.smiles is None or observed.smiles != row["smiles"]:
            raise ValueError(f"Discrete replay identity differs at scorer call {row['call']}")
        score, _ = scorer(hard.to_relaxed(model.spec))
        contact = float(score.item())
        if not math.isfinite(contact):
            raise ValueError("Nonfinite native hard-graph score")
        hard_scores.append(dict(call=row["call"], smiles=row["smiles"], relaxed_contact=row["contact"],
                                hard_contact=contact))
    baseline = hard_scores[0]["hard_contact"]
    for record in hard_scores:
        record["hard_contact_change_from_initial"] = record["hard_contact"] - baseline
    return dict(method="one_hot_argmax_same_slots_fixed_context", limit=limit, distinct_available=available,
                native_calls=len(hard_scores), initial=hard_scores[0], edits=hard_scores[1:],
                improving=sum(r["hard_contact_change_from_initial"] < -1e-6 for r in hard_scores[1:]),
                tolerance=1e-6)
