"""Verify that each pilot reaches all three scoring paths before expansion."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

from score_control_groups import IDS
from score_panel import collect


FIELDS = (
    "vina_kcal_mol", "atom_contact", "residue_contact",
    "boltz_affinity_log10_ic50_um", "boltz_binder_probability",
    "protenix_interface_pae_angstrom", "protenix_pocket_pae_angstrom",
)


def has_scores(row):
    return all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) for key in FIELDS)


def main(output):
    groups = json.loads((output / "groups.json").read_text())
    if len(groups) != 351:
        raise ValueError(f"Incorrect panel size: {len(groups)}")
    for group in groups[:2]:
        target = group["uniprot"]
        folder = output / "targets" / target
        if not (folder / "prepared-target.json").is_file():
            raise ValueError(f"No prepared pocket for pilot {target}")
        collect(SimpleNamespace(output=folder), IDS, group_size=len(IDS))
        with (folder / "scores-and-contacts.jsonl").open() as source:
            rows = list(map(json.loads, source))
        complete = sum(map(has_scores, rows))
        print(f"{target}: {complete} of {len(rows)} assignments have all seven scores", flush=True)
        if not has_scores(rows[0]) or not any(map(has_scores, rows[1:])):
            raise ValueError(f"No fully scored positive/negative pilot comparison for {target}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
