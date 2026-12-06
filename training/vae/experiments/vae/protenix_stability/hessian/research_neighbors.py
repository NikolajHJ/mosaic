"""Exploratory BRD4 BD1 five-neighbor baseline, holding out evaluation documents."""

from collections import defaultdict
from pathlib import Path
import json
import re
import sys

import numpy as np
from rdkit import Chem, DataStructs
from research_readout import ASSAYS, read, fp, stereo_free, small, correlation, by_group

BD1 = re.compile(r"\bbd[ -]?1\b|first bromodomain|bromodomain[ -]?1\b", re.I)
OTHER = re.compile(r"\bbd[ -]?2\b|second bromodomain|bromodomain[ -]?2\b|mutant|mutation", re.I)


def run(root):
    panel = read(root / "panel.json")
    blocked = {stereo_free(r["smiles"]) for r in panel}
    docs = {t["document"] for r in panel for t in r["labels"] if t["group"] in ASSAYS}
    training = defaultdict(list)
    assays = set()
    for p in sorted((root / "chembl").glob("page-*.json")):
        page = read(p)
        assert "target_chembl_id=CHEMBL1163125" in (
            page["page_meta"]["next"] or page["page_meta"]["previous"]
        )
        for r in page["activities"]:
            desc = r["assay_description"] or ""
            s = r["canonical_smiles"]
            if (
                not s
                or "." in s
                or not r["document_chembl_id"]
                or r["document_chembl_id"] in docs
                or r["data_validity_comment"]
                or r["potential_duplicate"]
                or r["standard_relation"] != "="
                or not r["standard_value"]
                or float(r["standard_value"]) <= 0
                or not BD1.search(desc)
                or OTHER.search(desc)
            ):
                continue
            assert (r["assay_type"], r["standard_type"], r["standard_units"]) == ("B", "IC50", "nM")
            if Chem.MolFromSmiles(s) is None:
                continue
            sm = stereo_free(s)
            if sm in blocked:
                continue
            assays.add(r["assay_chembl_id"])
            training[sm].append((r["activity_id"], np.log10(float(r["standard_value"]))))
    assert len(training) > 5
    ids = sorted(training)
    prints = [fp(k) for k in ids]
    scores = np.array([np.median([v for _, v in training[k]]) for k in ids])
    sims = {
        r["id"]: np.array(DataStructs.BulkTanimotoSimilarity(fp(r["smiles"]), prints))
        for r in panel
    }
    maxsim = np.max([sims[r["id"]] for a in ASSAYS for r, t in by_group(panel, a)], axis=0)
    out = dict(
        documents_excluded=sorted(docs),
        assays=len(assays),
        unique=len(ids),
        activity_ids=[i for k in ids for i, x in training[k]],
        groups={},
    )
    for group in (*ASSAYS, "base"):
        pairs = by_group(panel, group)
        t = dict(nearest=small([max(sims[r["id"]]) for r, l in pairs]))
        out["groups"][group] = t
        if group not in ASSAYS:
            continue  # Do not extrapolate a potency label to generated molecules.
        a = [l["nm"] for r, l in pairs]
        for key, retained in [
            ("all", np.arange(len(ids))),
            ("distant", np.flatnonzero(maxsim < 0.65)),
        ]:
            assert len(retained) >= 5
            picks = {}
            y = []
            for r, l in pairs:
                ix = retained[np.argsort(-sims[r["id"]][retained], kind="stable")[:5]]
                y.append(float(scores[ix].mean()))
                picks[r["id"]] = dict(
                    neighbors=[[i for i, x in training[ids[j]]] for j in ix],
                    similarity=sims[r["id"]][ix].tolist(),
                    log_nm=y[-1],
                )
            t[key] = dict(eligible=len(retained), rho=correlation(a, y), picks=picks)
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "neighbors.json").write_text(json.dumps(run(root), allow_nan=False), encoding="utf8")
