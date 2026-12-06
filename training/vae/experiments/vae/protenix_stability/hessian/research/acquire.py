"""Snapshot the BRD4 binding-assay IC50 query used for panel and neighbor selection."""

from pathlib import Path
import sys
import requests


def fetch(directory):
    directory.mkdir(exist_ok=False)
    url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    fields = "assay_chembl_id,document_chembl_id,molecule_chembl_id,activity_id,assay_description,canonical_smiles,standard_relation,standard_value,standard_type,standard_units,data_validity_comment,potential_duplicate,assay_type"
    kw = dict(
        only=fields,
        limit=1000,
        target_chembl_id="CHEMBL1163125",
        standard_type="IC50",
        standard_units="nM",
        assay_type="B",
    )
    offset = 0
    seen = set()
    while True:
        r = requests.get(url, params=dict(kw, offset=offset), timeout=90)
        r.raise_for_status()
        data = r.json()
        (directory / f"page-{offset}.json").write_bytes(r.content)
        seen.update(row["activity_id"] for row in data["activities"])
        offset += kw["limit"]
        if not data["page_meta"]["next"]:
            break
    assert len(seen) == data["page_meta"]["total_count"]


if __name__ == "__main__":
    fetch(Path(sys.argv[1]) / "chembl")
