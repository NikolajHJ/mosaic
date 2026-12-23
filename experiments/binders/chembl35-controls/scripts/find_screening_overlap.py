"""Find PubChem primary screening assays for the matched ChEMBL35 proteins."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay"
LOCK = threading.Lock()
last_request = 0.0


def fetch(path):
    global last_request
    for attempt in range(3):
        with LOCK:
            time.sleep(max(0, 0.4 - (time.monotonic() - last_request)))
            last_request = time.monotonic()
        try:
            with urlopen(f"{BASE}/{path}/JSON", timeout=20) as stream:
                return json.load(stream)
        except HTTPError as error:
            if error.code == 404:
                return None
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def target_assays(target, allowed):
    try:
        payload = fetch(f"target/accession/{target}/aids")
        return target, sorted(set(payload["IdentifierList"]["AID"]) & allowed) if payload else [], None
    except Exception as error:
        return target, [], str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("screening_aids", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.pairs.open(newline="") as stream:
        targets = {row["uniprot"]: row["target_name"]
                   for row in csv.DictReader(stream, delimiter="\t")}
    allowed = set(json.loads(args.screening_aids.read_text())["IdentifierList"]["AID"])
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda target: target_assays(target, allowed), sorted(targets)))
    (args.output / "target-assays.json").write_text(json.dumps(results, indent=2))
    assay_ids = sorted({aid for _, aids, _ in results for aid in aids})
    summaries = {}
    for i in range(0, len(assay_ids), 10):
        payload = fetch("aid/" + ",".join(map(str, assay_ids[i:i+10])) + "/summary")
        if payload:
            summaries.update({row["AID"]: row for row in payload["AssaySummaries"]["AssaySummary"]})
    fields = ("uniprot", "target_name", "aid", "assay_name", "method",
              "unique_inactive_cids", "unique_active_cids", "total_cids")
    qualifying = []
    for target, aids, _ in results:
        for aid in aids:
            summary = summaries.get(aid, {})
            if summary.get("CIDCountInactive", 0) >= 1000:
                qualifying.append(dict(zip(fields, (
                    target, targets[target], aid, summary.get("Name"), summary.get("Method"),
                    summary.get("CIDCountInactive"), summary.get("CIDCountActive"),
                    summary.get("CIDCountAll")))))
    with (args.output / "screening-assays.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(qualifying)
    summary = {"targets_searched": len(targets), "query_errors": sum(error is not None for _, _, error in results),
               "targets_with_screening_assay": sum(bool(aids) for _, aids, _ in results),
               "targets_with_1000_inactive_cids": len({row["uniprot"] for row in qualifying}),
               "qualifying_assays": len(qualifying)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
