"""Compare matched control counts across novelty and weak-affinity thresholds."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from select_controls import candidates, diverse, matched, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = []
    for similarity in (0.70, 0.75, 0.80):
        for weak_min_um in (10, 5, 3):
            rows = candidates(args.data, similarity, weak_min_um)
            filtered = diverse(matched(rows), similarity)
            summary = stats(filtered)
            weak_counts = Counter(row["uniprot"] for row in filtered if row["class"] == "weak")
            result = {
                "max_tanimoto": similarity, "weak_min_um": weak_min_um,
                "proteins": summary["matched_targets"], "strong": summary["matched_classes"]["strong"],
                "weak": summary["matched_classes"]["weak"],
                "proteins_with_10_weak": sum(n >= 10 for n in weak_counts.values()),
            }
            results.append(result)
            print(result, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
