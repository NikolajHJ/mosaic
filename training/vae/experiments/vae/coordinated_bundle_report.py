"""Compare saved endpoints and check generated identities against all training SMILES."""
import json
import sys
from pathlib import Path

from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.experiments import write_json
from latentmol.training.occupancy_monitor import _motif_panel


def main(root, config):
    results = {}
    queries = set()
    panels = {}
    for arm in ("control","bundle"):
        fresh = root/arm/"motif-panel"/"fresh"
        draws=json.loads((fresh/"draws.json").read_bytes())
        panels[arm]=draws
        queries.update(filter(None,draws["argmax"]))
        for path in sorted((root/arm).glob("priors-*.json")):
            data=json.loads(path.read_bytes())
            results[f"{arm}/{path.stem}"]=data
            for source in data["sources"].values():
                queries.update(filter(None,source["smiles"]))
    if len(results)!=3 or panels["control"]["seed"]!=panels["bundle"]["seed"]:
        raise ValueError("Incomplete or unmatched evaluations")
    recipe=json.loads(config.read_bytes())
    train=BalancedSparseCorpus(recipe["data"],expected_sha256=recipe["data_sha256"]).split("train")
    membership=set()
    smiles=train.smiles
    for i in range(len(train)):
        value=smiles[i]
        if value in queries:
            membership.add(value)
    for data in results.values():
        for source in data["sources"].values():
            rows=source.pop("smiles")
            sizes=source.pop("atom_counts")
            source["training_matches"]=sum(s in membership for s in rows)
            source["distinct_novel"]=len(set(filter(None,rows))-membership)
            source["by_size"]={}
            for low in range(0,51,10):
                group=[s for s,n in zip(rows,sizes) if min(n//10,5)==low//10]
                if group:
                    source["by_size"][str(low)]=_motif_panel(group,count_distinct_motifs=True)
    sources=[s for d in results.values() for s in d["sources"].values()]
    common=set.intersection(*(set(s["by_size"]) for s in sources))
    reference=results["control/priors-before"]["sources"]["normal"]["by_size"]
    denominator=sum(reference[k]["attempts"] for k in common)
    for source in sources:
        source["size_standardized"]={metric:sum(reference[k]["attempts"] *
            source["by_size"][k].get(metric,0)/source["by_size"][k]["attempts"] for k in common)/denominator
            for metric in ("valid","aromatic","amide")} if denominator else {}
        source["standardized_reference_draws"]=denominator
    left,right=panels["control"]["argmax"],panels["bundle"]["argmax"]
    if len(left)!=16384 or len(right)!=len(left):
        raise ValueError("Fresh latent counts differ")
    write_json(root/"comparison.json",dict(priors=results,train_rows=len(train),
        rescued=sum(a is None and b is not None for a,b in zip(left,right)),
        regressed=sum(a is not None and b is None for a,b in zip(left,right)),
        fresh={key:dict(distinct_novel=len(set(filter(None,p["argmax"]))-membership),
                        passes_99=sum(s is not None for s in p["argmax"])>=16221,
                        **json.loads((root/key/"motif-panel/fresh/argmax-yield.json").read_bytes())["all"])
               for key,p in panels.items()}))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
