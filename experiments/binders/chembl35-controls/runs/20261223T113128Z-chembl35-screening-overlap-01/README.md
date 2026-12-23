# 20261223T113128Z-chembl35-screening-overlap-01

Prepared 2026-12-23 to find screened negative controls for the 128 matched
ChEMBL35 proteins. Cross-referenced LIT-PCBA, BELKA and MF-PCBA and found
BRD4, IDH1, GBA and GSK3B. MF-PCBA RefSeq identifiers were matched using
UniProt cross-references; downloaded metadata in the earlier results directory.
Expand the search via PubChem PUG REST by exact protein accession, intersecting
with the PubChem primary screening AID list and retaining screens with at
least 1,000 unique inactive CIDs. These are screening outcome labels and
assay type and pocket suitability require review before using them as controls.
Training overlap has not been audited. Source and outputs in `results/binders/chembl35-controls/20261223T113128Z-chembl35-screening-overlap-01/`.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u 'results/binders/chembl35-controls/20261223T113128Z-chembl35-screening-overlap-01/find_screening_overlap.py' 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/interactive/diverse-matched.tsv' 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/pubchem-screening-aids.json' 'results/binders/chembl35-controls/20261223T113128Z-chembl35-screening-overlap-01'
```

No model evaluation is planned.

The interactive search ran 12:31:56–12:32:59 Copenhagen time on 23 December.
All 128 accession queries succeeded. Thirty-two proteins had a PubChem
screening assay, and 24 proteins had at least one of 40 candidate screens
listing at least 1,000 unique inactive CIDs. BRD4 (BELKA) and IDH1 (LIT-PCBA)
add two targets outside that set. The combined preliminary coverage is
26 proteins. Some screens measure functional activity or multiple targets,
so assay specificity requires further review. No model evaluation ran.
