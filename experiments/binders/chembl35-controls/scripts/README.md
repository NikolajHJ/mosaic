# ChEMBL35 candidate selection

`select_controls.py DATA_DIR` classifies consistent measured Kd, Ki and IC50
pairs by concentration and filters them using the source's novelty scores.
It reports both the chemically novel panel and a greedily diversity-filtered
subset, with a stricter protein novelty breakdown. Weak measurements are
operational negative controls and may still bind.

`sweep_controls.py DATA_DIR OUTPUT.tsv` compares matched counts for
Tanimoto caps of 0.70, 0.75 and 0.80 and weak thresholds of 10, 5 and 3 µM.

`find_screening_overlap.py PAIRS.tsv SCREENING_AIDS.json OUTPUT_DIR` looks
up PubChem assays by protein accession and finds primary screens with at
least 1,000 unique inactive compound identifiers.
