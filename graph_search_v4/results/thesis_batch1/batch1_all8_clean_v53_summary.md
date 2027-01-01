# Batch 1 Pilot Summary – Frozen `Clean-v5.3 3-AF3` (`16/16` Runs: 8 Aligned Targets × `S0–S1`)

Frozen `graph_search_v4/clean_v5.py` (`2d674066`), `N = 108` evaluated molecules/run (`324` search co-folds), zero pre-anchors, zero templates, byte-for-byte shared target fixtures/pockets/MSAs with `GradStitching`.

## Top-5 Diverse (`T < 0.65` – Exact `GradStitching` Parity, 3-Seed Boltz-2 `[42, 43, 44]`)

| Split | Runs | `BZ` | `PX` | `OF3` | `Chai` (`cal`) | **`m4_pkt`** | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` | `BZ↔OF3` | `BZ↔Ch` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All 8 Targets | 16 | 0.555 | 0.541 | 0.471 | 0.536 (0.555) | **0.526** | 0.92 | 50.4 | -7.77 | 0.747 | 0.819 | 0.76 | 3.02 | 0.25 | 3.97 Å | 3.97 Å |
| Post-Cutoff 4 (`21er,9o0z,9tht,36en`) | 8 | 0.492 | 0.458 | 0.388 | 0.568 (0.624) | **0.476** | 0.91 | 86.0 | -8.23 | 0.724 | 0.712 | 0.72 | 2.98 | 0.25 | 5.89 Å | 5.28 Å |
| DBMol / LIT-PCBA 4 (`2p15,3zme,4zzn,2iok`) | 8 | 0.619 | 0.625 | 0.554 | 0.504 (0.504) | **0.576** | 0.93 | 14.7 | -7.31 | 0.771 | 0.925 | 0.79 | 3.05 | 0.25 | 2.05 Å | 2.66 Å |

## Top-3 Diverse (`T < 0.65`)

| Split | Runs | `BZ` | `PX` | `OF3` | `Chai` (`cal`) | **`m4_pkt`** | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` | `BZ↔OF3` | `BZ↔Ch` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All 8 Targets | 16 | 0.565 | 0.548 | 0.499 | 0.550 (0.566) | **0.540** | 0.92 | 18.0 | -7.79 | 0.744 | 0.814 | 0.76 | 3.06 | 0.26 | 3.90 Å | 4.05 Å |
| Post-Cutoff 4 (`21er,9o0z,9tht,36en`) | 8 | 0.514 | 0.460 | 0.407 | 0.597 (0.651) | **0.495** | 0.92 | 22.0 | -8.18 | 0.718 | 0.723 | 0.72 | 3.04 | 0.27 | 5.83 Å | 5.54 Å |
| DBMol / LIT-PCBA 4 (`2p15,3zme,4zzn,2iok`) | 8 | 0.616 | 0.637 | 0.590 | 0.502 (0.502) | **0.586** | 0.93 | 14.1 | -7.39 | 0.771 | 0.905 | 0.80 | 3.07 | 0.25 | 1.98 Å | 2.56 Å |
