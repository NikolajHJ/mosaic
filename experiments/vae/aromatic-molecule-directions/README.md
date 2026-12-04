# Aromatic molecules in VAE latent space

Compare frozen DBMol reconstructions and decoding along matched latent
directions for four added aromatic drug molecules. The
[aspirin run](../aspirin-latent-directions/README.md) is the existing
13-heavy-atom reference.

| Molecule | Heavy atoms | Selected functional groups | PubChem CID |
| --- | ---: | --- | --- |
| Ibuprofen | 15 | Carboxylic acid | [3672](https://pubchem.ncbi.nlm.nih.gov/compound/3672) |
| Doxylamine | 20 | Ether, tertiary amine, pyridine | [3162](https://pubchem.ncbi.nlm.nih.gov/compound/3162) |
| Indomethacin | 25 | Carboxylic acid, amide, aryl ether | [3715](https://pubchem.ncbi.nlm.nih.gov/compound/3715) |
| Fenofibrate | 25 | Ester, aryl ether, ketone | [3339](https://pubchem.ncbi.nlm.nih.gov/compound/3339) |

Use the connected neutral parent with stereochemistry omitted, as in the
aspirin VAE graph representation. Each arm uses the encoder posterior mean
and the same ten standard-normal directions normalized to unit L2 length
with seed 17. First decode the center and the eight original distances per
direction. Then replay a 0.25 L2 grid from 0 to 16, checking exact agreement
at the original points. Decode the full atom and bond vocabularies with
variable occupancy. The portable runtime uses neutral formal charges.
All runs are frozen VAE inference on CPU.

- [Configs](configs/README.md) record source identities and expected atom counts.
- [Array launcher](hpc/run-array.lsf) calls the shared
  [sampler and viewer builder](../aspirin-latent-directions/scripts/README.md).
- [Saved-artifact assembler](scripts/README.md) verifies the arrays and builds the library.
- [Viewer picker](templates/README.md) joins the four new pages and aspirin.
- [Attempt record](runs/20261126T121135Z-aromatic-vae-01/README.md) has the command, source identities,
  scheduler evidence, and output paths.

The run outputs are under `results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01/`. The top-level viewer
starts in aspirin and switches among the five molecule pages.

All four CPU jobs completed on 26 November 2026. The combined viewer retains
the original aspirin page and marks the failed ibuprofen center readout. See the [experiment ledger](../../../docs/experiment_ledger.md).
