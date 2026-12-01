# VAE methods section

Compile the accompanying LaTeX file with two invocations of
`pdflatex vae_methods_section.tex` from the extracted directory. Use the
figure PDFs for LaTeX and the corresponding PNG files for previews. The
section continues the original report's page and figure numbering.

To regenerate the figures with Matplotlib and NumPy, run
`python reproduce_figures.py`. The script reads the included compact
evidence file. Using its optional `--dbmol` flag requires the saved outputs
in the DBMol Exploratory checkout.

## Research evidence

Paths in this list are relative to the DBMol Exploratory checkout unless
otherwise noted.

- Latest architecture and its 25–26 November continuation design:
  `experiments/vae/epoch48-encoder-upgrade.md` (section “Wider atom attention
  and direct bond attention”). Migration count and preservation measurements:
  `outputs/runs/vae-attention-cutover-20261125a/cpu-631116-graft.json`.
  The attachment is a design reference for the figure, and the graft results
  are separate from the epoch-45 native optimization checks.
- Encoder and decoder implementation: `src/latentmol/models/encoder.py`,
  `src/latentmol/models/refined_decoder.py`, `src/latentmol/models/bond_attention.py`.
  The training handoff is `experiments/vae/attention_next_leg.py`.
- Boltz-2: job 29996335, one 500-update baseline arm in
  `experiments/latent-design/protenix-vae/ipsae.md`. The graph bridge,
  chemistry objective and fixed context are recorded in
  `outputs/hpc-results/ipsae-20261111-a02/baseline/run.json`. The chart reads
  `score.binding_loss` for every saved state, including the endpoint, from the
  corresponding `arms/latent/metrics.jsonl`. The aggregate validity and
  descent scope are recorded in `outputs/hpc-results/ipsae-20261111-a02/summary.json`.
- Protenix-Tiny: job 29890699, five matched centers in
  `experiments/latent-design/protenix-vae/landscape.md`. Figure 10 uses the
  three temperature arms at radius 0.1 from
  `outputs/hpc-results/protenix-latent-landscape-20261104a/native-pooled-readouts.json`.
- Functional-group audit and stress tests:
  `experiments/vae/training_data_eda/experiment.md` and
  `experiments/vae/training_data_eda/shared-ring-pilots.md`. The motif
  drawings illustrate chemical constraints. They represent no scored candidate.

## Edits to consider in the DeFoG draft

- Qualify “projection off” as “connected projection off” wherever the update
  still uses ordinary simplex projection to keep each probability row normalized.
  The two operations serve different purposes.
- Use “one-query clean-category probabilities” consistently. “First step”
  can imply that we sample a transition, while the teacher is the predicted
  clean-category distribution from a single query. Label the 447-to-one
  comparison as denoiser calls.
- Audit the archived live-curve provenance in the last table. The displayed
  seed-17 and seed-23 tuples (0.335 with 47 valid, 0.404 with 440 valid)
  also appear in the preceding connected-projection table. Add run IDs or
  a cross-reference confirming the row identities and the appropriate
  protocol for interpreting the controls.
- Label best-valid contact as a maximum over qualifying visits at first use.
  Keep the distinction between a hard graph rescored in the original context
  and a fresh native prediction with rebuilt features.
