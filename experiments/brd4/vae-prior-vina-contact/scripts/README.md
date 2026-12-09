# Scripts

`sample_dock.py` retains usable prior draws. `score_contact.py` logs the contact means. `plot_pairs.py` exports the paired plots and CSV.

`rank_and_dock_highlights.py` selects and docks optimized states and JQ1. `plot_highlights.py` scores the two contact means and overlays the highlights.

`build_score_inputs.py` freezes matched IDs and Boltz inputs. `score_prior_ipae.py` calculates pocket-to-ligand iPAE. `build_score_matrix.py` joins predictions and plots the matrix.

`dock_high_contact_archive.py` validates saved high-contact graphs and reproduces the matched Vina readout.

`score_archived_molecule.py` scores the selected seed-41 candidate and adds it to the matrix.

`score_prior_extension.py` combines shard-level Protenix and Boltz readouts and joins the extended matrix.

`score_hessian_sdf.py` scores the attached hard graph and plots its available metrics.

`boltz_cpu_fp32.py` selects native FP32 precision for direct CPU predictions.

`render_prior_overlay.py` joins saved readouts and draws the Hessian overlay with pairwise available scores.
