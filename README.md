Here are supervised and unsuprevised machine- and deep-learning data processing pipelines for peptide classification from single-channel nanopore translocation events. There are also some kinetic and thermodynamic analysis scripts to analyze peptide translocation events quantitatively.

## PLOS Computational Biology Erratum Update (v1.1.0-erratum): Fixed an inner-loop scoping bug in load_translocation_data_from_database() across all classification and UMAP analysis scripts that previously caused cumulative file duplication (∑(k=1 to N) k = N(N+1)/2) across raw recordings prior to downsampling and train/test splitting. All ML/DL models (N=5 replicates), UMAP clustering metrics, and summary tables have been regenerated on deduplicated datasets in support of the formal Correction to PLOS Computational Biology (10.1371/journal.pcbi.1014019). Author-Compiled Corrected Version (CC-BY 4.0) — Integrates the post-publication corrections submitted to PLOS Computational Biology for: Colby JM, Krantz BA (2026), PLoS Comput Biol 22(2): e1014019 (https://doi.org/10.1371/journal.pcbi.1014019). This file is not the publisher's Version of Record; all raw electrophysiological data are unchanged, and this version replaces duplicated-event analyses caused by a loop-scoping bug in load_translocation_data_from_database().

## ACS Omega Erratum Update (`v1.2.0-acs-omega-erratum`)
Re-audited and patched all analysis scripts for Colby & Krantz (*ACS Omega*, `ao-2026-01388z.R1`;
preprint `10.1101/2025.08.22.671566`). Fixes:
1. Loop-scoping duplication bug in `load_translocation_data_from_database()` (`N(N+1)/2` copies).
2. Removed test-time `aromatic_test` oracle routing and in-sample stacking leakage.
3. Replaced unpaired cross-pore event pooling with leak-free `in silico` parallel multi-read
   consensus (`run_f427x_multiplex_consensus_15ms_N5.py`, OOF temperature-calibrated Bayes).
4. Added single-execution `run_f427x_single_stage_xgboost_15ms_N5.py` (N=5, 15 ms, feature gains).
Raw electrophysiological recordings are unchanged. See `results/` and `plots/` for regenerated
tables/figures and `F427X-multiplex-classification-AUTHOR-CORRECTED-v2.pdf` for the intact manuscript.

