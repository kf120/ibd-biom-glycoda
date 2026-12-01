# GlyCoDA - IBD-BIOM

Compositional analysis of IgG N-glycans in newly diagnosed, treatment-naive inflammatory bowel disease (IBD) across four cohorts (UK, US, Italy, Netherlands). The code asks which glycan differences are reproducible when the glycome is analyzed as a composition, and how well, and for whom, that signal transports to a cohort held out from training.

This repository contains code for multiple versions of the manuscript. To reproduce results from a specific version, check out the corresponding tag or branch.

| Version            | Tag or branch        | Description                                       |
|--------------------|----------------------|---------------------------------------------------|
| medRxiv preprint   | `v1.0-preprint` tag, `main` branch | Code accompanying the medRxiv preprint (DOI: 10.64898/2026.04.10.26349930); `main` matches the tag apart from its README and is not updated |
| Revision (current) | `dev` branch         | Active development for journal peer-review        |

## Reproducibility (with uv)

### 1) Environment setup

From the project root:

```bash
uv sync
```

Then start Jupyter (or VS Code notebooks) inside the synced environment.

### 2) Data and paths

- Input `.xlsx` files are expected in the repository-root `datasets/` directory.
- Datasets can be shared upon reasonable request.
- Notebook path handling is centralized in `notebooks/config_paths_ipynb.py`.
- Shared directory constants are defined in `ibd_biom_glycoda/config.py`.
- Figures are written to `figures/`: `main/` holds Figures 1–6 and `supplemental/` Figures S1–S11. Notebook 07 also writes Tables 1 and S1–S6 and the Data S1–S3 spreadsheets there; these are not committed. Working figures drawn by the analysis notebooks go to `supplement/`, which is not committed either. Every notebook styles and saves figures through `ibd_biom_glycoda.plotting.publication` (`rcparams_publication`, `FIGURE_WIDTH`, `save_publication_figure`), which holds the target journal's specification (Cell Systems: 85/114/174 mm columns, Arial 6-8 pt, embedded fonts). Figures are saved as vector PDF; main figures also as 1,000-dpi TIFF. PNG files are previews only and are not committed. Legends that would cover data are moved to the right of their panel when the figure is saved.
- Tables behind every figure are written to `outputs/` (not committed; it holds participant-level data).

### 3) Notebooks

Reproducible compositional disease shifts:

- `01_similarity_analysis.ipynb`: adjusted global separation in Aitchison geometry.
- `02_association_analysis.ipynb`: disease shifts in seven trait balances, their robustness, and the case for compositional analysis.

Cohort-held-out prediction, one notebook per diagnostic comparison. The letter marks the diagnostic comparison and means the same in 03 and 05; each lettered set is generated from its `a` notebook by `scripts/sync_diagnostic_comparison_notebooks.py`:

- `03a_predictive_modeling_sc_ibd.ipynb`: IBD versus symptomatic controls (primary diagnostic comparison).
- `03b_predictive_modeling_hc_ibd.ipynb`: IBD versus healthy controls (biological contrast).
- `03c_predictive_modeling_non_ibd_ibd.ipynb`: IBD versus Non-IBD controls (link to the preprint).
- `03d_predictive_modeling_cd_uc.ipynb`: Crohn's disease versus ulcerative colitis.

Predictors, errors, and traits:

- `04_predictor_ablation_weighting.ipynb`: what glycans add beyond age and sex, and the effect of training weights.
- `05a_error_analysis_sc_ibd.ipynb` to `05d_error_analysis_cd_uc.ipynb`: who is misclassified on each diagnostic comparison, and why.
- `06_trait_attribution.ipynb`: whether the trait balances explain the prediction model.

Manuscript figures:

- `07_manuscript_figures.ipynb`: assembles Figures 1-6 and Table 1 from the tables saved by notebooks 01-06.

Notebooks run at a quick bootstrap size by default; set `REPORTING_RUN = True` for reportable intervals.

The prediction notebooks also evaluate **demographic sufficiency**: whether a
given score has the same outcome meaning across age and recorded-sex groups.
Their local recalibration section compares the original probabilities with
intercept, intercept-plus-slope, age-aware, and age-and-sex-aware updates. All
updates share outcome-stratified local folds; an evaluated participant never
contributes to fitting their correction. The demographic updates use age in
decades from 40 and F=1/M=0, with a fixed ridge penalty of 1 on departures from
the identity mapping and an unpenalized intercept. They fit in
`evaluation.local_recalibration`, while `assess_participant_predictions` handles
subgroup performance and paired comparisons through `deployment_mode`.

Each diagnostic comparison saves `local_recalibration_subgroups.csv`, paired
`local_recalibration_comparisons.csv`, fixed-band subgroup calibration tables
and plots, predictions, coefficients, fit-status tables, and JSON provenance.
The paired comparisons cover age, sex, and their intersections and share the
full cohort's bootstrap draws. Failed updates are visible and withheld in full.
Intervals describe participant sampling conditional on the fitted updates;
they exclude update-refitting uncertainty. These are locally adapted results
using target-cohort outcomes. Calibration diagnostics concern the recruited
case-control samples and do not certify formal sufficiency or clinical benefit.

### 4) Scripts

Two scripts produce results reported in the manuscript. Run them after notebook 03a and before notebook 07, which reads their outputs:

- `check_clr_gamma_sensitivity.py`: the CLR γ = 0.1 sensitivity analysis on IBD versus symptomatic controls (Data S2). It first checks that its γ = 0 arm reproduces the saved 03a predictions.
- `validate_global_similarity.py`: simulations of the global location and spread tests used in notebook 01 (STAR Methods).

The other scripts support the workflow and produce no results of their own:

- `sync_diagnostic_comparison_notebooks.py`: regenerates notebooks 03b-03d and 05b-05d from 03a and 05a.
- `run_prediction_reporting.py` and `reconcile_prediction_reporting.py`: run notebooks 03a-07 as one staged, resumable run, check the outputs, and record which manuscript numbers changed.

## Repository layout (core)

- `ibd_biom_glycoda/analysis/`: association models, cohort-held-out prediction (`loco_cv`), simulations
- `ibd_biom_glycoda/data/`: data loading, diagnostic comparison definitions, glycan traits, and transformations
- `ibd_biom_glycoda/evaluation/`: performance, calibration, subgroup, and error analysis
- `ibd_biom_glycoda/plotting/`: figures, colors, reader-facing labels, and journal-compliant export (`publication`)
- `notebooks/`: end-to-end analysis workflows
- `scripts/`: manuscript sensitivity checks and workflow tools (see section 4)
- `tests/`: test suite (`uv run pytest`)
