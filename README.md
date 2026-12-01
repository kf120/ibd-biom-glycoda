# GlyCoDA - IBD-BIOM

Analysis of IgG N-glycans in newly diagnosed, treatment-naive inflammatory bowel disease (IBD) across four cohorts (UK, US, Italy, Netherlands). The code examines glycan differences between diagnostic groups and evaluates glycan-based prediction models in cohorts held out from training.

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
- Figures are written to `figures/`: `main/` holds Figures 1–6 and `supplemental/` Figures S1–S11. Tables, Data spreadsheets, and working figures (`supplement/`) are also written under `figures/` but are not committed.
- Intermediate results are written to `outputs/` (not committed).

### 3) Notebooks

Run the notebooks in numerical order.

- `01_similarity_analysis.ipynb`: comparison of overall glycan profiles between diagnostic groups.
- `02_association_analysis.ipynb`: disease associations of glycan traits.
- `03a` to `03d`: prediction models evaluated in held-out cohorts, one notebook per diagnostic comparison: IBD versus symptomatic controls (`03a`), healthy controls (`03b`), and all non-IBD controls (`03c`), and Crohn's disease versus ulcerative colitis (`03d`).
- `04_predictor_ablation_weighting.ipynb`: comparison of predictor sets and training weights.
- `05a` to `05d`: prediction errors, for the same diagnostic comparisons as `03a` to `03d`.
- `06_trait_attribution.ipynb`: contribution of glycan traits to the predictions.
- `07_manuscript_figures.ipynb`: manuscript figures, tables, and Data files.

Notebooks `03b`–`03d` and `05b`–`05d` are generated from `03a` and `05a` by `scripts/sync_diagnostic_comparison_notebooks.py`. Notebooks run at a quick bootstrap size by default; set `REPORTING_RUN = True` for reportable intervals.

### 4) Scripts

Two scripts produce results reported in the manuscript. Run them after notebook 03a and before notebook 07, which reads their outputs:

- `check_clr_gamma_sensitivity.py`: a sensitivity analysis of the CLR transformation (Data S2).
- `validate_global_similarity.py`: simulations checking the global comparison tests of notebook 01 (Data S1).

The other scripts support the workflow and produce no results of their own:

- `sync_diagnostic_comparison_notebooks.py`: regenerates notebooks 03b-03d and 05b-05d from 03a and 05a.
- `run_prediction_reporting.py` and `reconcile_prediction_reporting.py`: run notebooks 03a-07 as one resumable run and check the outputs.

## Repository layout (core)

- `ibd_biom_glycoda/analysis/`: association models, cohort-held-out prediction (`loco_cv`), simulations
- `ibd_biom_glycoda/data/`: data loading, diagnostic comparison definitions, glycan traits, and transformations
- `ibd_biom_glycoda/evaluation/`: performance, calibration, subgroup, and error analysis
- `ibd_biom_glycoda/plotting/`: figures, colors, reader-facing labels, and journal-compliant export (`publication`)
- `notebooks/`: end-to-end analysis workflows
- `scripts/`: manuscript sensitivity checks and workflow tools (see section 4)
- `tests/`: test suite (`uv run pytest`)
