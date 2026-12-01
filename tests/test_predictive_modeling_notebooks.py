"""Static scientific-contract checks for the diagnostic comparison prediction notebooks."""

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from ibd_biom_glycoda.data.diagnostic_comparisons import DIAGNOSTIC_COMPARISONS

PROJECT_ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location(
    "sync_diagnostic_comparison_notebooks",
    PROJECT_ROOT / "scripts" / "sync_diagnostic_comparison_notebooks.py",
)
sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync)

NOTEBOOKS = sorted(sync.DIAGNOSTIC_COMPARISON_NOTEBOOKS)


def _source(cell: dict[str, Any]) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def _load(filename: str) -> dict[str, Any]:
    return json.loads((sync.NOTEBOOK_DIR / filename).read_text(encoding="utf-8"))


def _sources(filename: str) -> list[str]:
    return [_source(cell) for cell in _load(filename)["cells"]]


def test_every_registered_diagnostic_comparison_has_a_notebook() -> None:
    assert sorted(sync.DIAGNOSTIC_COMPARISON_NOTEBOOKS.values()) == sorted(
        DIAGNOSTIC_COMPARISONS
    )


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_notebook_matches_the_template_for_its_diagnostic_comparison(
    filename: str,
) -> None:
    expected = sync.apply_diagnostic_comparison(
        _load(sync.TEMPLATE_NOTEBOOK), sync.DIAGNOSTIC_COMPARISON_NOTEBOOKS[filename]
    )
    actual = _load(filename)
    assert [_source(cell) for cell in actual["cells"]] == [
        _source(cell) for cell in expected["cells"]
    ], f"{filename} has drifted; run scripts/sync_diagnostic_comparison_notebooks.py"


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_diagnostic_comparison_comes_from_the_registry(filename: str) -> None:
    sources = _sources(filename)
    diagnostic_comparison_cell = next(
        source for source in sources if "DIAGNOSTIC_COMPARISON =" in source
    )
    assert (
        f'DIAGNOSTIC_COMPARISON = "{sync.DIAGNOSTIC_COMPARISON_NOTEBOOKS[filename]}"'
        in diagnostic_comparison_cell
    )
    assert (
        "diagnostic_comparison = get_diagnostic_comparison(DIAGNOSTIC_COMPARISON)"
        in diagnostic_comparison_cell
    )
    assert (
        "prepare_diagnostic_comparison_dataset(df_ibd, diagnostic_comparison)"
        in diagnostic_comparison_cell
    )
    assert "CASE_DIAGNOSES" not in "\n".join(sources)


def test_representation_precedes_modeling_and_assessment_uses_the_ensemble() -> None:
    sources = _sources(sync.TEMPLATE_NOTEBOOK)
    notebook_source = "\n".join(sources)

    representation_index = next(
        index
        for index, source in enumerate(sources)
        if "diagnostic_comparison_representation = build_representation_table" in source
    )
    loco_index = next(
        index
        for index, source in enumerate(sources)
        if "all_results = run_loco_cv" in source
    )
    assessment_index = next(
        index
        for index, source in enumerate(sources)
        if "participant_assessment = assess_loco_results" in source
    )
    assert representation_index < loco_index < assessment_index

    assessment_cell = sources[assessment_index]
    assert 'ENSEMBLE_SPLITS = ("test_in", "test_out")' in assessment_cell
    assert "splits=ENSEMBLE_SPLITS" in assessment_cell
    assert "n_bootstrap=N_BOOTSTRAP" in assessment_cell
    assert "bootstrap_random_state=SEED" in assessment_cell
    assert "n_jobs=N_JOBS" in assessment_cell
    assert '"AdjustedAUROC"' in assessment_cell
    assert (
        'participant_assessment.predictions["split"].eq("test_out")' in assessment_cell
    )

    assert "summarize_participant_results_across_cohorts(" not in notebook_source
    assert "aggregate_loco_results_per_test_cohort" not in notebook_source


def test_computations_live_in_the_package_not_the_notebook() -> None:
    notebook_source = "\n".join(_sources(sync.TEMPLATE_NOTEBOOK))
    tree_defs = [
        node.name
        for cell in _load(sync.TEMPLATE_NOTEBOOK)["cells"]
        if cell["cell_type"] == "code"
        for node in ast.walk(ast.parse(_source(cell)))
        if isinstance(node, ast.FunctionDef)
    ]
    assert tree_defs == ["save_table"]
    assert "compute_age_window_diagnostics(" not in notebook_source


def test_generalization_gaps_use_participant_ensemble_outputs() -> None:
    notebook_source = "\n".join(_sources(sync.TEMPLATE_NOTEBOOK))

    assert (
        "generalization_gap_table = participant_assessment.generalization_gaps"
        in notebook_source
    )
    assert "participant_assessment.subgroup_performance" in notebook_source
    assert (
        notebook_source.count(
            "plot_generalization_gaps(\n    generalization_gap_table,"
        )
        == 1
    )
    assert "run_full_generalization_gap_analysis" not in notebook_source
    assert "averaged into one probability per participant" in notebook_source
    assert "Fold/seed diagnostics" not in notebook_source


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_notebook_code_cells_have_valid_python(filename: str) -> None:
    for index, cell in enumerate(_load(filename)["cells"]):
        if cell["cell_type"] == "code":
            ast.parse(_source(cell), filename=f"{filename}#cell-{index}")


def test_threshold_metrics_use_the_diagnostic_comparison_operating_point() -> None:
    source = "\n".join(_sources(sync.TEMPLATE_NOTEBOOK))

    assert "OPERATING_POINT = diagnostic_comparison.operating_point" in source
    assert "operating_point=OPERATING_POINT" in source
    assert "participant_assessment.operating_thresholds" in source
    assert 'ERROR_RATE_METRICS = ["FNR", "FPR"]' in source
