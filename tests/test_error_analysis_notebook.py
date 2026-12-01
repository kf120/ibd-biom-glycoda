"""Structural checks for the participant-level error-analysis notebooks."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "sync_diagnostic_comparison_notebooks",
    PROJECT_ROOT / "scripts" / "sync_diagnostic_comparison_notebooks.py",
)
sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync)

FAMILY = next(family for family in sync.FAMILIES if family.template.startswith("05a"))
NOTEBOOK = sync.NOTEBOOK_DIR / FAMILY.template


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _code_cells() -> list[str]:
    return [
        "".join(cell["source"])
        for cell in _load(NOTEBOOK)["cells"]
        if cell["cell_type"] == "code"
    ]


def _sources(notebook: dict) -> list[str]:
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def test_every_diagnostic_comparison_has_an_error_analysis_notebook() -> None:
    from ibd_biom_glycoda.data.diagnostic_comparisons import DIAGNOSTIC_COMPARISONS

    assert sorted(FAMILY.notebooks.values()) == sorted(DIAGNOSTIC_COMPARISONS)


@pytest.mark.parametrize("filename", sorted(FAMILY.notebooks))
def test_notebook_matches_the_template_for_its_diagnostic_comparison(
    filename: str,
) -> None:
    path = sync.NOTEBOOK_DIR / filename
    actual = _load(path)
    expected = sync.apply_diagnostic_comparison(
        _load(NOTEBOOK), FAMILY.notebooks[filename], FAMILY.title
    )
    assert _sources(actual) == _sources(expected), (
        f"{filename} has drifted; run scripts/sync_diagnostic_comparison_notebooks.py"
    )


def test_code_cells_are_valid_python() -> None:
    for index, source in enumerate(_code_cells()):
        try:
            ast.parse(source)
        except SyntaxError as error:
            raise AssertionError(
                f"code cell {index} does not parse: {error}"
            ) from error


def test_computations_live_in_the_package_not_the_notebook() -> None:
    definitions = [
        node.name
        for source in _code_cells()
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
    ]
    assert definitions == []


def test_primary_diagnostic_comparison_comes_from_the_registry() -> None:
    source = "\n".join(_code_cells())

    assert 'DIAGNOSTIC_COMPARISON = "ibd_vs_sc"' in source
    assert (
        "diagnostic_comparison = get_diagnostic_comparison(DIAGNOSTIC_COMPARISON)"
        in source
    )
    assert (
        "prepare_diagnostic_comparison_dataset(df_ibd, diagnostic_comparison)" in source
    )
    assert "loco_test_cohorts=LOCO_TEST_COHORTS" in source


def test_every_interval_shares_one_bootstrap_plan() -> None:
    source = "\n".join(_code_cells())

    assert source.count("create_participant_bootstrap_plan(") == 1
    for function in (
        "feature_conditioned_error_rates(",
        "summarize_error_transitions(",
        "decompose_group_error_gaps(",
    ):
        call = source[source.index(function) :]
        assert "plan=bootstrap_plan" in call[: call.index("\n)")], function


def test_analyses_not_in_the_manuscript_are_absent() -> None:
    source = "\n".join(_code_cells())

    for removed in (
        "predict_perturbed_ensemble(",
        "logistic_direction_effects(",
        "standardize_group_error_gap(",
        "tail_calibration(",
        "bootstrap_member_probabilities(",
        "build_persistent_error_review(",
    ):
        assert removed not in source, removed


def test_participant_tables_are_written_under_outputs() -> None:
    source = "\n".join(_code_cells())

    assert (
        'REPORT_DIR = OUTPUT_DIR / "ml_bias" / "error_analysis" / DIAGNOSTIC_COMPARISON'
        in source
    )
    assert 'error_table.to_csv(REPORT_DIR / "participant_errors.csv"' in source


def test_errors_are_counted_at_the_diagnostic_comparison_operating_point() -> None:
    source = "\n".join(_code_cells())

    assert "OPERATING_POINT = diagnostic_comparison.operating_point" in source
    assert 'splits=("test_in", "test_out")' in source
    assert "apply_development_thresholds(components, OPERATING_POINT)" in source
    assert 'components.loc[components["split"].eq("test_out")]' in source


def test_sex_gap_tables_are_saved_with_their_settings() -> None:
    source = "\n".join(_code_cells())

    assert 'group_gaps.to_csv(REPORT_DIR / "group_error_gaps.csv"' in source
    assert "standardized_group_error_gaps.csv" not in source
    assert '"group_gap": GROUP_GAP' in source
    assert "map(disease_category)" in source


def test_declared_comparisons_use_development_rules_and_shared_participants() -> None:
    source = "\n".join(_code_cells())

    assert '(SEX_GALACTOSYLATION_PREDICTOR_SET, "none")' in source
    assert (
        'apply_development_thresholds(\n    components, OPERATING_POINT, group_column="sex"\n)'
        in source
    )
    assert (
        '"threshold_strategy",\n    OPERATING_POINT.strategy,\n    SEX_THRESHOLD_STRATEGY,'
        in source
    )
    assert 'reference_value="gp_demographic"' in source
    assert (
        'interaction_gap_changes.to_csv(REPORT_DIR / "interaction_gap_changes.csv"'
        in source
    )
    assert (
        'threshold_transition_summary.to_csv(REPORT_DIR / "sex_threshold_transitions.csv"'
        in source
    )
