"""Structural checks for the predictor-ablation and weighting notebook."""

import ast
import json
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "04_predictor_ablation_weighting.ipynb"
)


def _code_cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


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


def test_every_registered_diagnostic_comparison_comes_from_the_registry() -> None:
    source = "\n".join(_code_cells())

    assert "DIAGNOSTIC_COMPARISON_KEYS = list(DIAGNOSTIC_COMPARISONS)" in source
    assert "for diagnostic_comparison_key in DIAGNOSTIC_COMPARISON_KEYS:" in source
    assert (
        "diagnostic_comparison = get_diagnostic_comparison(diagnostic_comparison_key)"
        in source
    )
    assert (
        "prepare_diagnostic_comparison_dataset(df_ibd, diagnostic_comparison)" in source
    )
    assert "loco_test_cohorts=list(diagnostic_comparison.cohorts)" in source
    assert "diagnostic_comparison=diagnostic_comparison_key" in source


def test_grid_covers_every_registered_predictor_set_and_weighting_strategy() -> None:
    source = "\n".join(_code_cells())

    assert "PREDICTOR_SET_ORDER = list(PREDICTOR_SETS)" in source
    assert "WEIGHT_STRATEGY_ORDER = list(WEIGHT_STRATEGIES)" in source
    assert "predictor_set=predictor_set" in source
    assert "weight_strategy=weight_strategy" in source


def test_comparisons_are_paired_through_one_assessment() -> None:
    source = "\n".join(_code_cells())

    assert source.count("assess_loco_configurations(") == 1
    assert 'splits=("test_out",)' in source
    assert "ConfigurationComparisonSpec(" in source


def test_assessment_uses_each_diagnostic_comparison_operating_point() -> None:
    source = "\n".join(_code_cells())

    assert "operating_point=diagnostic_comparison.operating_point" in source
    assert (
        'operating_thresholds.to_csv(REPORT_DIR / "operating_thresholds.csv"' in source
    )


def test_outcome_preserving_strategies_are_compared_and_their_gaps_saved() -> None:
    source = "\n".join(_code_cells())

    assert 'WEIGHT_NORMALIZATION[strategy] == "within_outcome"' in source
    assert (
        '("gp_demographic", weight_strategy) for weight_strategy in OUTCOME_PRESERVING_STRATEGIES'
        in source
    )
    assert "SubgroupGapChangeSpec(" in source
    assert "classify_gap_changes(" in source
    assert (
        'subgroup_gap_changes.to_csv(REPORT_DIR / "subgroup_gap_changes.csv"' in source
    )
