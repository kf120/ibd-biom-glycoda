"""Tests for the canonical diagnostic comparison definitions and diagnostic comparison dataset preparation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.config import DATASETS_DIR
from ibd_biom_glycoda.data.dataset import load_dataset_excel
from ibd_biom_glycoda.data.diagnostic_comparisons import (
    DIAGNOSTIC_COMPARISONS,
    NEUTRAL_OUTCOME_COLOR,
    annotate_exclusion_reasons,
    get_diagnostic_comparison,
    prepare_diagnostic_comparison_dataset,
)
from ibd_biom_glycoda.evaluation.representation import summarize_excluded_diagnoses

RAW_COHORT = {"UK": "Edinburgh", "US": "Cedars", "IT": "Italy", "NL": "Maastricht"}
BASELINE_WORKBOOK = DATASETS_DIR / "ibd_biom_prospective_dataset_baseline.xlsx"


@pytest.fixture
def raw() -> pd.DataFrame:
    """Two participants per raw diagnosis code and cohort; Italy has no IBS."""
    rows = []
    layout = {
        "UK": ["CD", "UC", "IBS", "HL", "OT"],
        "US": ["CD", "UC", "IB", "HC"],
        "IT": ["CD", "UC", "Control"],
        "NL": ["CD", "UC", "IBS", "HF"],
    }
    for cohort, codes in layout.items():
        for code in codes:
            for replicate in range(2):
                rows.append(
                    {
                        "Imperial_ID": f"{cohort}-{code}-{replicate}",
                        "DISEASE": code,
                        "Cohort": RAW_COHORT[cohort],
                        "Age": 30 + 20 * replicate,
                    }
                )
    frame = pd.DataFrame(rows)
    gp = np.full((len(frame), 24), 100 / 24)
    return pd.concat(
        [frame, pd.DataFrame(gp, columns=[f"GP{i}" for i in range(1, 25)])], axis=1
    )


def test_triage_diagnostic_comparison_keeps_symptomatic_cohorts_and_encodes_outcomes(
    raw,
):
    diagnostic_comparison = get_diagnostic_comparison("ibd_vs_sc")
    df_binary, coda_cols = prepare_diagnostic_comparison_dataset(
        raw, diagnostic_comparison
    )

    assert set(df_binary["Cohort"]) == {"UK", "US", "NL"}
    assert len(coda_cols) == 24
    counts = df_binary.groupby(["Cohort", "DISEASE"]).size()
    assert counts.loc[("UK", "Case")] == 4
    assert counts.loc[("UK", "Control")] == 2
    assert counts.loc[("US", "Control")] == 2
    assert df_binary.index.name == "Imperial_ID"


def test_subtype_diagnostic_comparison_uses_uc_as_the_positive_class(raw):
    df_binary, _ = prepare_diagnostic_comparison_dataset(
        raw, get_diagnostic_comparison("cd_vs_uc")
    )
    cases = df_binary.index[df_binary["DISEASE"].eq("Case")]
    assert all("-UC-" in participant for participant in cases)
    assert set(df_binary["Cohort"]) == {"UK", "US", "IT", "NL"}


def test_combined_diagnostic_comparison_pools_both_control_types(raw):
    df_binary, _ = prepare_diagnostic_comparison_dataset(
        raw, get_diagnostic_comparison("ibd_vs_non_ibd")
    )
    controls = df_binary.loc[
        df_binary["Cohort"].eq("UK") & df_binary["DISEASE"].eq("Control")
    ]
    assert sorted(controls.index) == ["UK-HL-0", "UK-HL-1", "UK-IBS-0", "UK-IBS-1"]


def test_cohort_without_one_outcome_class_is_rejected(raw):
    with_italy = replace(
        get_diagnostic_comparison("ibd_vs_sc"), cohorts=("UK", "US", "IT", "NL")
    )
    with pytest.raises(ValueError, match=r"\['IT'\] lack cases or controls"):
        prepare_diagnostic_comparison_dataset(raw, with_italy)


def test_missing_cohort_is_rejected(raw):
    diagnostic_comparison = get_diagnostic_comparison("ibd_vs_hc")
    with pytest.raises(ValueError, match=r"no participants in cohorts \['NL'\]"):
        prepare_diagnostic_comparison_dataset(
            raw.loc[raw["Cohort"].ne("Maastricht")], diagnostic_comparison
        )


def test_duplicate_participants_are_rejected(raw):
    duplicated = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="repeat"):
        prepare_diagnostic_comparison_dataset(
            duplicated, get_diagnostic_comparison("ibd_vs_hc")
        )


def test_exclusion_reasons_distinguish_cohort_from_diagnosis(raw):
    diagnostic_comparison = get_diagnostic_comparison("ibd_vs_sc")
    df_binary, _ = prepare_diagnostic_comparison_dataset(raw, diagnostic_comparison)
    excluded = annotate_exclusion_reasons(
        summarize_excluded_diagnoses(raw, df_binary), diagnostic_comparison
    )
    reasons = excluded.set_index("Diagnosis")["Reason"]

    assert (
        reasons["CD"]
        == "Eligible diagnosis from a cohort outside the diagnostic comparison"
    )
    assert reasons["HL"] == "Diagnosis outside the diagnostic comparison"
    assert reasons["Control"] == "Diagnosis outside the diagnostic comparison"
    assert reasons["OT"] == "Diagnosis outside the diagnostic comparison"
    assert "IBS" not in reasons.index


def test_outcome_colors_fall_back_to_gray_without_a_palette_key():
    palette = {"IBD": "red", "SC": "blue"}
    assert get_diagnostic_comparison("ibd_vs_sc").outcome_colors(palette) == {
        0: "blue",
        1: "red",
    }
    assert get_diagnostic_comparison("ibd_vs_non_ibd").outcome_colors(palette) == {
        0: NEUTRAL_OUTCOME_COLOR,
        1: "red",
    }


def test_definition_rejects_overlapping_diagnoses():
    with pytest.raises(ValueError, match="both case and control"):
        replace(get_diagnostic_comparison("ibd_vs_sc"), control_diagnoses=("SC", "CD"))


def test_unknown_diagnostic_comparison_lists_the_choices():
    with pytest.raises(KeyError, match="ibd_vs_sc"):
        get_diagnostic_comparison("ibd_vs_everything")


def test_labels_are_unique_and_free_of_underscores():
    labels = [
        diagnostic_comparison.label
        for diagnostic_comparison in DIAGNOSTIC_COMPARISONS.values()
    ]
    assert len(labels) == len(set(labels))
    assert not any("_" in label for label in labels)


@pytest.mark.skipif(
    not BASELINE_WORKBOOK.exists(), reason="baseline workbook not available"
)
@pytest.mark.parametrize("key", sorted(DIAGNOSTIC_COMPARISONS))
def test_registered_cohorts_hold_both_classes_in_the_baseline_data(key):
    raw_baseline = load_dataset_excel(BASELINE_WORKBOOK.name, data_dir=DATASETS_DIR)
    df_binary, _ = prepare_diagnostic_comparison_dataset(
        raw_baseline, get_diagnostic_comparison(key)
    )
    assert set(df_binary["Cohort"]) == set(get_diagnostic_comparison(key).cohorts)


class TestOperatingPoints:
    def test_diagnostic_comparisons_screen_and_the_subtype_diagnostic_comparison_balances(
        self,
    ):
        from ibd_biom_glycoda.data.diagnostic_comparisons import (
            BALANCED_OPERATING_POINT,
            DIAGNOSTIC_COMPARISONS,
            SCREENING_OPERATING_POINT,
        )

        assert (
            DIAGNOSTIC_COMPARISONS["cd_vs_uc"].operating_point
            == BALANCED_OPERATING_POINT
        )
        for key in ("ibd_vs_sc", "ibd_vs_hc", "ibd_vs_non_ibd"):
            assert (
                DIAGNOSTIC_COMPARISONS[key].operating_point == SCREENING_OPERATING_POINT
            )
        assert SCREENING_OPERATING_POINT.strategy == "sensitivity_0.90_development"
        assert BALANCED_OPERATING_POINT.strategy == "balanced_accuracy_development"

    @pytest.mark.parametrize(
        "kind, target, match",
        [
            ("youden", None, "kind"),
            ("screening", None, "target_sensitivity"),
            ("screening", 1.5, "target_sensitivity"),
            ("balanced", 0.9, "no target"),
        ],
    )
    def test_rejects_invalid_rules(self, kind, target, match):
        from ibd_biom_glycoda.data.diagnostic_comparisons import OperatingPointRule

        with pytest.raises(ValueError, match=match):
            OperatingPointRule(kind, target)
