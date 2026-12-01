"""Tests for pre-modeling representation and support-count tables."""

import pandas as pd
import pytest

from ibd_biom_glycoda.evaluation.metrics import (
    SUPPORT_FLAG_LOW,
    SUPPORT_FLAG_NOT_ESTIMABLE,
    SUPPORT_FLAG_OK,
)
from ibd_biom_glycoda.evaluation.representation import (
    build_representation_table,
    summarize_excluded_diagnoses,
)


def _make_df(n_cases_uk=25, n_controls_uk=25, n_cases_us=5, n_controls_us=30):
    """A two-cohort dataset with a deliberately low-support NL cell."""
    rows = []
    for i in range(n_cases_uk):
        rows.append(
            {
                "Imperial_ID": f"uk_case_{i}",
                "DISEASE": "Case",
                "Cohort": "UK",
                "Age_Group": "<40",
                "Sex": "F",
            }
        )
    for i in range(n_controls_uk):
        rows.append(
            {
                "Imperial_ID": f"uk_ctrl_{i}",
                "DISEASE": "Control",
                "Cohort": "UK",
                "Age_Group": "<40",
                "Sex": "F",
            }
        )
    for i in range(n_cases_us):
        rows.append(
            {
                "Imperial_ID": f"us_case_{i}",
                "DISEASE": "Case",
                "Cohort": "US",
                "Age_Group": ">40",
                "Sex": "M",
            }
        )
    for i in range(n_controls_us):
        rows.append(
            {
                "Imperial_ID": f"us_ctrl_{i}",
                "DISEASE": "Control",
                "Cohort": "US",
                "Age_Group": ">40",
                "Sex": "M",
            }
        )
    return pd.DataFrame(rows)


class TestBuildRepresentationTable:
    def test_overall_row_matches_total_counts(self):
        df = _make_df()
        table = build_representation_table(df)

        overall = table[
            (table["Cohort"] == "All") & (table["Age Group"] == "All")
        ].iloc[0]
        assert overall["N"] == len(df)
        assert overall["N Cases"] == 30
        assert overall["N Controls"] == 55

    def test_per_cohort_row_matches_manual_counts(self):
        df = _make_df()
        table = build_representation_table(df)

        uk_row = table[(table["Cohort"] == "UK") & (table["Age Group"] == "All")].iloc[
            0
        ]
        assert uk_row["N Cases"] == 25
        assert uk_row["N Controls"] == 25
        assert uk_row["Support Flag"] == SUPPORT_FLAG_OK

    def test_low_support_cell_is_flagged(self):
        """US cell has 5 cases, below the pre-specified minimum of 20."""
        df = _make_df()
        table = build_representation_table(df)

        us_cell = table[(table["Cohort"] == "US") & (table["Age Group"] == ">40")].iloc[
            0
        ]
        assert us_cell["N Cases"] == 5
        assert us_cell["Support Flag"] == SUPPORT_FLAG_LOW

    def test_single_class_cell_is_not_estimable(self):
        df = _make_df(n_cases_us=0)
        table = build_representation_table(df)

        us_cell = table[(table["Cohort"] == "US") & (table["Age Group"] == ">40")].iloc[
            0
        ]
        assert us_cell["N Cases"] == 0
        assert us_cell["Support Flag"] == SUPPORT_FLAG_NOT_ESTIMABLE

    def test_case_fraction_is_derived_correctly(self):
        df = _make_df(n_cases_uk=20, n_controls_uk=80, n_cases_us=0, n_controls_us=0)
        table = build_representation_table(df)

        uk_row = table[(table["Cohort"] == "UK") & (table["Age Group"] == "All")].iloc[
            0
        ]
        assert uk_row["Case Fraction"] == pytest.approx(0.20)

    def test_diagnostic_comparison_label_is_carried_through(self):
        df = _make_df()
        table = build_representation_table(df, diagnostic_comparison="ibd_vs_sc")
        assert (table["Diagnostic comparison"] == "ibd_vs_sc").all()

    def test_empty_dataframe_raises(self):
        with pytest.raises(ValueError, match="empty"):
            build_representation_table(
                pd.DataFrame(columns=["DISEASE", "Cohort", "Age_Group", "Sex"])
            )

    def test_missing_required_column_raises(self):
        df = _make_df().drop(columns=["Sex"])
        with pytest.raises(ValueError, match="missing columns"):
            build_representation_table(df)

    def test_duplicate_participant_id_raises(self):
        df = _make_df()
        df.loc[df.index[1], "Imperial_ID"] = df.loc[df.index[0], "Imperial_ID"]
        with pytest.raises(ValueError, match="duplicate participant"):
            build_representation_table(df)

    def test_falls_back_to_index_when_id_col_absent(self):
        df = _make_df().set_index("Imperial_ID")
        table = build_representation_table(df)
        assert not table.empty


class TestSummarizeExcludedDiagnoses:
    def test_excluded_and_retained_counts_are_correct(self):
        df_raw = pd.DataFrame(
            [
                {"Imperial_ID": "p1", "DISEASE": "UC"},
                {"Imperial_ID": "p2", "DISEASE": "UC"},
                {"Imperial_ID": "p3", "DISEASE": "OT"},
                {"Imperial_ID": "p4", "DISEASE": "HC"},
            ]
        )
        # p3 (OT, "Other") was dropped by diagnostic comparison preparation; the rest kept.
        df_processed = pd.DataFrame(
            [
                {"Imperial_ID": "p1", "DISEASE": "Case"},
                {"Imperial_ID": "p2", "DISEASE": "Case"},
                {"Imperial_ID": "p4", "DISEASE": "Control"},
            ]
        )

        summary = summarize_excluded_diagnoses(df_raw, df_processed)

        assert len(summary) == 1
        row = summary.iloc[0]
        assert row["Diagnosis"] == "OT"
        assert row["N Excluded"] == 1
        assert row["N Retained"] == 0

    def test_no_exclusions_returns_empty_table(self):
        df_raw = pd.DataFrame(
            [
                {"Imperial_ID": "p1", "DISEASE": "UC"},
                {"Imperial_ID": "p2", "DISEASE": "HC"},
            ]
        )
        df_processed = df_raw.copy()

        summary = summarize_excluded_diagnoses(df_raw, df_processed)
        assert summary.empty

    def test_missing_disease_column_raises(self):
        df_raw = pd.DataFrame([{"Imperial_ID": "p1"}])
        df_processed = pd.DataFrame([{"Imperial_ID": "p1"}])
        with pytest.raises(ValueError, match="missing 'DISEASE'"):
            summarize_excluded_diagnoses(df_raw, df_processed)

    def test_partially_excluded_diagnosis_reports_both_counts(self):
        """A diagnosis code that is only partly dropped (e.g. some SC
        participants excluded for missing covariates) reports both sides."""
        df_raw = pd.DataFrame(
            [{"Imperial_ID": f"p{i}", "DISEASE": "SC"} for i in range(5)]
        )
        df_processed = pd.DataFrame(
            [{"Imperial_ID": f"p{i}", "DISEASE": "Control"} for i in range(3)]
        )

        summary = summarize_excluded_diagnoses(df_raw, df_processed)
        row = summary.iloc[0]
        assert row["Diagnosis"] == "SC"
        assert row["N Excluded"] == 2
        assert row["N Retained"] == 3
