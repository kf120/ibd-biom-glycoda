"""Tests for diagnostics computed from participant-level held-out predictions."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.evaluation.participant_diagnostics import (
    adaptive_calibration_table,
    classify_gap_changes,
    recruitment_expected_intercepts,
)


class TestAdaptiveCalibrationTable:
    def test_bins_follow_the_sparser_outcome_class_and_partition_participants(self):
        predictions = pd.DataFrame(
            {
                "predicted_probability": np.linspace(0.01, 0.99, 40),
                "outcome": np.repeat([0, 1], 20),
            }
        )
        table = adaptive_calibration_table(
            predictions, max_bins=8, min_outcomes_per_bin=5
        )

        # min(20 cases, 20 controls) // 5 = 4 equal-count bins.
        assert len(table) == 4
        assert table["n"].tolist() == [10, 10, 10, 10]
        assert table["cases"].tolist() == [0, 0, 10, 10]
        expected_means = (
            predictions["predicted_probability"].to_numpy().reshape(4, 10).mean(axis=1)
        )
        np.testing.assert_allclose(table["mean_prediction"], expected_means)

    def test_wilson_interval_matches_the_closed_form(self):
        predictions = pd.DataFrame(
            {
                "predicted_probability": np.linspace(0.05, 0.95, 20),
                "outcome": np.tile([0, 1], 10),
            }
        )
        row = adaptive_calibration_table(
            predictions, max_bins=2, min_outcomes_per_bin=1
        ).iloc[0]
        n, p, z = row["n"], row["observed_fraction"], 1.959963984540054
        center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        assert row["ci_low"] == pytest.approx(center - half)
        assert row["ci_high"] == pytest.approx(center + half)

    def test_pure_bins_keep_the_observed_fraction_inside_its_interval(self):
        # Perfect separation: the lowest bins hold only controls, the highest only cases.
        predictions = pd.DataFrame(
            {
                "predicted_probability": np.linspace(0.01, 0.99, 400),
                "outcome": np.repeat([0, 1], 200),
            }
        )
        table = adaptive_calibration_table(predictions)
        assert set(table["observed_fraction"]) == {0.0, 1.0}
        assert (table["ci_low"] <= table["observed_fraction"]).all()
        assert (table["observed_fraction"] <= table["ci_high"]).all()

    def test_tied_probabilities_merge_into_fewer_bins(self):
        predictions = pd.DataFrame(
            {
                "predicted_probability": np.r_[np.full(30, 0.2), np.full(30, 0.8)],
                "outcome": np.tile([0, 1], 30),
            }
        )
        table = adaptive_calibration_table(predictions)
        assert len(table) == 2
        assert table["n"].sum() == 60

    @pytest.mark.parametrize(
        "outcomes", [np.zeros(10, dtype=int), np.r_[np.zeros(9), 1]]
    )
    def test_requires_two_participants_in_each_class(self, outcomes):
        predictions = pd.DataFrame(
            {"predicted_probability": np.linspace(0, 1, 10), "outcome": outcomes}
        )
        with pytest.raises(ValueError, match="two cases and two controls"):
            adaptive_calibration_table(predictions)


class TestClassifyGapChanges:
    @staticmethod
    def _row(metric, first, second, ci=(-0.1, -0.05)):
        (first_reference, first_candidate), (second_reference, second_candidate) = (
            first,
            second,
        )
        gap_reference = first_reference - second_reference
        gap_candidate = first_candidate - second_candidate
        return {
            "metric": metric,
            "first_group": "F",
            "second_group": "M",
            "first_reference": first_reference,
            "first_candidate": first_candidate,
            "second_reference": second_reference,
            "second_candidate": second_candidate,
            "abs_gap_change": abs(gap_candidate) - abs(gap_reference),
            "ci_low": ci[0],
            "ci_high": ci[1],
        }

    @pytest.mark.parametrize(
        ("metric", "first", "second", "ci", "pattern", "worse"),
        [
            # FNR: lower is better; women (first) are worse served.
            (
                "FNR",
                (0.20, 0.12),
                (0.05, 0.05),
                (-0.1, -0.05),
                "worse_served_improved",
                "F",
            ),
            ("FNR", (0.20, 0.15), (0.05, 0.09), (-0.1, -0.05), "converged", "F"),
            ("FNR", (0.20, 0.20), (0.05, 0.12), (-0.1, -0.05), "leveled_down", "F"),
            ("FNR", (0.20, 0.25), (0.05, 0.05), (0.02, 0.1), "widened", "F"),
            ("FNR", (0.20, 0.12), (0.05, 0.05), (-0.1, 0.02), "unclear", "F"),
            # AUROC: higher is better; men (second) are worse served.
            ("AUROC", (0.85, 0.80), (0.70, 0.70), (-0.1, -0.02), "leveled_down", "M"),
            # Target-valued intercept: distance from 0 decides who is worse.
            (
                "CalibrationIntercept",
                (-0.1, -0.1),
                (0.9, 0.4),
                (-0.6, -0.4),
                "worse_served_improved",
                "M",
            ),
        ],
    )
    def test_patterns(self, metric, first, second, ci, pattern, worse):
        result = classify_gap_changes(
            pd.DataFrame([self._row(metric, first, second, ci)])
        )

        assert result.loc[0, "gap_change_pattern"] == pattern
        assert result.loc[0, "worse_served_group"] == worse

    def test_empty_input_keeps_the_label_columns(self):
        empty = pd.DataFrame(columns=list(self._row("FNR", (0, 0), (0, 0))))
        assert "gap_change_pattern" in classify_gap_changes(empty).columns


def _calibration_rows(cohorts):
    rows = []
    for cohort, cases, controls, intercept in cohorts:
        for metric, estimate in (
            ("CalibrationIntercept", intercept),
            ("CalibrationSlope", 1.0),
        ):
            rows.append(
                {
                    "diagnostic_comparison": "ibd_vs_sc",
                    "split": "test_out",
                    "pipeline": "LR+CLR",
                    "subgroup_dimension": "overall",
                    "held_out_cohort": cohort,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": estimate - 0.1,
                    "ci_high": estimate + 0.1,
                    "n_cases": cases,
                    "n_controls": controls,
                }
            )
    return pd.DataFrame(rows)


class TestRecruitmentExpectedIntercepts:
    def test_expected_intercept_is_the_logit_shift_from_the_other_cohorts(self):
        # A: 75% cases; development for A pools B and C: 50 / 200 = 25%.
        table = recruitment_expected_intercepts(
            _calibration_rows(
                [("A", 75, 25, 2.0), ("B", 25, 75, -1.0), ("C", 25, 75, -1.0)]
            ),
            "LR+CLR",
        ).set_index("held_out_cohort")
        expected = np.log(3) - np.log(1 / 3)
        assert table.loc["A", "development_case_fraction"] == pytest.approx(0.25)
        assert table.loc["A", "expected_intercept"] == pytest.approx(expected)
        assert table.loc["A", "intercept_minus_expected"] == pytest.approx(
            2.0 - expected
        )

    def test_equal_case_fractions_expect_no_shift(self):
        table = recruitment_expected_intercepts(
            _calibration_rows([("A", 50, 50, 0.0), ("B", 30, 30, 0.0)]), "LR+CLR"
        )
        assert np.allclose(table["expected_intercept"], 0.0)

    def test_mixed_splits_are_rejected(self):
        rows = _calibration_rows([("A", 50, 50, 0.0), ("B", 30, 30, 0.0)])
        rows.loc[0, "split"] = "test_in"
        with pytest.raises(ValueError, match="split"):
            recruitment_expected_intercepts(rows, "LR+CLR")
