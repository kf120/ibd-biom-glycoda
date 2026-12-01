"""Tests for scoring metrics."""

import numpy as np
import pytest

import ibd_biom_glycoda.evaluation.metrics as metrics_module
from ibd_biom_glycoda.evaluation.metrics import (
    ALL_METRIC_NAMES,
    SUPPORT_KEYS,
    compute_scoring_metrics,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestComputeScoringMetricsGating:
    @pytest.fixture
    def binary_data(self, rng):
        y_true = rng.integers(0, 2, size=150)
        y_proba = rng.uniform(0, 1, size=150)
        return y_true, y_proba

    @pytest.fixture
    def multiclass_data(self, rng):
        y_true = rng.integers(0, 3, size=150)
        raw = rng.uniform(0, 1, size=(150, 3))
        y_proba = raw / raw.sum(axis=1, keepdims=True)
        return y_true, y_proba

    def test_metrics_none_returns_every_metric_name(self, binary_data):
        y_true, y_proba = binary_data
        result = compute_scoring_metrics(y_true, y_proba, metrics=None)
        assert set(result.keys()) == set(ALL_METRIC_NAMES) | set(SUPPORT_KEYS)

    def test_subset_returns_only_requested_keys_plus_support(self, binary_data):
        """Support counts bypass the metric filter by design: no metric should
        be obtainable without the sample it was computed on."""
        y_true, y_proba = binary_data
        result = compute_scoring_metrics(y_true, y_proba, metrics=["AUROC"])
        assert set(result.keys()) == {"AUROC", *SUPPORT_KEYS}

    @pytest.mark.parametrize(
        "metrics",
        [
            ["AUROC"],
            ["AUPRC"],
            ["LogLoss"],
            ["Brier"],
            [
                "Sensitivity",
                "Specificity",
                "MCC",
                "BAcc",
                "Precision",
                "FPR",
                "FNR",
                "MCR",
            ],
        ],
    )
    def test_binary_gated_subset_matches_full_computation(self, binary_data, metrics):
        y_true, y_proba = binary_data
        full = compute_scoring_metrics(y_true, y_proba, metrics=None)
        subset = compute_scoring_metrics(y_true, y_proba, metrics=metrics)

        assert set(subset.keys()) == set(metrics) | set(SUPPORT_KEYS)
        for key in metrics:
            assert subset[key] == pytest.approx(full[key], abs=1e-12, nan_ok=True)

    def test_threshold_subset_skips_unrequested_mcc_and_balanced_accuracy(
        self, binary_data, monkeypatch
    ):
        def fail(*args, **kwargs):
            raise AssertionError("Unrequested metric kernel was called.")

        monkeypatch.setattr(metrics_module, "matthews_corrcoef", fail)
        monkeypatch.setattr(metrics_module, "balanced_accuracy_score", fail)
        y_true, y_proba = binary_data

        result = compute_scoring_metrics(
            y_true,
            y_proba,
            metrics=[
                "Sensitivity",
                "Specificity",
                "FPR",
                "FNR",
                "Precision",
                "NPV",
            ],
        )

        assert set(result) == {
            "Sensitivity",
            "Specificity",
            "FPR",
            "FNR",
            "Precision",
            "NPV",
            *SUPPORT_KEYS,
        }

    @pytest.mark.parametrize(
        "metrics",
        [
            ["AUROC"],
            ["AUPRC"],
            ["Brier"],
            ["Sensitivity", "Specificity", "MCC", "BAcc"],
        ],
    )
    def test_multiclass_gated_subset_matches_full_computation(
        self, multiclass_data, metrics
    ):
        y_true, y_proba = multiclass_data
        full = compute_scoring_metrics(y_true, y_proba, metrics=None)
        subset = compute_scoring_metrics(y_true, y_proba, metrics=metrics)

        assert set(subset.keys()) == set(metrics) | set(SUPPORT_KEYS)
        for key in metrics:
            assert subset[key] == pytest.approx(full[key], abs=1e-12, nan_ok=True)

    @pytest.mark.parametrize(
        "metric", ["CalibrationIntercept", "CalibrationSlope", "NPV"]
    )
    def test_binary_only_metrics_are_nan_in_the_multiclass_branch(
        self, multiclass_data, metric
    ):
        """These have no accepted multiclass form, so the branch reports them as
        not estimable rather than macro-averaging something else."""
        y_true, y_proba = multiclass_data
        result = compute_scoring_metrics(y_true, y_proba, metrics=[metric])

        assert np.isnan(result[metric])

    def test_unknown_metric_name_is_silently_ignored(self, binary_data):
        """Matches pre-existing behavior: unrecognized names are dropped,
        not errors."""
        y_true, y_proba = binary_data
        result = compute_scoring_metrics(
            y_true, y_proba, metrics=["AUROC", "NotAMetric"]
        )
        assert set(result.keys()) == {"AUROC", *SUPPORT_KEYS}
