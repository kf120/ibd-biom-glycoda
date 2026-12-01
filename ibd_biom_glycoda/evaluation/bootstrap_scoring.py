"""Score every bootstrap replicate at once as frequency-weighted metrics.

A replicate that draws participant ``i`` ``k`` times is the original sample
with integer weight ``k`` on ``i``. Each registered binary metric is a weighted
statistic of the original participants, so all replicates are scored with
``(n_bootstrap, n_participants)`` array operations after one sort of the
predictions, instead of re-scoring a resampled copy per replicate.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

from ibd_biom_glycoda.evaluation.metrics import (
    ALL_METRIC_NAMES,
    PROBABILITY_EPSILON,
    _prediction_logit,
    weighted_calibration_intercepts,
    weighted_calibration_slopes,
    weighted_logistic_coefficients,
)

__all__ = [
    "ADJUSTED_AUROC_COVERAGE_METRIC",
    "ADJUSTED_AUROC_METRIC",
    "COVARIATE_ADJUSTED_METRICS",
    "COVARIATE_AUROC_GAP_METRIC",
    "DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION",
    "FLAG_VALID_BOOTSTRAP_FRACTION",
    "INTERVAL_METHODS",
    "INTERVAL_STATUS_FLAGGED",
    "INTERVAL_STATUS_NOT_ESTIMABLE",
    "INTERVAL_STATUS_OK",
    "LIKELIHOOD_RATIO_METRICS",
    "OUTCOME_CONDITIONED_METRICS",
    "REPLICATE_METRIC_NAMES",
    "REPLICATE_ONLY_METRICS",
    "RESIDUAL_AGE_EFFECT_METRIC",
    "RESIDUAL_COVARIATE_METRICS",
    "RESIDUAL_FEMALE_EFFECT_METRIC",
    "BootstrapScores",
    "bootstrap_counts",
    "jackknife_weights",
    "score_bootstrap_sample",
    "score_weighted_binary_metrics",
    "summarize_bootstrap_replicates",
    "validate_interval_settings",
]

OUTCOME_CONDITIONED_METRICS = ("MeanScoreCases", "MeanScoreControls")
LIKELIHOOD_RATIO_METRICS = ("PositiveLikelihoodRatio", "NegativeLikelihoodRatio")
"""Sensitivity / FPR and FNR / specificity at the threshold. Unlike predictive
values they do not depend on the case fraction, so they can be read from
separately recruited cases and controls. Not estimable without both classes;
a zero denominator gives ``inf`` (or NaN for 0/0)."""
ADJUSTED_AUROC_METRIC = "AdjustedAUROC"
"""Covariate-adjusted AUROC (Janes and Pepe's AAUC): each case is compared only
with controls in its own covariate stratum, and stratum results are weighted by
their number of cases. It answers whether predictions rank cases above
controls of the same age and sex, so case/control differences in those
covariates cannot contribute. Cases in a stratum without controls are left
out; ``AdjustedAUROCCoverage`` reports the fraction of cases retained."""
COVARIATE_AUROC_GAP_METRIC = "CovariateAUROCGap"
"""AUROC minus covariate-adjusted AUROC: the part of discrimination
attributable to case/control differences in the covariates. Both terms are
scored from the same frequency weights, so the estimate, every replicate, and
every jackknife value are paired and the interval accounts for their
correlation."""
ADJUSTED_AUROC_COVERAGE_METRIC = "AdjustedAUROCCoverage"
"""Fraction of cases whose stratum contains at least one control."""
COVARIATE_ADJUSTED_METRICS = (
    ADJUSTED_AUROC_METRIC,
    COVARIATE_AUROC_GAP_METRIC,
    ADJUSTED_AUROC_COVERAGE_METRIC,
)
"""Metrics that need one covariate stratum per participant."""
RESIDUAL_AGE_EFFECT_METRIC = "ResidualAgeEffect"
RESIDUAL_FEMALE_EFFECT_METRIC = "ResidualFemaleEffect"
RESIDUAL_COVARIATE_METRICS = (RESIDUAL_AGE_EFFECT_METRIC, RESIDUAL_FEMALE_EFFECT_METRIC)
"""Residual covariate calibration: the age (log-odds per 10 years) and female
(log-odds versus male) coefficients of
``logit(P(y=1)) = a + b * logit(p) + age_effect * age_decades + female_effect * female``.
With the calibration slope left free, a coefficient of 0 means the predictions
already carry everything age or sex says about the outcome; a non-zero one
means the observed outcome still depends on that covariate at a given
prediction. Not estimable when the prediction logit is a linear function of
age and sex, as for a demographic-only logistic model."""
REPLICATE_ONLY_METRICS = (
    *OUTCOME_CONDITIONED_METRICS,
    *LIKELIHOOD_RATIO_METRICS,
    *COVARIATE_ADJUSTED_METRICS,
    *RESIDUAL_COVARIATE_METRICS,
)
"""Metrics defined only by this kernel, not by ``compute_scoring_metrics``."""
REPLICATE_METRIC_NAMES = ALL_METRIC_NAMES | frozenset(REPLICATE_ONLY_METRICS)

INTERVAL_METHODS = ("bca", "percentile")
DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION = 0.90
"""Below this fraction of usable replicates no interval or standard error is
reported: missing replicates are rarely missing at random (precision, for
example, is undefined exactly when the model predicts no cases), so the
remaining ones no longer describe the sampling distribution."""
FLAG_VALID_BOOTSTRAP_FRACTION = 0.99
INTERVAL_STATUS_OK = "OK"
INTERVAL_STATUS_FLAGGED = "FEW VALID REPLICATES"
INTERVAL_STATUS_NOT_ESTIMABLE = "NOT ESTIMABLE"


def bootstrap_counts(indices: np.ndarray, n_participants: int) -> np.ndarray:
    """Convert a ``(n_bootstrap, n_draws)`` index plan into per-participant counts.

    Raises
    ------
    ValueError
        If ``indices`` is not 2-D or refers to an unknown participant position.
    """
    indices = np.asarray(indices)
    if indices.ndim != 2:
        raise ValueError(f"indices must be 2-D, got shape {indices.shape}.")
    if indices.size and (indices.min() < 0 or indices.max() >= n_participants):
        raise ValueError("indices refer to an unknown participant position.")
    n_rows = indices.shape[0]
    flat = (np.arange(n_rows)[:, None] * n_participants + indices).ravel()
    return np.bincount(flat, minlength=n_rows * n_participants).reshape(
        n_rows, n_participants
    )


def _validate_inputs(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray,
    metrics: Sequence[str],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    outcomes = np.asarray(outcomes)
    probabilities = np.asarray(probabilities, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if outcomes.ndim != 1 or probabilities.shape != outcomes.shape:
        raise ValueError(
            "outcomes and probabilities must be 1-D with equal lengths; got "
            f"{outcomes.shape} and {probabilities.shape}."
        )
    if weights.ndim != 2 or weights.shape[1] != outcomes.size:
        raise ValueError(
            f"weights must have shape (n_bootstrap, {outcomes.size}); got {weights.shape}."
        )
    if not np.isin(outcomes, (0, 1)).all():
        raise ValueError("Binary metrics require outcomes encoded as 0 and 1.")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Predicted probabilities must be finite and lie in [0, 1].")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Frequency weights must be finite and non-negative.")
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")
    if isinstance(metrics, str):
        raise TypeError("metrics must be a sequence of metric names, not one string.")
    requested = tuple(dict.fromkeys(metrics))
    unknown = sorted(set(requested).difference(REPLICATE_METRIC_NAMES))
    if unknown:
        raise KeyError(f"Unknown metrics: {unknown}.")
    return outcomes.astype(float), probabilities, weights, requested


def _ratio(
    numerator: np.ndarray, denominator: np.ndarray, defined: np.ndarray
) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            defined, numerator / np.where(defined, denominator, 1.0), np.nan
        )


def _rank_metrics(
    y: np.ndarray,
    p: np.ndarray,
    weights: np.ndarray,
    n_cases: np.ndarray,
    n_controls: np.ndarray,
    requested: set[str],
) -> dict[str, np.ndarray]:
    order = np.argsort(p, kind="mergesort")
    p_sorted, y_sorted, w_sorted = p[order], y[order], weights[:, order]
    block_starts = np.flatnonzero(np.r_[True, p_sorted[1:] != p_sorted[:-1]])
    case_blocks = np.add.reduceat(w_sorted * y_sorted, block_starts, axis=1)
    control_blocks = np.add.reduceat(w_sorted * (1 - y_sorted), block_starts, axis=1)
    both = (n_cases > 0) & (n_controls > 0)
    results: dict[str, np.ndarray] = {}

    if "AUROC" in requested:
        controls_below = np.cumsum(control_blocks, axis=1) - control_blocks
        concordant = (case_blocks * (controls_below + 0.5 * control_blocks)).sum(axis=1)
        results["AUROC"] = _ratio(concordant, n_cases * n_controls, both)

    if "AUPRC" in requested:
        # Average precision with scikit-learn's step interpolation: thresholds
        # descend through the tie blocks, and each block's recall gain is
        # credited at the precision reached once that block is included.
        cases_desc = case_blocks[:, ::-1]
        true_positives = np.cumsum(cases_desc, axis=1)
        predicted_positive = true_positives + np.cumsum(control_blocks[:, ::-1], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            precision = np.where(
                predicted_positive > 0, true_positives / predicted_positive, 0.0
            )
        recall_gain = (cases_desc * precision).sum(axis=1)
        results["AUPRC"] = _ratio(recall_gain, n_cases, both)

    return results


def _weighted_concordance(
    y: np.ndarray, p: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Weighted case-control pairs ranked correctly, ties counted as half."""
    order = np.argsort(p, kind="mergesort")
    p_sorted, y_sorted, w_sorted = p[order], y[order], weights[:, order]
    block_starts = np.flatnonzero(np.r_[True, p_sorted[1:] != p_sorted[:-1]])
    case_blocks = np.add.reduceat(w_sorted * y_sorted, block_starts, axis=1)
    control_blocks = np.add.reduceat(w_sorted * (1 - y_sorted), block_starts, axis=1)
    controls_below = np.cumsum(control_blocks, axis=1) - control_blocks
    return (case_blocks * (controls_below + 0.5 * control_blocks)).sum(axis=1)


def _covariate_adjusted_metrics(
    y: np.ndarray,
    p: np.ndarray,
    weights: np.ndarray,
    n_cases: np.ndarray,
    strata: np.ndarray,
) -> dict[str, np.ndarray]:
    # A case's placement value is the share of same-stratum controls it
    # outranks; AAUC is their case-weighted mean over strata with controls.
    placement_total = np.zeros(weights.shape[0])
    matched_cases = np.zeros(weights.shape[0])
    for code in np.unique(strata[strata >= 0]):
        members = strata == code
        y_s, w_s = y[members], weights[:, members]
        cases_s, controls_s = w_s @ y_s, w_s @ (1 - y_s)
        defined = (cases_s > 0) & (controls_s > 0)
        if not defined.any():
            continue
        concordant = _weighted_concordance(y_s, p[members], w_s)
        placement_total += np.where(
            defined, concordant / np.where(defined, controls_s, 1.0), 0.0
        )
        matched_cases += np.where(defined, cases_s, 0.0)
    return {
        ADJUSTED_AUROC_METRIC: _ratio(
            placement_total, matched_cases, matched_cases > 0
        ),
        ADJUSTED_AUROC_COVERAGE_METRIC: _ratio(matched_cases, n_cases, n_cases > 0),
    }


def _threshold_metrics(
    y: np.ndarray,
    p: np.ndarray,
    weights: np.ndarray,
    n_cases: np.ndarray,
    n_controls: np.ndarray,
    threshold: float,
) -> dict[str, np.ndarray]:
    predicted_case = (p > threshold).astype(float)
    tp = weights @ (y * predicted_case)
    fp = weights @ ((1 - y) * predicted_case)
    fn = n_cases - tp
    tn = n_controls - fp
    total = n_cases + n_controls
    has_cases, has_controls = n_cases > 0, n_controls > 0
    both = has_cases & has_controls
    sensitivity = _ratio(tp, n_cases, has_cases)
    specificity = _ratio(tn, n_controls, has_controls)
    mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    # scikit-learn returns 0 when any confusion-matrix margin is empty.
    mcc = np.nan_to_num(_ratio(tp * tn - fp * fn, mcc_denominator, mcc_denominator > 0))
    fnr = _ratio(fn, n_cases, has_cases)
    fpr = _ratio(fp, n_controls, has_controls)
    return {
        "Sensitivity": sensitivity,
        "FNR": fnr,
        "Specificity": specificity,
        "FPR": fpr,
        "PositiveLikelihoodRatio": _ratio(sensitivity, fpr, both),
        "NegativeLikelihoodRatio": _ratio(fnr, specificity, both),
        "Precision": _ratio(tp, tp + fp, (tp + fp) > 0),
        "NPV": _ratio(tn, tn + fn, (tn + fn) > 0),
        "MCC": np.where(both, mcc, np.nan),
        "BAcc": np.where(both, 0.5 * (sensitivity + specificity), np.nan),
        "MCR": _ratio(fp + fn, total, total > 0),
    }


def score_weighted_binary_metrics(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray,
    metrics: Sequence[str],
    threshold: float = 0.5,
    *,
    separated_slopes_as_infinite: bool = False,
    covariate_strata: np.ndarray | None = None,
    residual_covariates: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Score binary metrics for every row of frequency weights.

    Row ``b`` of each returned array equals ``score_binary_metrics`` (plus the
    outcome-conditioned mean scores) applied to the sample in which participant
    ``i`` appears ``weights[b, i]`` times, including its NaN rules for metrics
    that are not estimable in that sample.

    Parameters
    ----------
    outcomes
        Binary outcomes encoded 0/1, shape (n,).
    probabilities
        Predicted case probabilities in [0, 1], shape (n,).
    weights
        Non-negative frequency weights, shape (n_bootstrap, n). Zero columns
        exclude a participant, so a subgroup is scored by passing its columns.
    metrics
        Names from ``REPLICATE_METRIC_NAMES``.
    threshold
        A probability strictly above it classifies as a case.
    separated_slopes_as_infinite
        Score a calibration slope whose MLE is unbounded because the
        predictions separate the classes as ``+inf`` or ``-inf`` instead of
        NaN. Use it for bootstrap replicates, not for reported estimates.
    covariate_strata
        Integer covariate stratum per participant, shape (n,), required by
        ``COVARIATE_ADJUSTED_METRICS``. Negative codes mark participants that
        cannot be matched, such as those with a missing covariate; they are
        left out of the adjusted AUROC but still count as cases in its
        coverage.
    residual_covariates
        Age in decades and a female indicator per participant, shape (n, 2),
        required by ``RESIDUAL_COVARIATE_METRICS``. Rows with a missing value
        are left out of those metrics only.

    Returns
    -------
    dict[str, ndarray]
        One array of length ``n_bootstrap`` per requested metric.

    Raises
    ------
    KeyError
        If a metric is unknown.
    TypeError
        If ``metrics`` is a single string.
    ValueError
        If shapes, outcomes, probabilities, weights, ``threshold``, or
        ``covariate_strata`` or ``residual_covariates`` are invalid, or a
        covariate metric is requested without its covariate input.
    """
    y, p, weights, requested = _validate_inputs(
        outcomes, probabilities, weights, metrics, threshold
    )
    wanted = set(requested)
    if wanted & set(COVARIATE_ADJUSTED_METRICS):
        if covariate_strata is None:
            raise ValueError(
                f"{sorted(wanted & set(COVARIATE_ADJUSTED_METRICS))} require covariate_strata."
            )
        covariate_strata = np.asarray(covariate_strata)
        if covariate_strata.shape != y.shape or not np.issubdtype(
            covariate_strata.dtype, np.integer
        ):
            raise ValueError(
                f"covariate_strata must be integer codes with shape {y.shape}; "
                f"got {covariate_strata.dtype} with shape {covariate_strata.shape}."
            )
    if wanted & set(RESIDUAL_COVARIATE_METRICS):
        if residual_covariates is None:
            raise ValueError(
                f"{sorted(wanted & set(RESIDUAL_COVARIATE_METRICS))} require residual_covariates."
            )
        residual_covariates = np.asarray(residual_covariates, dtype=float)
        if residual_covariates.shape != (y.size, 2):
            raise ValueError(
                f"residual_covariates must have shape ({y.size}, 2); "
                f"got {residual_covariates.shape}."
            )
    if y.size == 0:
        return {metric: np.full(weights.shape[0], np.nan) for metric in requested}
    n_cases = weights @ y
    n_controls = weights @ (1 - y)
    total = n_cases + n_controls
    results: dict[str, np.ndarray] = {}

    rank_wanted = set(wanted)
    if COVARIATE_AUROC_GAP_METRIC in wanted:
        rank_wanted.add("AUROC")
    results.update(_rank_metrics(y, p, weights, n_cases, n_controls, rank_wanted))
    if wanted & set(COVARIATE_ADJUSTED_METRICS):
        assert covariate_strata is not None
        results.update(
            _covariate_adjusted_metrics(y, p, weights, n_cases, covariate_strata)
        )
        if COVARIATE_AUROC_GAP_METRIC in wanted:
            results[COVARIATE_AUROC_GAP_METRIC] = (
                results["AUROC"] - results[ADJUSTED_AUROC_METRIC]
            )
    if wanted & set(RESIDUAL_COVARIATE_METRICS):
        assert residual_covariates is not None
        observed = np.isfinite(residual_covariates).all(axis=1)
        # A covariate constant across the scored sample, such as the female
        # indicator within one sex, is not identifiable; dropping it keeps the
        # other covariate's effect estimable.
        varying = [
            bool(observed.any() and np.ptp(column[observed]) > 0)
            for column in residual_covariates.T
        ]
        design = np.column_stack(
            [
                np.ones(y.size),
                _prediction_logit(p, epsilon=PROBABILITY_EPSILON),
                residual_covariates[:, varying],
            ]
        )
        coefficients = weighted_logistic_coefficients(y, design, weights * observed)
        column = 2
        for metric, included in zip(RESIDUAL_COVARIATE_METRICS, varying, strict=True):
            if included:
                results[metric] = coefficients[:, column]
                column += 1
            else:
                results[metric] = np.full(weights.shape[0], np.nan)
    if "LogLoss" in wanted:
        clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
        losses = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
        results["LogLoss"] = _ratio(weights @ losses, total, total > 0)
    if "Brier" in wanted:
        results["Brier"] = _ratio(weights @ (p - y) ** 2, total, total > 0)
    if wanted & {"CalibrationIntercept", "CalibrationSlope"}:
        logits = _prediction_logit(p, epsilon=PROBABILITY_EPSILON)
        if "CalibrationIntercept" in wanted:
            results["CalibrationIntercept"] = weighted_calibration_intercepts(
                y, logits, weights
            )
        if "CalibrationSlope" in wanted:
            results["CalibrationSlope"] = weighted_calibration_slopes(
                y,
                logits,
                weights,
                separated_as_infinite=separated_slopes_as_infinite,
            )
    if wanted & {
        "Sensitivity",
        "FNR",
        "Specificity",
        "FPR",
        "Precision",
        "NPV",
        "MCC",
        "BAcc",
        "MCR",
        *LIKELIHOOD_RATIO_METRICS,
    }:
        results.update(
            _threshold_metrics(y, p, weights, n_cases, n_controls, threshold)
        )
    if "MeanScoreCases" in wanted:
        results["MeanScoreCases"] = _ratio(weights @ (y * p), n_cases, n_cases > 0)
    if "MeanScoreControls" in wanted:
        results["MeanScoreControls"] = _ratio(
            weights @ ((1 - y) * p), n_controls, n_controls > 0
        )
    return {metric: results[metric] for metric in requested}


def jackknife_weights(n_participants: int) -> np.ndarray:
    """Return leave-one-out frequency weights, shape (n, n)."""
    return 1.0 - np.eye(n_participants)


def validate_interval_settings(
    interval_method: str,
    min_valid_bootstrap_fraction: float,
) -> None:
    """Reject unknown interval methods and out-of-range validity thresholds.

    Raises
    ------
    ValueError
        If ``interval_method`` is unknown or the fraction is outside [0, 1].
    """
    if interval_method not in INTERVAL_METHODS:
        raise ValueError(
            f"interval_method must be one of {INTERVAL_METHODS}, got {interval_method!r}."
        )
    if not 0 <= min_valid_bootstrap_fraction <= 1:
        raise ValueError(
            "min_valid_bootstrap_fraction must lie in [0, 1], "
            f"got {min_valid_bootstrap_fraction}."
        )


def _linear_quantiles(sorted_values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """``np.quantile(method="linear")`` that also interpolates toward +/-inf."""
    position = (sorted_values.size - 1) * np.asarray(levels, dtype=float)
    lower = np.floor(position).astype(int)
    upper = np.ceil(position).astype(int)
    fraction = position - lower
    low_value, high_value = sorted_values[lower], sorted_values[upper]
    with np.errstate(invalid="ignore"):
        interpolated = low_value + (high_value - low_value) * fraction
    interpolated = np.where(fraction == 0, low_value, interpolated)
    interpolated = np.where(
        np.isinf(high_value) & (fraction > 0), high_value, interpolated
    )
    return np.where(np.isinf(low_value), low_value, interpolated)


def _acceleration(jackknife: Sequence[np.ndarray]) -> float | None:
    """Return the BCa acceleration, combining independent samples additively.

    For one sample this is the usual skewness of the jackknife influence
    values; for several it follows Efron & Tibshirani (1993, eq. 14.15), as in
    ``scipy.stats.bootstrap``. A sample of one participant is resampled as
    itself and has zero influence, so it is skipped. ``None`` means the
    acceleration is undefined.
    """
    samples = [np.asarray(values, dtype=float) for values in jackknife]
    if not any(values.size >= 2 for values in samples):
        return None
    numerator = denominator = 0.0
    for values in samples:
        if not np.isfinite(values).all():
            return None
        if values.size < 2:
            continue
        n = values.size
        influence = (n - 1) * (values.mean() - values)
        numerator += float(np.sum(influence**3)) / n**3
        denominator += float(np.sum(influence**2)) / n**2
    if denominator == 0:
        return 0.0
    return numerator / (6.0 * denominator**1.5)


def _bca_levels(
    valid: np.ndarray,
    estimate: float,
    jackknife: Sequence[np.ndarray],
    alpha: float,
) -> np.ndarray | None:
    if not np.isfinite(estimate) or not jackknife:
        return None
    proportion_below = np.mean(valid < estimate) + 0.5 * np.mean(valid == estimate)
    if not 0 < proportion_below < 1:
        return None
    acceleration = _acceleration(jackknife)
    if acceleration is None:
        return None
    bias = ndtri(proportion_below)
    z = ndtri(np.array([alpha / 2, 1 - alpha / 2]))
    shrink = 1 - acceleration * (bias + z)
    if np.any(shrink <= 0):
        return None
    levels = ndtr(bias + (bias + z) / shrink)
    return levels if np.isfinite(levels).all() else None


def summarize_bootstrap_replicates(
    replicates: np.ndarray,
    estimate: float,
    *,
    jackknife: Sequence[np.ndarray] = (),
    confidence_level: float = 0.95,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> dict[str, Any]:
    """Summarize bootstrap replicates as an interval, standard error, and status.

    Replicates that are NaN (metric undefined in that resample) are invalid;
    infinite ones, such as the slope of a separated resample, are valid and
    can make an interval limit infinite. Below
    ``min_valid_bootstrap_fraction`` valid replicates, the interval and
    standard error are withheld; below ``FLAG_VALID_BOOTSTRAP_FRACTION`` they
    are reported but flagged.

    Parameters
    ----------
    replicates
        One value per bootstrap replicate.
    estimate
        The estimate on the original sample, on the replicates' scale.
    jackknife
        Leave-one-out values of the statistic, one array per independently
        resampled sample. Needed for BCa; without it, or when BCa is
        undefined, the percentile interval is returned.
    confidence_level
        Two-sided coverage in (0, 1).
    interval_method
        ``"bca"`` (bias-corrected and accelerated) or ``"percentile"``.
    min_valid_bootstrap_fraction
        Minimum valid fraction for an interval to be reported.

    Returns
    -------
    dict
        ``ci_low``, ``ci_high``, ``bootstrap_standard_error`` (infinite when
        any valid replicate is), ``n_valid_bootstrap``,
        ``valid_bootstrap_fraction``, ``interval_method`` (the method actually
        used, or ``"none"``), and ``interval_status``.

    Raises
    ------
    ValueError
        If there are no replicates or a setting is invalid.
    """
    replicates = np.asarray(replicates, dtype=float).ravel()
    if replicates.size == 0:
        raise ValueError("At least one bootstrap replicate is required.")
    if not 0 < confidence_level < 1:
        raise ValueError(
            f"confidence_level must lie strictly between 0 and 1, got {confidence_level}."
        )
    validate_interval_settings(interval_method, min_valid_bootstrap_fraction)

    valid = replicates[~np.isnan(replicates)]
    valid_fraction = valid.size / replicates.size
    summary: dict[str, Any] = {
        "ci_low": np.nan,
        "ci_high": np.nan,
        "bootstrap_standard_error": np.nan,
        "n_valid_bootstrap": int(valid.size),
        "valid_bootstrap_fraction": float(valid_fraction),
        "interval_method": "none",
        "interval_status": INTERVAL_STATUS_NOT_ESTIMABLE,
    }
    if valid.size == 0 or valid_fraction < min_valid_bootstrap_fraction:
        return summary

    alpha = 1 - confidence_level
    levels, method = np.array([alpha / 2, 1 - alpha / 2]), "percentile"
    if interval_method == "bca":
        bca_levels = _bca_levels(valid, estimate, jackknife, alpha)
        if bca_levels is not None:
            levels, method = bca_levels, "bca"
    ci_low, ci_high = _linear_quantiles(np.sort(valid), levels)

    if np.isinf(valid).any():
        standard_error = np.inf
    else:
        standard_error = float(valid.std(ddof=1)) if valid.size > 1 else np.nan
    summary.update(
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        bootstrap_standard_error=standard_error,
        interval_method=method,
        interval_status=(
            INTERVAL_STATUS_OK
            if valid_fraction >= FLAG_VALID_BOOTSTRAP_FRACTION
            else INTERVAL_STATUS_FLAGGED
        ),
    )
    return summary


@dataclass(frozen=True)
class BootstrapScores:
    """Estimates, bootstrap replicates, and jackknife values for one sample."""

    estimates: dict[str, float]
    replicates: dict[str, np.ndarray]
    jackknife: dict[str, np.ndarray]


def score_bootstrap_sample(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    counts: np.ndarray,
    metrics: Sequence[str],
    threshold: float = 0.5,
    covariate_strata: np.ndarray | None = None,
    residual_covariates: np.ndarray | None = None,
) -> BootstrapScores:
    """Score a sample's estimate, its bootstrap replicates, and its jackknife.

    Replicates score separated calibration slopes as infinite; the estimate and
    jackknife keep them NaN, so BCa falls back to the percentile interval
    whenever the slope is unbounded on a leave-one-out sample.

    Raises
    ------
    KeyError, TypeError, ValueError
        As :func:`score_weighted_binary_metrics`.
    """
    n = len(outcomes)
    estimates = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        np.ones((1, n)),
        metrics,
        threshold,
        covariate_strata=covariate_strata,
        residual_covariates=residual_covariates,
    )
    return BootstrapScores(
        estimates={metric: float(values[0]) for metric, values in estimates.items()},
        replicates=score_weighted_binary_metrics(
            outcomes,
            probabilities,
            counts,
            metrics,
            threshold,
            separated_slopes_as_infinite=True,
            covariate_strata=covariate_strata,
            residual_covariates=residual_covariates,
        ),
        jackknife=score_weighted_binary_metrics(
            outcomes,
            probabilities,
            jackknife_weights(n),
            metrics,
            threshold,
            covariate_strata=covariate_strata,
            residual_covariates=residual_covariates,
        ),
    )
