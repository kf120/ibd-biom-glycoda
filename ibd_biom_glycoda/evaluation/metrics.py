"""
@author: Konstantinos Flevaris
"""

import logging

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


def compute_ovr_metrics(y_true, y_pred, n_classes):
    """Compute one-versus-rest threshold metrics for each observed class.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True integer-encoded labels.
    y_pred : array-like of shape (n_samples,)
        Predicted integer-encoded labels.
    n_classes : int
        Total number of classes the model can predict.

    Returns
    -------
    dict
        Per-class metric dictionaries covering sensitivity, specificity, and related scores.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per_class_metrics = {}

    present = [cls for cls in range(n_classes) if cls in y_true]

    for cls in present:
        true_bin = (y_true == cls).astype(int)
        pred_bin = (y_pred == cls).astype(int)

        tp = np.sum((true_bin == 1) & (pred_bin == 1))
        tn = np.sum((true_bin == 0) & (pred_bin == 0))
        fp = np.sum((true_bin == 0) & (pred_bin == 1))
        fn = np.sum((true_bin == 1) & (pred_bin == 0))

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        mcr = (fp + fn) / len(true_bin)
        mcc = (
            matthews_corrcoef(true_bin, pred_bin) if len(np.unique(pred_bin)) > 1 else 0
        )

        per_class_metrics[cls] = {
            "Recall (TPR)": recall,
            "Precision": precision,
            "TNR (Specificity)": tnr,
            "FPR (1 - Specificity)": fpr,
            "FNR (1 - TPR)": fnr,
            "MCR": mcr,
            "MCC": mcc,
        }

    return per_class_metrics


def compute_macro_avg_metrics(y_true, y_pred, n_classes):
    """Compute macro-averaged one-versus-rest metrics for multiclass tasks.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True integer-encoded labels.
    y_pred : array-like of shape (n_samples,)
        Predicted integer-encoded labels.
    n_classes : int
        Total number of classes the model can predict.

    Returns
    -------
    dict
        Macro-averaged threshold metrics across observed classes.
    """
    per_class = compute_ovr_metrics(y_true, y_pred, n_classes)

    metrics_sum = {key: 0.0 for key in next(iter(per_class.values()))}
    n_present = len(per_class)

    for cls_metrics in per_class.values():
        for key, val in cls_metrics.items():
            metrics_sum[key] += val

    macro_metrics = {key: metrics_sum[key] / n_present for key in metrics_sum}
    return macro_metrics


THRESHOLD_METRIC_NAMES = frozenset(
    {
        "MCC",
        "BAcc",
        "Sensitivity",
        "Precision",
        "Specificity",
        "NPV",
        "FPR",
        "FNR",
        "MCR",
    }
)

# Calibration is a binary-only quantity: it is defined on a single predicted
# probability per participant. The multiclass branch returns NaN for it rather
# than inventing a macro-average.
CALIBRATION_METRIC_NAMES = frozenset({"CalibrationIntercept", "CalibrationSlope"})
BINARY_ONLY_METRIC_NAMES = CALIBRATION_METRIC_NAMES

ALL_METRIC_NAMES = (
    frozenset({"AUROC", "AUPRC", "LogLoss", "Brier"})
    | THRESHOLD_METRIC_NAMES
    | BINARY_ONLY_METRIC_NAMES
)

# Support counts accompany every metric dictionary so that no subgroup or cohort
# number can be read without the sample it came from. They are summed, not
# averaged, when fold results are combined, so they are named separately from the
# scoring metrics and are returned regardless of the requested ``metrics`` subset.
SUPPORT_KEYS = ("n", "n_cases", "n_controls")

# Case fraction is deliberately NOT stored beside the support counts. Fold
# aggregation sums counts and averages metrics, and the mean of per-fold case
# fractions is not the case fraction of the pooled sample unless every fold is
# the same size. Derive it from the summed ``n_cases`` and ``n`` instead, which
# is what ``case_fraction`` below does.

LOWER_IS_BETTER_KEYWORDS = frozenset(
    {
        "logloss",
        "loss",
        "brier",
        "mce",
        "mcr",
        "fpr",
        "fnr",
        "error",
        "nll",
        "rmse",
        "mae",
        "mse",
        "misclassification",
    }
)

# Metrics whose ideal is a target value rather than a direction. A calibration
# slope of 1.4 is as poor as one of 0.6, so "worst" for these means "furthest
# from the target", not "smallest". ``is_lower_better`` cannot express that, and
# silently reports False for them, which would rank an over-shrunk model best.
TARGET_VALUED_METRICS = {
    "CalibrationSlope": 1.0,
    "Calibration Slope": 1.0,
    "CalibrationIntercept": 0.0,
    "Calibration Intercept": 0.0,
    "ResidualAgeEffect": 0.0,
    "ResidualFemaleEffect": 0.0,
}

# Lower-is-better metrics whose names match no keyword above: a high mean score
# among controls means more false alarms, and a negative likelihood ratio near
# zero means a negative result rules out the outcome.
LOWER_IS_BETTER_METRICS = frozenset({"MeanScoreControls", "NegativeLikelihoodRatio"})

# Ranked by magnitude alone: a covariate AUROC gap of -0.05 is as far from no gap
# as one of +0.05. Kept apart from TARGET_VALUED_METRICS, which also sets the
# reference line in the assessment plots.
MAGNITUDE_RANKED_METRICS = frozenset({"CovariateAUROCGap"})

# Minimum support below which a subgroup estimate is flagged rather than read as
# evidence. Pre-specified in the analysis plan; not tuned to observed results.
MIN_CASES_FOR_SUPPORT = 20
MIN_CONTROLS_FOR_SUPPORT = 20

SUPPORT_FLAG_OK = "OK"
SUPPORT_FLAG_LOW = "LOW SUPPORT"
SUPPORT_FLAG_NOT_ESTIMABLE = "NOT ESTIMABLE"


def is_lower_better(metric_name):
    """Return True if lower values of ``metric_name`` indicate better performance.

    Target-valued metrics such as the calibration slope have no direction, so
    this returns False for them. Callers that rank estimates should use
    :func:`metric_distance_from_ideal`, which handles both cases.
    """
    if metric_name in LOWER_IS_BETTER_METRICS:
        return True
    name_norm = metric_name.lower().replace("_", " ")
    return any(keyword in name_norm for keyword in LOWER_IS_BETTER_KEYWORDS)


def is_target_valued(metric_name):
    """Return True if ``metric_name`` is scored by closeness to a target value."""
    return metric_name in TARGET_VALUED_METRICS


def metric_distance_from_ideal(metric_name, value):
    """Return a loss-like score for ``value``, where larger always means worse.

    This is the ranking key that works for every metric shape: higher-is-
    better, lower-is-better, target-valued, and magnitude-ranked. Ranking a
    calibration slope with ``is_lower_better`` alone would place 0.5 above 1.0.

    Parameters
    ----------
    metric_name : str
        Name of the metric being ranked.
    value : float
        Observed value of the metric.

    Returns
    -------
    float
        Larger values indicate worse performance. NaN input returns NaN.
    """
    value = float(value)
    if np.isnan(value):
        return np.nan
    if is_target_valued(metric_name):
        return abs(value - TARGET_VALUED_METRICS[metric_name])
    if metric_name in MAGNITUDE_RANKED_METRICS:
        return abs(value)
    return value if is_lower_better(metric_name) else -value


def compute_support(y_true):
    """Return the support counts that accompany every metric dictionary.

    Parameters
    ----------
    y_true : array-like
        Observed binary labels, where 1 denotes a case.

    Returns
    -------
    dict
        ``n``, ``n_cases``, and ``n_controls``. With more than two label values
        the case/control split is meaningless, so those two are NaN while ``n``
        still reports the slice size.
    """
    y = np.asarray(y_true)
    if np.unique(y).size > 2:
        logger.debug(
            "Case/control support undefined for %d label values.", np.unique(y).size
        )
        return {"n": int(y.size), "n_cases": np.nan, "n_controls": np.nan}
    n_cases = int(np.sum(y == 1))
    return {"n": int(y.size), "n_cases": n_cases, "n_controls": int(y.size) - n_cases}


def case_fraction(support):
    """Return cases divided by total from a support dictionary, or NaN if empty.

    Derived on demand rather than stored, so that it stays correct after fold
    aggregation sums the counts.
    """
    n = support.get("n", 0)
    if not n:
        return np.nan
    return support["n_cases"] / n


def support_flag(
    support,
    min_cases=MIN_CASES_FOR_SUPPORT,
    min_controls=MIN_CONTROLS_FOR_SUPPORT,
):
    """Classify a group's support as OK, low, or non-estimable.

    ``NOT ESTIMABLE`` takes precedence over ``LOW SUPPORT``: a group with no
    cases cannot yield a discrimination or threshold metric at all, so flagging
    it as merely sparse would overstate what is there.

    Parameters
    ----------
    support : dict
        Dictionary containing ``n``, ``n_cases``, and ``n_controls``.
    min_cases : int, optional
        Case count below which the group is flagged. Default 20.
    min_controls : int, optional
        Control count below which the group is flagged. Default 20.

    Returns
    -------
    str
        One of ``NOT ESTIMABLE``, ``LOW SUPPORT``, or ``OK``.
    """
    n_cases = support.get("n_cases", 0)
    n_controls = support.get("n_controls", 0)
    if n_cases == 0 or n_controls == 0:
        return SUPPORT_FLAG_NOT_ESTIMABLE
    if n_cases < min_cases or n_controls < min_controls:
        return SUPPORT_FLAG_LOW
    return SUPPORT_FLAG_OK


PROBABILITY_EPSILON = 1e-6
"""Clip applied before taking a logit, so that a predicted 0 or 1 does not send
the linear predictor to infinity. Reported alongside calibration estimates
because it bounds how extreme a prediction can influence the fit."""


def _prediction_logit(y_pred_proba, epsilon=PROBABILITY_EPSILON):
    """Return the logit of predictions, clipped by ``epsilon`` at both ends."""
    p = np.clip(np.asarray(y_pred_proba, dtype=float), epsilon, 1.0 - epsilon)
    return np.log(p / (1.0 - p))


def _validate_binary_labels(y_true, metric_name):
    """Raise if labels are not drawn from {0, 1}.

    Calibration is defined against a single case probability, so a label set of,
    say, {0, 2} would be scored as "no cases" rather than rejected. Fail at the
    boundary instead.
    """
    y = np.asarray(y_true)
    if y.size == 0:
        return
    unexpected = set(np.unique(y)) - {0, 1}
    if unexpected:
        raise ValueError(
            f"{metric_name} requires labels in {{0, 1}}; found {sorted(unexpected)}. "
            "Encode the case class as 1 before calling."
        )


def _has_both_outcome_classes(y_true):
    """Return True when both outcome classes are present."""
    return len(np.unique(np.asarray(y_true))) == 2


def _is_separated(y_true, linear_predictor):
    """Return True when the linear predictor separates the two outcome classes.

    With a single predictor, separation is exactly a threshold test: if no case
    sits on the control side of the boundary, the maximum-likelihood slope is
    unbounded and any finite number a solver returns is an artifact of where it
    stopped. Checking the data directly makes this independent of solver
    tolerances, which is why it is preferred to reading a convergence flag.

    ``<=`` rather than ``<`` so that quasi-complete separation, where the two
    classes touch at a single shared value, is caught as well.
    """
    y = np.asarray(y_true)
    lp = np.asarray(linear_predictor)
    lp_controls = lp[y == 0]
    lp_cases = lp[y == 1]
    if lp_controls.size == 0 or lp_cases.size == 0:
        return True
    return bool(
        lp_controls.max() <= lp_cases.min() or lp_cases.max() <= lp_controls.min()
    )


def compute_calibration_intercept(y_true, y_pred_proba, epsilon=PROBABILITY_EPSILON):
    """Compute calibration-in-the-large as an intercept update.

    Fits ``logit(P(y=1)) = a + offset``, where the offset is the prediction logit
    and the slope is fixed at 1. This is the standard calibration-in-the-large
    quantity: it asks whether predicted risks are systematically too high or too
    low, holding their spread fixed. It is not the intercept of the two-parameter
    calibration model used by :func:`compute_calibration_slope`, which absorbs
    part of any slope miscalibration into its intercept.

    Parameters
    ----------
    y_true : array-like
        Observed binary labels, where 1 denotes a case.
    y_pred_proba : array-like
        Predicted probability of the case class, one per participant.
    epsilon : float, optional
        Clip applied before the logit. Default ``PROBABILITY_EPSILON``.

    Returns
    -------
    float
        Intercept update. 0 indicates no systematic over- or under-prediction,
        positive indicates the model under-predicts risk. NaN when the sample
        contains only one outcome class, in which case the maximum-likelihood
        estimate is unbounded.
    """
    _validate_binary_labels(y_true, "Calibration intercept")
    y = np.asarray(y_true, dtype=float)
    if y.size == 0 or not _has_both_outcome_classes(y):
        logger.debug(
            "Calibration intercept not estimable: fewer than two outcome classes."
        )
        return np.nan

    offset = _prediction_logit(y_pred_proba, epsilon=epsilon)
    observed_cases = y.sum()

    def score(a):
        """Score equation of the offset logistic model; strictly decreasing in a."""
        return observed_cases - expit(offset + a).sum()

    # The score is strictly decreasing, so any sign change brackets the root.
    # Expand outwards rather than assuming a fixed window, since a badly
    # miscalibrated model can need a large shift.
    bound = 1.0
    while bound <= 64.0:
        if score(-bound) > 0 > score(bound):
            return float(brentq(score, -bound, bound, xtol=1e-10))
        bound *= 2.0

    logger.debug(
        "Calibration intercept not estimable: no sign change within +/-64 logits."
    )
    return np.nan


def compute_calibration_slope(y_true, y_pred_proba, epsilon=PROBABILITY_EPSILON):
    """Compute the calibration slope from an unpenalized logistic calibration model.

    Fits ``logit(P(y=1)) = a + b * logit(p)`` and returns ``b``. A slope below 1
    means predictions are too extreme, the usual fingerprint of overfitting; above
    1 means they are too bunched together.

    Parameters
    ----------
    y_true : array-like
        Observed binary labels, where 1 denotes a case.
    y_pred_proba : array-like
        Predicted probability of the case class, one per participant.
    epsilon : float, optional
        Clip applied before the logit. Default ``PROBABILITY_EPSILON``.

    Returns
    -------
    float
        Calibration slope, ideally 1. NaN when the sample has fewer than two
        outcome classes, when the predictions are constant, or when the two
        classes are separated by the predictions, which leaves the
        maximum-likelihood slope unbounded.
    """
    _validate_binary_labels(y_true, "Calibration slope")
    y = np.asarray(y_true)
    if y.size == 0 or not _has_both_outcome_classes(y):
        logger.debug("Calibration slope not estimable: fewer than two outcome classes.")
        return np.nan

    lp = _prediction_logit(y_pred_proba, epsilon=epsilon)
    if np.allclose(lp, lp[0]):
        logger.debug("Calibration slope not estimable: predictions are constant.")
        return np.nan
    if _is_separated(y, lp):
        logger.debug("Calibration slope not estimable: outcome classes are separated.")
        return np.nan

    slope = weighted_calibration_slopes(y, lp, np.ones((1, y.size)))[0]
    if np.isnan(slope):
        logger.debug("Calibration slope not estimable: logistic fit did not converge.")
    return float(slope)


def compute_calibration_line(y_true, y_pred_proba, epsilon=PROBABILITY_EPSILON):
    """Fit the two-parameter logistic calibration model and return both coefficients.

    Fits ``logit(P(y=1)) = a + b * logit(p)`` by unpenalized maximum
    likelihood, the same fit whose ``b`` :func:`compute_calibration_slope`
    reports. The intercept ``a`` belongs to this joint fit and differs from
    :func:`compute_calibration_intercept`, which holds the slope at 1.

    Returns
    -------
    tuple of float
        ``(a, b)``; both NaN under the conditions that make
        :func:`compute_calibration_slope` NaN.
    """
    _validate_binary_labels(y_true, "Calibration line")
    y = np.asarray(y_true, dtype=float)
    if y.size == 0 or not _has_both_outcome_classes(y):
        return np.nan, np.nan
    lp = _prediction_logit(y_pred_proba, epsilon=epsilon)
    intercept, slope = _fit_calibration_lines(
        y, lp, np.ones((1, y.size)), (0.0, 1.0), 100, 1e-10
    )[0]
    return float(intercept), float(slope)


def _replicate_estimability(y, lp, weights):
    """Return (both classes, separated, constant) masks for each weight row."""
    drawn = weights > 0
    is_case = drawn & (y == 1)
    is_control = drawn & (y == 0)
    both = is_case.any(axis=1) & is_control.any(axis=1)
    control_max = np.where(is_control, lp, -np.inf).max(axis=1)
    control_min = np.where(is_control, lp, np.inf).min(axis=1)
    case_max = np.where(is_case, lp, -np.inf).max(axis=1)
    case_min = np.where(is_case, lp, np.inf).min(axis=1)
    separated = (control_max <= case_min) | (case_max <= control_min)
    # Same tolerance as np.allclose(lp, lp[first drawn participant]).
    reference = lp[np.argmax(drawn, axis=1)]
    spread = np.where(drawn, np.abs(lp - reference[:, None]), 0.0).max(axis=1)
    constant = spread <= 1e-8 + 1e-5 * np.abs(reference)
    return both, separated, constant


def _sigmoid(x):
    """Logistic function; plain numpy is several times faster than scipy's expit."""
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def _row_dot(weights, values):
    """Return the row-wise inner products of two equally shaped matrices."""
    return np.einsum("ij,ij->i", weights, values)


def weighted_calibration_intercepts(y, offset, weights, max_iter=200, tol=1e-10):
    """Solve calibration-in-the-large for every row of frequency weights at once.

    Row ``b`` of the result equals :func:`compute_calibration_intercept` applied
    to the sample that contains participant ``i`` ``weights[b, i]`` times.

    Parameters
    ----------
    y
        Binary outcomes, shape (n,).
    offset
        Clipped prediction logits, shape (n,).
    weights
        Non-negative frequency weights, shape (B, n).

    Returns
    -------
    ndarray
        Intercept per row; NaN without both outcome classes, without a root
        inside +/-64 logits (matching the scalar function), or without
        convergence.
    """
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    weights = np.asarray(weights, dtype=float)
    result = np.full(weights.shape[0], np.nan)
    observed_cases = weights @ y
    both = (observed_cases > 0) & (weights @ (1 - y) > 0)
    has_root = (
        both
        & (observed_cases - weights @ _sigmoid(offset - 64.0) > 0)
        & (observed_cases - weights @ _sigmoid(offset + 64.0) < 0)
    )
    rows = np.flatnonzero(has_root)
    w, target = weights[rows], observed_cases[rows]
    # Bootstrap rows sit near the average-weight solution, so start there.
    start = 0.0
    if rows.size > 1:
        pilot = weighted_calibration_intercepts(
            y, offset, w.mean(axis=0, keepdims=True)
        )[0]
        start = float(np.clip(pilot, -63.0, 63.0)) if np.isfinite(pilot) else 0.0
    a = np.full(rows.size, start)
    low, high = np.full(rows.size, -64.0), np.full(rows.size, 64.0)

    # The score is strictly decreasing in ``a``, so Newton steps kept inside the
    # current sign-change bracket, with bisection otherwise, always converge.
    for _ in range(max_iter):
        if rows.size == 0:
            break
        mu = _sigmoid(offset[None, :] + a[:, None])
        score = target - _row_dot(w, mu)
        slope = _row_dot(w, mu * (1.0 - mu))
        low = np.where(score > 0, a, low)
        high = np.where(score < 0, a, high)
        newton = a + score / np.where(slope > 0, slope, np.inf)
        proposal = np.where(
            (newton > low) & (newton < high), newton, 0.5 * (low + high)
        )
        done = np.abs(proposal - a) <= tol * np.maximum(1.0, np.abs(proposal))
        a = proposal
        result[rows[done]] = a[done]
        keep = ~done
        rows, w, target, a, low, high = (
            rows[keep],
            w[keep],
            target[keep],
            a[keep],
            low[keep],
            high[keep],
        )
    return result


def weighted_calibration_slopes(
    y, lp, weights, max_iter=100, tol=1e-10, separated_as_infinite=False
):
    """Fit the logistic calibration slope for every row of frequency weights.

    Row ``b`` equals the unpenalized maximum-likelihood slope of
    ``logit(P(y=1)) = a + b * lp`` on the sample that contains participant
    ``i`` ``weights[b, i]`` times. Newton's method with step-halving is run to
    convergence, so the result is the exact MLE rather than an early-stopped
    solver iterate.

    Parameters
    ----------
    y
        Binary outcomes, shape (n,).
    lp
        Clipped prediction logits, shape (n,).
    weights
        Non-negative frequency weights, shape (B, n).
    separated_as_infinite
        Return the limit of the unbounded MLE for separated rows: ``+inf`` when
        cases have the higher predictions, ``-inf`` when they have the lower.
        Bootstrap replicates use this so that separated resamples, which are
        the most discriminating ones, stay in the replicate distribution.

    Returns
    -------
    ndarray
        Slope per row; NaN without both classes, with constant predictions,
        without convergence, or with separated predictions unless
        ``separated_as_infinite``.
    """
    y = np.asarray(y, dtype=float)
    lp = np.asarray(lp, dtype=float)
    weights = np.asarray(weights, dtype=float)
    slopes = _fit_slopes_with_warm_start(y, lp, weights, max_iter, tol)
    if separated_as_infinite:
        both, _, constant = _replicate_estimability(y, lp, weights)
        direction = _separation_direction(y, lp, weights)
        unbounded = both & ~constant & (direction != 0)
        slopes = np.where(unbounded, np.copysign(np.inf, direction), slopes)
    return slopes


def _separation_direction(y, lp, weights):
    """Return +1 (cases above controls), -1 (below) or 0 (overlap) per row."""
    drawn = weights > 0
    is_case, is_control = drawn & (y == 1), drawn & (y == 0)
    cases_above = np.where(is_control, lp, -np.inf).max(axis=1) <= np.where(
        is_case, lp, np.inf
    ).min(axis=1)
    cases_below = np.where(is_case, lp, -np.inf).max(axis=1) <= np.where(
        is_control, lp, np.inf
    ).min(axis=1)
    return cases_above.astype(float) - cases_below.astype(float)


def _fit_slopes_with_warm_start(y, lp, weights, max_iter, tol):
    start = (0.0, 1.0)
    if weights.shape[0] > 1:
        # Bootstrap rows sit near the average-weight fit, so start there.
        pilot = _fit_calibration_lines(
            y, lp, weights.mean(axis=0, keepdims=True), start, max_iter, tol
        )[0]
        if np.isfinite(pilot).all():
            start = (float(pilot[0]), float(pilot[1]))
    return _fit_calibration_lines(y, lp, weights, start, max_iter, tol)[:, 1]


def _fit_calibration_lines(y, lp, weights, start, max_iter, tol):
    """Return the (intercept, slope) MLE per weight row, NaN where not estimable."""
    result = np.full((weights.shape[0], 2), np.nan)
    both, separated, constant = _replicate_estimability(y, lp, weights)
    rows = np.flatnonzero(both & ~separated & ~constant)
    w = weights[rows]
    lp_squared = lp**2
    a, b = np.full(rows.size, start[0]), np.full(rows.size, start[1])

    def evaluate(w, a, b):
        # One exp serves both the log-likelihood and the fitted probabilities.
        eta = a[:, None] + b[:, None] * lp[None, :]
        decay = np.exp(-np.abs(eta))
        inverse = 1.0 / (1.0 + decay)
        mu = np.where(eta >= 0, inverse, decay * inverse)
        softplus = np.maximum(eta, 0.0) + np.log1p(decay)
        return _row_dot(w, y * eta - softplus), mu

    def worse(candidate, reference):
        return candidate < reference - 1e-12 * np.abs(reference)

    current, mu = evaluate(w, a, b)
    for _ in range(max_iter):
        if rows.size == 0:
            break
        weighted_residual = w * (y - mu)
        weighted_variance = w * (mu * (1.0 - mu))
        grad_a, grad_b = weighted_residual.sum(axis=1), weighted_residual @ lp
        h_aa = weighted_variance.sum(axis=1)
        h_ab = weighted_variance @ lp
        h_bb = weighted_variance @ lp_squared
        det = h_aa * h_bb - h_ab**2
        solvable = det > 0
        safe_det = np.where(solvable, det, 1.0)
        step_a = np.where(solvable, (h_bb * grad_a - h_ab * grad_b) / safe_det, 0.0)
        step_b = np.where(solvable, (h_aa * grad_b - h_ab * grad_a) / safe_det, 0.0)

        fraction = np.ones(rows.size)
        updated, updated_mu = evaluate(w, a + step_a, b + step_b)
        retry = np.flatnonzero(worse(updated, current))
        for _ in range(40):
            if retry.size == 0:
                break
            fraction[retry] *= 0.5
            updated[retry], updated_mu[retry] = evaluate(
                w[retry],
                a[retry] + fraction[retry] * step_a[retry],
                b[retry] + fraction[retry] * step_b[retry],
            )
            retry = retry[worse(updated[retry], current[retry])]
        a, b = a + fraction * step_a, b + fraction * step_b
        current, mu = updated, updated_mu

        moved = np.abs(fraction * step_a) + np.abs(fraction * step_b)
        done = solvable & (moved <= tol * (1.0 + np.abs(b)))
        result[rows[done]] = np.column_stack([a[done], b[done]])
        keep = solvable & ~done
        rows, w, a, b, current, mu = (
            rows[keep],
            w[keep],
            a[keep],
            b[keep],
            current[keep],
            mu[keep],
        )
    return result


def weighted_logistic_coefficients(
    y,
    design,
    weights,
    max_iter=100,
    tol=1e-10,
    max_condition=1e10,
    max_coefficient=50.0,
):
    """Fit an unpenalized logistic regression for every row of frequency weights.

    Row ``b`` holds the maximum-likelihood coefficients of
    ``logit(P(y=1)) = design @ beta`` on the sample that contains participant
    ``i`` ``weights[b, i]`` times. Newton's method with step-halving runs to
    convergence, as in :func:`weighted_calibration_slopes`.

    Parameters
    ----------
    y
        Binary outcomes, shape (n,).
    design
        Design matrix including any intercept column, shape (n, k). Rows with
        a non-finite value must carry zero weight.
    weights
        Non-negative frequency weights, shape (B, n).
    max_condition
        Rows whose weighted information matrix is worse conditioned than this
        are not estimable, for example when a column is a linear combination
        of the others in that sample.
    max_coefficient
        Rows whose fitted coefficients exceed this in absolute value are
        treated as separated and not estimable.

    Returns
    -------
    ndarray
        Coefficients, shape (B, k); a row is NaN without both outcome classes,
        with a rank-deficient design, with separation, or without convergence.

    Raises
    ------
    ValueError
        If shapes disagree or a weighted row of ``design`` is not finite.
    """
    y = np.asarray(y, dtype=float)
    design = np.asarray(design, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if design.ndim != 2 or design.shape[0] != y.size or weights.shape[1] != y.size:
        raise ValueError(
            f"design must have shape ({y.size}, k) and weights (B, {y.size}); "
            f"got {design.shape} and {weights.shape}."
        )
    finite_rows = np.isfinite(design).all(axis=1)
    if np.any(weights[:, ~finite_rows] > 0):
        raise ValueError(
            "Participants with non-finite covariates must carry zero weight."
        )
    design = np.where(finite_rows[:, None], design, 0.0)
    n_rows, n_columns = weights.shape[0], design.shape[1]
    result = np.full((n_rows, n_columns), np.nan)

    start = np.zeros(n_columns)
    if n_rows > 1:
        # Bootstrap rows sit near the average-weight fit, so start there.
        pilot = weighted_logistic_coefficients(
            y,
            design,
            weights.mean(axis=0, keepdims=True),
            max_iter,
            tol,
            max_condition,
            max_coefficient,
        )[0]
        if np.isfinite(pilot).all():
            start = pilot

    both = (weights @ y > 0) & (weights @ (1 - y) > 0)
    rows = np.flatnonzero(both)
    w = weights[rows]
    beta = np.tile(start, (rows.size, 1))

    def log_likelihood(w, beta):
        eta = beta @ design.T
        return _row_dot(
            w, y * eta - (np.maximum(eta, 0.0) + np.log1p(np.exp(-np.abs(eta))))
        )

    current = log_likelihood(w, beta)
    for _ in range(max_iter):
        if rows.size == 0:
            break
        mu = _sigmoid(beta @ design.T)
        gradient = (w * (y - mu)) @ design
        information = np.einsum("bn,ni,nj->bij", w * mu * (1.0 - mu), design, design)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            condition = np.linalg.cond(information)
        solvable = np.isfinite(condition) & (condition < max_condition)
        step = np.zeros_like(beta)
        if solvable.any():
            step[solvable] = np.linalg.solve(
                information[solvable], gradient[solvable][..., None]
            )[..., 0]

        fraction = np.ones(rows.size)
        updated = log_likelihood(w, beta + step)
        retry = np.flatnonzero(updated < current - 1e-12 * np.abs(current))
        for _ in range(40):
            if retry.size == 0:
                break
            fraction[retry] *= 0.5
            updated[retry] = log_likelihood(
                w[retry], beta[retry] + fraction[retry, None] * step[retry]
            )
            retry = retry[
                updated[retry] < current[retry] - 1e-12 * np.abs(current[retry])
            ]
        beta = beta + fraction[:, None] * step
        current = updated

        moved = np.abs(fraction[:, None] * step).sum(axis=1)
        bounded = np.abs(beta).max(axis=1) <= max_coefficient
        done = solvable & bounded & (moved <= tol * (1.0 + np.abs(beta).max(axis=1)))
        result[rows[done]] = beta[done]
        keep = solvable & bounded & ~done
        rows, w, beta, current = rows[keep], w[keep], beta[keep], current[keep]
    return result


def compute_scoring_metrics(
    y_true,
    y_pred_proba,
    metrics=None,
    model_classes=None,
    threshold=0.5,
):
    """Compute discrimination, probability-accuracy, and threshold metrics.

    Only the metric families needed to satisfy ``metrics`` are computed;
    requesting a small subset skips the unrequested families entirely
    rather than computing everything and filtering afterwards.

    Parameters
    ----------
    y_true : array-like
        Observed labels.
    y_pred_proba : array-like
        Predicted probabilities aligned with model classes.
    metrics : list, optional
        Subset of metric names to return; defaults to the full set. The support
        counts in ``SUPPORT_KEYS`` are returned regardless of this filter.
    model_classes : array-like, optional
        Explicit class ordering for the probability columns.
    threshold : float, optional
        Probability above which a participant is classified as a case in the
        binary branch. Default 0.5, matching the historical fixed cut-off. A
        probability exactly equal to ``threshold`` classifies as a control.
        Ignored by the multiclass branch, which uses argmax.

    Returns
    -------
    dict
        Discrimination, probability-accuracy, calibration, and threshold scores,
        always accompanied by the ``n``, ``n_cases``, and ``n_controls`` support
        counts so that no value can be read without its sample.

    Notes
    -----
    Threshold metrics use a zero-denominator convention of 0.0 rather than NaN
    (see ``tests/evaluation/test_metric_conventions.py``). Read them beside the
    support counts: a specificity of 1.0 from zero controls means "no controls",
    not "no false positives". ``Precision`` (PPV) was deliberately kept on
    this same 0.0 convention rather than moved to NaN alongside ``NPV``: doing
    so would change already-reported numbers, and the two read more
    consistently sharing one convention than not.

    ``Brier`` is on different scales in the two branches below: the
    multiclass branch sums squared error across every one-hot column (range
    [0, 2] for two classes), while the binary branch uses scikit-learn's
    single-column ``brier_score_loss`` (range [0, 1]). Do not compare a
    binary and a multiclass Brier value directly; pick one convention before
    any cross-pipeline comparison.
    """
    y_true = np.array(y_true)
    y_pred_proba = np.array(y_pred_proba)

    requested = set(metrics) if metrics is not None else set(ALL_METRIC_NAMES)
    need_auroc = "AUROC" in requested
    need_auprc = "AUPRC" in requested
    need_logloss = "LogLoss" in requested
    need_brier = "Brier" in requested
    need_cal_intercept = "CalibrationIntercept" in requested
    need_cal_slope = "CalibrationSlope" in requested
    need_threshold = bool(requested & THRESHOLD_METRIC_NAMES)

    test_classes = np.unique(y_true)
    n_test_classes = len(test_classes)

    if model_classes is None:
        n_model_classes = y_pred_proba.shape[1] if y_pred_proba.ndim > 1 else 2
        model_classes = np.arange(n_model_classes)
    else:
        model_classes = np.array(model_classes)
        n_model_classes = len(model_classes)

    if not np.all(np.isin(test_classes, model_classes)):
        raise ValueError(
            f"Test set contains classes {test_classes} not present in "
            f"model classes {model_classes}"
        )

    auroc = auprc = log_loss_value = brier_score = None
    tpr = precision = tnr = fpr = fnr = misclassification_rate = mcc = bacc = None
    npv = None
    # Binary-only quantities. The multiclass branch leaves them NaN rather than
    # macro-averaging a calibration slope, which has no accepted multiclass form.
    cal_intercept = cal_slope = np.nan

    if n_test_classes > 2 or n_model_classes > 2:
        class_indices = np.array(
            [np.where(model_classes == c)[0][0] for c in test_classes]
        )
        y_pred_proba_aligned = y_pred_proba[:, class_indices]

        # Renormalize: selecting a subset of columns leaves rows summing to < 1.
        y_pred_proba_aligned = y_pred_proba_aligned / y_pred_proba_aligned.sum(
            axis=1, keepdims=True
        )

        # y_true_bin is shared by AUROC, AUPRC, and Brier, so it is computed once.
        if need_auroc or need_auprc or need_brier:
            y_true_bin = label_binarize(y_true, classes=test_classes)

            # label_binarize returns a single column for 2 classes; expand it to
            # match the two-column probability array.
            if n_test_classes == 2 and y_true_bin.shape[1] == 1:
                y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

            if need_auroc:
                auroc = roc_auc_score(
                    y_true_bin, y_pred_proba_aligned, multi_class="ovr", average="macro"
                )
            if need_auprc:
                auprc = average_precision_score(
                    y_true_bin, y_pred_proba_aligned, average="macro"
                )
            if need_brier:
                # Summed across one-hot columns: range [0, 2] for two classes,
                # twice the scale of the binary branch's brier_score_loss below.
                brier_score = np.mean(
                    np.sum((y_true_bin - y_pred_proba_aligned) ** 2, axis=1)
                )

        if need_logloss:
            log_loss_value = log_loss(y_true, y_pred_proba_aligned)

        if need_threshold:
            y_pred = test_classes[np.argmax(y_pred_proba_aligned, axis=1)]

            macro_avg_metrics = compute_macro_avg_metrics(
                y_true, y_pred, n_test_classes
            )

            tpr = macro_avg_metrics["Recall (TPR)"]
            precision = macro_avg_metrics["Precision"]
            tnr = macro_avg_metrics["TNR (Specificity)"]
            fpr = macro_avg_metrics["FPR (1 - Specificity)"]
            fnr = macro_avg_metrics["FNR (1 - TPR)"]
            misclassification_rate = macro_avg_metrics["MCR"]
            mcc = macro_avg_metrics["MCC"]
            bacc = balanced_accuracy_score(y_true, y_pred)

    else:
        if y_pred_proba.ndim == 1 or y_pred_proba.shape[1] == 1:
            y_pred_proba_aligned = y_pred_proba.ravel()
        else:
            y_pred_proba_aligned = y_pred_proba[:, 1]

        if need_auroc:
            auroc = roc_auc_score(y_true, y_pred_proba_aligned)
        if need_auprc:
            auprc = average_precision_score(y_true, y_pred_proba_aligned)
        if need_logloss:
            log_loss_value = log_loss(y_true, y_pred_proba_aligned)
        if need_brier:
            # Single-column squared error: range [0, 1], half the multiclass
            # branch's scale above.
            brier_score = brier_score_loss(y_true, y_pred_proba_aligned)

        if need_cal_intercept:
            cal_intercept = compute_calibration_intercept(y_true, y_pred_proba_aligned)
        if need_cal_slope:
            cal_slope = compute_calibration_slope(y_true, y_pred_proba_aligned)

        if need_threshold:
            # Strictly above the threshold classifies as a case, so a probability
            # exactly equal to it predicts the control class.
            y_pred = (y_pred_proba_aligned > threshold).astype(int)

            tp = np.sum((y_true == 1) & (y_pred == 1))
            tn = np.sum((y_true == 0) & (y_pred == 0))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            fn = np.sum((y_true == 1) & (y_pred == 0))

            # Compute threshold-based metrics. Empty denominators return 0.0, the
            # convention already fixed for the pre-existing metrics; NPV follows
            # it so the whole threshold family reads the same way.
            if "Sensitivity" in requested:
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            if "Precision" in requested:
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            if "NPV" in requested:
                npv = tn / (tn + fn) if (tn + fn) > 0 else 0
            if "Specificity" in requested:
                tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
            if "FPR" in requested:
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            if "FNR" in requested:
                fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
            if "MCR" in requested:
                misclassification_rate = (fp + fn) / len(y_true)
            if "MCC" in requested:
                mcc = matthews_corrcoef(y_true, y_pred)
            if "BAcc" in requested:
                bacc = balanced_accuracy_score(y_true, y_pred)

    all_results = {}
    if need_auroc:
        all_results["AUROC"] = auroc
    if need_auprc:
        all_results["AUPRC"] = auprc
    if need_logloss:
        all_results["LogLoss"] = log_loss_value
    if need_brier:
        all_results["Brier"] = brier_score
    if need_cal_intercept:
        all_results["CalibrationIntercept"] = cal_intercept
    if need_cal_slope:
        all_results["CalibrationSlope"] = cal_slope
    if need_threshold:
        all_results["MCC"] = mcc
        all_results["BAcc"] = bacc
        all_results["Sensitivity"] = tpr
        all_results["Precision"] = precision
        # Undefined in the multiclass branch, which has no NPV macro-average.
        all_results["NPV"] = npv if npv is not None else np.nan
        all_results["Specificity"] = tnr
        all_results["FPR"] = fpr
        all_results["FNR"] = fnr
        all_results["MCR"] = misclassification_rate

    if metrics is not None:
        results = {
            metric: all_results[metric] for metric in metrics if metric in all_results
        }
    else:
        results = all_results

    # Support counts bypass the metric filter: every number above is
    # uninterpretable without them, so a caller must not be able to request a
    # subgroup metric without the sample it was computed on.
    results.update(compute_support(y_true))

    return results
