"""Participant-level error analysis for cohort-held-out ensemble predictions.

Three questions are kept apart, because their answers mean different things:

- **Observed errors.** Where false negatives (among cases) and false positives
  (among controls) occur, by age, recorded sex, and pre-specified glycan
  balances. These are associations in the evaluation sample.
- **Paired transitions.** Which participants are rescued or newly harmed when
  one configuration replaces another on the same participants.
- **Composition sensitivity.** How the fitted ensemble responds to a declared
  log-ratio change of a participant's glycan composition, with the observed
  label held fixed. This describes the fitted model under hypothetical inputs;
  it is not a disease or intervention effect.

The evaluated model is the arithmetic-mean probability ensemble over fold and
seed fits, as everywhere else in the participant assessment. Classification
follows the codebase rule ``p > threshold``. Every interval comes from the
cohort-by-outcome stratified participant bootstrap (BCa, percentile fallback),
conditional on the fitted ensemble.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from ibd_biom_glycoda.data.glycan_traits import (
    AGALACTOSYLATED_PEAKS,
    GALACTOSYLATED_PEAKS,
    NEUTRAL_G1_PEAKS,
    NEUTRAL_G2_PEAKS,
    SIALYLATED_PEAKS,
)
from ibd_biom_glycoda.evaluation.bootstrap_scoring import summarize_bootstrap_replicates
from ibd_biom_glycoda.evaluation.metrics import (
    MIN_CASES_FOR_SUPPORT,
    PROBABILITY_EPSILON,
    SUPPORT_FLAG_LOW,
    SUPPORT_FLAG_NOT_ESTIMABLE,
    SUPPORT_FLAG_OK,
)
from ibd_biom_glycoda.evaluation.participant_predictions import (
    ANALYSIS_CONFIGURATION_COLUMNS,
    PARTICIPANT_CONFIGURATION_COLUMNS,
    ParticipantBootstrapPlan,
    aggregate_participant_predictions,
    create_participant_bootstrap_plan,
    participant_bootstrap_strata,
)
from ibd_biom_glycoda.evaluation.subgroup_assessment import _subgroup_labels

__all__ = [
    "ERROR_ANALYSIS_SUBGROUP_DIMENSIONS",
    "ERROR_TYPES",
    "GLYCAN_DIRECTIONS",
    "GROUP_GAP_COMPONENTS",
    "NEUTRAL_G1_PEAKS",
    "NEUTRAL_G2_PEAKS",
    "SIALYLATED_PEAKS",
    "TRANSITIONS",
    "LogRatioDirection",
    "build_participant_error_table",
    "classify_error_transitions",
    "classify_prediction_confidence",
    "decompose_group_error_gaps",
    "expected_confident_errors",
    "feature_conditioned_error_rates",
    "glycan_balances",
    "perturb_compositions",
    "summarize_confident_errors",
    "summarize_error_transitions",
]

ERROR_TYPES = ("TP", "TN", "FP", "FN")
TRANSITIONS = ("correct_to_correct", "rescued", "newly_harmed", "persistent_error")
ERROR_ANALYSIS_SUBGROUP_DIMENSIONS = ("overall", "age", "sex", "age_sex")
_ERROR_RATE_BY_OUTCOME = {1: "FNR", 0: "FPR"}
_OUTCOME_CLASS = {1: "case", 0: "control"}
# Matches the clip scikit-learn's log_loss applies, so the mean individual
# loss reproduces the LogLoss metric.
_LOSS_EPSILON = np.finfo(float).eps

# Annotated groups (NEUTRAL_G1_PEAKS, NEUTRAL_G2_PEAKS, SIALYLATED_PEAKS) are
# derived from the Oxford annotations in ibd_biom_glycoda.data.glycan_traits,
# fixed before any error was inspected. GP5 (M5) and GP20 (unannotated) belong
# to no group.


@dataclass(frozen=True)
class LogRatioDirection:
    """An isometric log-ratio balance between two disjoint glycan-peak groups.

    The balance is ``sqrt(r s / (r + s)) * ln(g_num / g_den)``, with ``g`` the
    geometric mean of each group, in natural-log units. ``unit_vector`` is the
    matching unit-norm, zero-sum CLR direction: perturbing a composition by
    ``exp(delta * v)`` changes this balance by exactly ``delta`` and leaves
    every orthogonal balance unchanged. Positive ``delta`` raises the
    numerator group relative to the denominator group.
    """

    name: str
    numerator: tuple[str, ...]
    denominator: tuple[str, ...]
    description: str = ""
    label: str = ""
    """Short display label for figures; ``name`` when empty."""

    def __post_init__(self) -> None:
        numerator, denominator = tuple(self.numerator), tuple(self.denominator)
        if not numerator or not denominator:
            raise ValueError(f"Direction {self.name!r} needs non-empty peak groups.")
        if len(set(numerator)) != len(numerator) or len(set(denominator)) != len(
            denominator
        ):
            raise ValueError(f"Direction {self.name!r} repeats a peak within a group.")
        overlap = sorted(set(numerator).intersection(denominator))
        if overlap:
            raise ValueError(
                f"Direction {self.name!r} has overlapping groups: {overlap}."
            )
        object.__setattr__(self, "numerator", numerator)
        object.__setattr__(self, "denominator", denominator)
        if not self.label:
            object.__setattr__(self, "label", self.name)

    def unit_vector(self, columns: Sequence[str]) -> np.ndarray:
        """Return the unit CLR direction over ``columns``; unassigned peaks get 0.

        Raises
        ------
        KeyError
            If a peak of either group is not among ``columns``.
        """
        columns = list(columns)
        missing = [
            peak for peak in (*self.numerator, *self.denominator) if peak not in columns
        ]
        if missing:
            raise KeyError(
                f"Direction {self.name!r} needs peaks absent from the data: {missing}."
            )
        r, s = len(self.numerator), len(self.denominator)
        vector = np.zeros(len(columns))
        vector[[columns.index(peak) for peak in self.numerator]] = np.sqrt(
            s / (r * (r + s))
        )
        vector[[columns.index(peak) for peak in self.denominator]] = -np.sqrt(
            r / (s * (r + s))
        )
        return vector

    def balance(self, compositions: pd.DataFrame) -> pd.Series:
        """Return each row's balance in natural-log ILR units.

        Raises
        ------
        KeyError, ValueError
            As :func:`_log_compositions` and :meth:`unit_vector`.
        """
        log_values = _log_compositions(compositions)
        return pd.Series(
            log_values @ self.unit_vector(compositions.columns),
            index=compositions.index,
            name=self.name,
        )


GLYCAN_DIRECTIONS = (
    LogRatioDirection(
        "agalactosylated_vs_galactosylated",
        AGALACTOSYLATED_PEAKS,
        GALACTOSYLATED_PEAKS,
        "Agalactosylated (G0) versus all galactosylated peaks",
        "G0 vs galactosylated",
    ),
    LogRatioDirection(
        "neutral_g2_vs_g1",
        NEUTRAL_G2_PEAKS,
        NEUTRAL_G1_PEAKS,
        "Neutral digalactosylated (G2) versus neutral monogalactosylated (G1) peaks",
        "Neutral G2 vs G1",
    ),
    LogRatioDirection(
        "sialylated_vs_neutral_galactosylated",
        SIALYLATED_PEAKS,
        NEUTRAL_G1_PEAKS + NEUTRAL_G2_PEAKS,
        "Sialylated versus neutral galactosylated peaks",
        "Sialylated vs neutral",
    ),
)


def _require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"Missing required columns: {missing}.")


def _log_compositions(compositions: pd.DataFrame) -> np.ndarray:
    values = compositions.to_numpy(dtype=float)
    # Zero handling: none. Every part must be observed and positive, because
    # a replacement value would itself be an unvalidated modeling choice.
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            "Compositions must be finite and strictly positive; zeros are not imputed."
        )
    return np.log(values)


def glycan_balances(
    compositions: pd.DataFrame,
    directions: Sequence[LogRatioDirection] = GLYCAN_DIRECTIONS,
) -> pd.DataFrame:
    """Return one natural-log ILR balance column per direction."""
    return pd.concat(
        [direction.balance(compositions) for direction in directions], axis=1
    )


def perturb_compositions(
    compositions: pd.DataFrame,
    direction: LogRatioDirection,
    delta: float,
) -> pd.DataFrame:
    """Move every composition by ``delta`` balance units along ``direction``.

    ``x'_j = x_j exp(delta v_j)``, re-closed to each row's original total, so
    the result stays a positive composition on the input's scale.

    Parameters
    ----------
    compositions
        Positive peak abundances (rows are participants), e.g. percentages.
    delta
        Change in the direction's balance, in natural-log ILR units.

    Raises
    ------
    KeyError, ValueError
        If a direction peak is missing or a composition is not positive.
    """
    log_values = _log_compositions(compositions)
    totals = np.exp(log_values).sum(axis=1, keepdims=True)
    shifted = np.exp(log_values + delta * direction.unit_vector(compositions.columns))
    closed = shifted / shifted.sum(axis=1, keepdims=True) * totals
    return pd.DataFrame(closed, index=compositions.index, columns=compositions.columns)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
    return np.log(clipped) - np.log1p(-clipped)


def _classification_columns(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, np.ndarray]:
    predicted_positive = probabilities > thresholds
    correct = predicted_positive == (outcomes == 1)
    error_type = np.select(
        [
            predicted_positive & (outcomes == 1),
            ~predicted_positive & (outcomes == 0),
            predicted_positive & (outcomes == 0),
        ],
        ["TP", "TN", "FP"],
        default="FN",
    )
    clipped = np.clip(probabilities, _LOSS_EPSILON, 1 - _LOSS_EPSILON)
    return {
        "predicted_positive": predicted_positive,
        "correct": correct,
        "error_type": error_type,
        "margin": (2 * outcomes - 1) * (_logit(probabilities) - _logit(thresholds)),
        "on_boundary": probabilities == thresholds,
        "log_loss": -(outcomes * np.log(clipped) + (1 - outcomes) * np.log1p(-clipped)),
        "brier": (probabilities - outcomes) ** 2,
    }


def build_participant_error_table(
    components: pd.DataFrame,
    compositions: pd.DataFrame | None = None,
    directions: Sequence[LogRatioDirection] = GLYCAN_DIRECTIONS,
) -> pd.DataFrame:
    """Build one error row per participant and analysis configuration.

    Probabilities are the fold-and-seed ensemble means. ``margin`` is
    ``(2y - 1) * (logit(p) - logit(t))`` with probabilities clipped to
    ``[PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON]``: positive is correct,
    negative incorrect. Because a case is predicted only when ``p > t``, a
    prediction exactly at the threshold (``on_boundary``) is a false negative
    for a case and a true negative for a control. ``log_loss`` and ``brier``
    are individual losses whose means reproduce the LogLoss and Brier
    metrics. ``component_probability_sd`` is the spread across fold and seed
    fits: algorithm stability, not calibrated predictive uncertainty.

    Parameters
    ----------
    components
        Output of :func:`build_loco_prediction_components`.
    compositions
        Optional GP abundances indexed by participant ID. When given, the peak
        columns and one balance column per direction are joined.

    Raises
    ------
    KeyError
        If a component column is missing or a participant has no composition.
    ValueError
        As :func:`aggregate_participant_predictions`, or if compositions are
        not positive.
    """
    predictions = aggregate_participant_predictions(components)
    spread = (
        components.groupby(
            list(PARTICIPANT_CONFIGURATION_COLUMNS), dropna=False, sort=False
        )["predicted_probability"]
        .agg(
            component_probability_sd="std",
            component_probability_min="min",
            component_probability_max="max",
        )
        .reset_index()
    )
    table = predictions.merge(
        spread,
        on=list(PARTICIPANT_CONFIGURATION_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    outcomes = table["outcome"].to_numpy(dtype=int)
    table = table.assign(
        outcome_class=np.where(outcomes == 1, _OUTCOME_CLASS[1], _OUTCOME_CLASS[0]),
        **_classification_columns(
            table["predicted_probability"].to_numpy(dtype=float),
            outcomes,
            table["threshold"].to_numpy(dtype=float),
        ),
    )
    if compositions is None:
        return table

    missing = sorted(
        set(table["participant_id"]).difference(compositions.index), key=str
    )
    if missing:
        raise KeyError(f"No composition for participants: {missing[:5]}.")
    linked = pd.concat(
        [compositions, glycan_balances(compositions, directions)], axis=1
    )
    return table.join(linked, on="participant_id")


def _resolve_plan(
    frame: pd.DataFrame,
    plan: ParticipantBootstrapPlan | None,
    n_bootstrap: int,
    random_state: int,
) -> ParticipantBootstrapPlan:
    if plan is not None:
        return plan
    return create_participant_bootstrap_plan(
        frame["participant_id"],
        participant_bootstrap_strata(frame),
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )


def _masked_mean_summary(
    values: np.ndarray,
    mask: np.ndarray,
    plan: ParticipantBootstrapPlan,
    confidence_level: float,
    interval_method: str,
) -> dict[str, Any]:
    """Mean of ``values`` over ``mask`` with its stratified-bootstrap interval.

    ``values`` and ``mask`` are in plan order. A rate is the mean of a 0/1
    indicator; a paired change is the mean of a per-participant difference.
    """
    values = np.asarray(values, dtype=float)
    n_members = int(mask.sum())
    estimate = float(values[mask].mean()) if n_members else np.nan
    if n_members == 0:
        replicates = np.full(plan.n_bootstrap, np.nan)
        jackknife: list[np.ndarray] = []
    else:
        weights = plan.counts[:, mask]
        denominator = weights.sum(axis=1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            replicates = np.where(
                denominator > 0, weights @ values[mask] / denominator, np.nan
            )
        jackknife = []
        if n_members > 1:
            leave_one_out = (values[mask].sum() - values[mask]) / (n_members - 1)
            jackknife = plan.split_by_stratum(
                plan.pad_jackknife(leave_one_out, estimate, mask)
            )
    summary = summarize_bootstrap_replicates(
        replicates,
        estimate,
        jackknife=jackknife,
        confidence_level=confidence_level,
        interval_method=interval_method,
    )
    return {"estimate": estimate, **summary}


def _class_support_flag(n: int, minimum: int) -> str:
    if n == 0:
        return SUPPORT_FLAG_NOT_ESTIMABLE
    return SUPPORT_FLAG_LOW if n < minimum else SUPPORT_FLAG_OK


# A configuration spans every held-out cohort, so one bootstrap plan (with
# cohort as a resampling stratum) covers all of its participants. The
# threshold value is excluded because development-selected thresholds differ
# between held-out cohorts of one configuration; each row keeps its own.
_CONFIGURATION_KEY = tuple(
    column
    for column in ANALYSIS_CONFIGURATION_COLUMNS
    if column not in {"held_out_cohort", "threshold"}
)


def _configuration_groups(
    frame: pd.DataFrame,
) -> Iterable[tuple[dict[str, Any], pd.DataFrame]]:
    columns = list(_CONFIGURATION_KEY)
    for key, group in frame.groupby(columns, dropna=False, sort=False):
        if group["participant_id"].duplicated().any():
            raise ValueError("Each configuration must have one row per participant.")
        yield dict(zip(columns, key, strict=True)), group


def _subgroups(
    frame: pd.DataFrame,
    dimensions: Sequence[str],
) -> Iterable[tuple[str, Any, np.ndarray]]:
    for dimension in dimensions:
        if dimension == "overall":
            yield dimension, "overall", np.ones(len(frame), dtype=bool)
            continue
        labels = _subgroup_labels(frame, dimension).to_numpy()
        for group in pd.unique(labels):
            yield dimension, group, labels == group


def _validate_dimensions(dimensions: Sequence[str]) -> tuple[str, ...]:
    dimensions = tuple(dimensions)
    unknown = sorted(set(dimensions).difference(ERROR_ANALYSIS_SUBGROUP_DIMENSIONS))
    if unknown:
        raise ValueError(
            f"Unknown subgroup dimensions {unknown}; choose from {ERROR_ANALYSIS_SUBGROUP_DIMENSIONS}."
        )
    return dimensions


def _feature_bins(values: pd.Series, n_bins: int, categorical: bool) -> pd.Series:
    if categorical:
        return values.astype(object)
    return pd.qcut(values, q=n_bins, labels=False, duplicates="drop")


def feature_conditioned_error_rates(
    error_table: pd.DataFrame,
    feature: str,
    *,
    n_bins: int = 4,
    categorical: bool = False,
    min_per_class: int = 10,
    plan: ParticipantBootstrapPlan | None = None,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
) -> pd.DataFrame:
    """Estimate FNR among cases and FPR among controls within feature regions.

    Regions are within-cohort quantile bins of ``feature`` over cases and
    controls together, so both rates describe the same region; tied values
    can merge bins. Rates are never pooled across outcome classes, which would
    mix two failure modes with the sampled case fraction. Participants with a
    missing feature value are left out.

    Parameters
    ----------
    error_table
        Output of :func:`build_participant_error_table`.
    n_bins
        Requested quantile bins per cohort (continuous features).
    categorical
        Treat each value of ``feature`` as its own region.
    min_per_class
        A region with fewer outcome-class members is flagged ``LOW SUPPORT``.
    plan
        Shared bootstrap plan; built from the first configuration if omitted.

    Raises
    ------
    KeyError
        If ``feature`` or a required column is absent.
    ValueError
        If ``n_bins`` is not positive or a configuration repeats a participant.
    """
    _require_columns(
        error_table, (feature, "correct", "outcome", *ANALYSIS_CONFIGURATION_COLUMNS)
    )
    if n_bins < 1:
        raise ValueError(f"n_bins must be positive, got {n_bins}.")

    rows = []
    for configuration, group in _configuration_groups(error_table):
        plan = _resolve_plan(group, plan, n_bootstrap, random_state)
        aligned = plan.align(group)
        errors = (~aligned["correct"].to_numpy(dtype=bool)).astype(float)
        outcomes = aligned["outcome"].to_numpy(dtype=int)
        for cohort in pd.unique(aligned["held_out_cohort"]):
            in_cohort = aligned["held_out_cohort"].eq(cohort).to_numpy()
            feature_values = aligned.loc[in_cohort, feature]
            bins = pd.Series(np.nan, index=aligned.index, dtype=object)
            bins.loc[in_cohort] = _feature_bins(
                feature_values.dropna(), n_bins, categorical
            ).reindex(feature_values.index)
            for region in pd.unique(bins.loc[in_cohort].dropna()):
                in_region = in_cohort & bins.eq(region).to_numpy()
                region_values = aligned.loc[in_region, feature]
                for outcome, rate_name in _ERROR_RATE_BY_OUTCOME.items():
                    mask = in_region & (outcomes == outcome)
                    n = int(mask.sum())
                    rows.append(
                        {
                            **configuration,
                            "held_out_cohort": cohort,
                            "feature": feature,
                            "region": region,
                            "feature_low": region_values.min()
                            if not categorical
                            else region,
                            "feature_high": region_values.max()
                            if not categorical
                            else region,
                            "feature_median": region_values.median()
                            if not categorical
                            else region,
                            "outcome_class": _OUTCOME_CLASS[outcome],
                            "error_rate": rate_name,
                            "n": n,
                            "n_errors": int(errors[mask].sum()),
                            **_masked_mean_summary(
                                errors, mask, plan, confidence_level, interval_method
                            ),
                            "support_flag": _class_support_flag(n, min_per_class),
                        }
                    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Between-group error gaps: ranking versus operating point, and standardization
# ---------------------------------------------------------------------------

GROUP_GAP_COMPONENTS = (
    "gap",
    "ranking",
    "operating",
    "ranking_reverse",
    "operating_reverse",
    "rate_first",
    "rate_second",
)
"""Rows reported per configuration, cohort, and error rate by
:func:`decompose_group_error_gaps`."""

_ERROR_RATE_OUTCOME = {"FNR": 1, "FPR": 0}


def _weighted_roc(
    outcomes: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fpr, tpr)`` operating points for each row of ``weights``.

    Points are ordered by decreasing threshold under ``p > t``, start at
    ``(0, 0)``, and include one point per distinct score, so tied scores move
    both coordinates together. Rows without a case or a control are NaN.
    """
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    is_case = outcomes[order] == 1
    weights = weights[:, order]
    block_end = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    true_positive = np.cumsum(weights * is_case, axis=1)[:, block_end]
    false_positive = np.cumsum(weights * ~is_case, axis=1)[:, block_end]
    start = np.zeros((len(weights), 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = np.hstack([start, true_positive / true_positive[:, -1:]])
        fpr = np.hstack([start, false_positive / false_positive[:, -1:]])
    return fpr, tpr


def _best_tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target: float) -> float:
    """Highest TPR on the piecewise-linear ROC at ``target`` FPR."""
    if not (np.isfinite(target) and np.isfinite(fpr).all()):
        return np.nan
    # Last point with fpr <= target: at a vertical segment this is its top.
    j = int(np.searchsorted(fpr, target, side="right")) - 1
    if j >= len(fpr) - 1 or fpr[j] == target:
        return float(tpr[j])
    step = (target - fpr[j]) / (fpr[j + 1] - fpr[j])
    return float(tpr[j] + step * (tpr[j + 1] - tpr[j]))


def _best_fpr_at_tpr(fpr: np.ndarray, tpr: np.ndarray, target: float) -> float:
    """Lowest FPR on the piecewise-linear ROC at ``target`` TPR."""
    if not (np.isfinite(target) and np.isfinite(tpr).all()):
        return np.nan
    # First point with tpr >= target: at a horizontal segment this is its left end.
    j = int(np.searchsorted(tpr, target, side="left"))
    if j == 0 or tpr[j] == target:
        return float(fpr[j])
    step = (target - tpr[j - 1]) / (tpr[j] - tpr[j - 1])
    return float(fpr[j - 1] + step * (fpr[j] - fpr[j - 1]))


def _rates_at_threshold(
    outcomes: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positive = scores > threshold
    is_case = outcomes == 1
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = (weights @ (positive & is_case)) / (weights @ is_case)
        fpr = (weights @ (positive & ~is_case)) / (weights @ ~is_case)
    return tpr, fpr


def _group_gap_components(
    outcomes: np.ndarray,
    scores: np.ndarray,
    in_first: np.ndarray,
    threshold: float,
    weights: np.ndarray,
    error_rate: str,
) -> dict[str, np.ndarray]:
    """Decompose ``rate(first) - rate(second)`` for each row of ``weights``.

    ``weights`` covers the participants of both groups (columns), one row per
    resample. The matched point is the best operating point on one group's
    own ROC at the other group's rate: the highest TPR at a given FPR for
    FNR, the lowest FPR at a given TPR for FPR.
    """
    sides: dict[str, dict[str, Any]] = {}
    for name, mask in (("first", in_first), ("second", ~in_first)):
        group_weights = weights[:, mask]
        tpr, fpr = _rates_at_threshold(
            outcomes[mask], scores[mask], threshold, group_weights
        )
        roc_fpr, roc_tpr = _weighted_roc(outcomes[mask], scores[mask], group_weights)
        sides[name] = {"tpr": tpr, "fpr": fpr, "roc": (roc_fpr, roc_tpr)}

    def matched(side: str, other: str) -> np.ndarray:
        roc_fpr, roc_tpr = sides[side]["roc"]
        if error_rate == "FNR":
            targets = sides[other]["fpr"]
            return np.array(
                [
                    _best_tpr_at_fpr(roc_fpr[row], roc_tpr[row], targets[row])
                    for row in range(len(targets))
                ]
            )
        targets = sides[other]["tpr"]
        return np.array(
            [
                _best_fpr_at_tpr(roc_fpr[row], roc_tpr[row], targets[row])
                for row in range(len(targets))
            ]
        )

    first_matched, second_matched = (
        matched("first", "second"),
        matched("second", "first"),
    )
    if error_rate == "FNR":
        rate_first, rate_second = 1 - sides["first"]["tpr"], 1 - sides["second"]["tpr"]
        # FNR_1 - FNR_2 = TPR_2 - TPR_1, split at group 1's best TPR at FPR_2.
        ranking = sides["second"]["tpr"] - first_matched
        operating = first_matched - sides["first"]["tpr"]
        ranking_reverse = second_matched - sides["first"]["tpr"]
        operating_reverse = sides["second"]["tpr"] - second_matched
    else:
        rate_first, rate_second = sides["first"]["fpr"], sides["second"]["fpr"]
        # FPR_1 - FPR_2, split at group 1's lowest FPR reaching TPR_2.
        ranking = first_matched - sides["second"]["fpr"]
        operating = sides["first"]["fpr"] - first_matched
        ranking_reverse = sides["first"]["fpr"] - second_matched
        operating_reverse = second_matched - sides["second"]["fpr"]
    return {
        "gap": rate_first - rate_second,
        "ranking": ranking,
        "operating": operating,
        "ranking_reverse": ranking_reverse,
        "operating_reverse": operating_reverse,
        "rate_first": rate_first,
        "rate_second": rate_second,
    }


def _summarize_weighted_statistic(
    statistic,
    plan: ParticipantBootstrapPlan,
    members: np.ndarray,
    confidence_level: float,
    interval_method: str,
) -> dict[str, dict[str, Any]]:
    """Estimate, replicates, and leave-one-out values of a weighted statistic.

    ``statistic(weights)`` maps a ``(rows, members)`` weight matrix to a dict
    of per-row arrays. Unit weights give the estimate, the plan's counts give
    the replicates, and unit weights with one zero give the jackknife.
    """
    n_members = int(members.sum())
    estimates = statistic(np.ones((1, n_members)))
    replicates = statistic(plan.counts[:, members].astype(float))
    jackknife = statistic(1.0 - np.eye(n_members))
    summaries = {}
    for name, estimate in estimates.items():
        estimate = float(estimate[0])
        leave_one_out = (
            plan.split_by_stratum(
                plan.pad_jackknife(jackknife[name], estimate, members)
            )
            if np.isfinite(estimate)
            else []
        )
        with np.errstate(invalid="ignore"):
            summaries[name] = {
                "estimate": estimate,
                **summarize_bootstrap_replicates(
                    replicates[name],
                    estimate,
                    jackknife=leave_one_out,
                    confidence_level=confidence_level,
                    interval_method=interval_method,
                ),
            }
    return summaries


def _validate_group_gap_arguments(
    error_table: pd.DataFrame,
    group_column: str,
    first_group: Any,
    second_group: Any,
    error_rates: Sequence[str],
) -> tuple[str, ...]:
    _require_columns(
        error_table,
        (
            group_column,
            "predicted_probability",
            "correct",
            "outcome",
            *ANALYSIS_CONFIGURATION_COLUMNS,
        ),
    )
    if first_group == second_group:
        raise ValueError("first_group and second_group must differ.")
    error_rates = (error_rates,) if isinstance(error_rates, str) else tuple(error_rates)
    unknown = sorted(set(error_rates).difference(_ERROR_RATE_OUTCOME))
    if unknown or not error_rates:
        raise ValueError(
            f"error_rates must be drawn from {tuple(_ERROR_RATE_OUTCOME)}; got {error_rates}."
        )
    return error_rates


def _cohort_threshold(aligned: pd.DataFrame, in_cohort: np.ndarray) -> float:
    thresholds = pd.unique(aligned.loc[in_cohort, "threshold"])
    if len(thresholds) != 1:
        raise ValueError(
            f"A held-out cohort must have one threshold; got {sorted(thresholds)}."
        )
    return float(thresholds[0])


def decompose_group_error_gaps(
    error_table: pd.DataFrame,
    *,
    group_column: str = "sex",
    first_group: Any = "F",
    second_group: Any = "M",
    error_rates: Sequence[str] = ("FNR", "FPR"),
    plan: ParticipantBootstrapPlan | None = None,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
) -> pd.DataFrame:
    """Split a within-cohort error-rate gap into ranking and operating-point parts.

    For FNR, ``FNR_first - FNR_second = TPR_second - TPR_first`` at the
    cohort's threshold ``t`` (rule ``p > t``). The first group's ROC is read
    at the second group's FPR, taking the best (highest) TPR the first group
    reaches there, and the gap is split exactly into

    - ``ranking = TPR_second - TPR_first(at FPR_second)``: the shortfall that
      remains even at the first group's best threshold for that FPR, because
      its ROC is lower;
    - ``operating = TPR_first(at FPR_second) - TPR_first``: the part due to
      the first group sitting at a different point on its own ROC, as when its
      scores are shifted relative to the shared threshold.

    The ``_reverse`` components read the second group's ROC at the first
    group's FPR instead; the two orders can differ, and both are reported.
    FPR gaps are split the same way at matched TPR, taking the lowest FPR.
    ROCs are piecewise linear between the operating points of distinct
    scores. A ranking part near 0 means a group-specific threshold could
    remove most of the gap; a large ranking part means no threshold can.

    Intervals come from the stratified participant bootstrap (BCa with one
    jackknife sample per resampling stratum, percentile fallback), so they
    share the plan of every other error-analysis output. Participants whose
    group is neither ``first_group`` nor ``second_group`` are left out.

    Raises
    ------
    KeyError
        If a required column is absent.
    ValueError
        If the groups coincide, an error rate is unknown, a held-out cohort
        has more than one threshold, or a configuration repeats a participant.
    """
    error_rates = _validate_group_gap_arguments(
        error_table, group_column, first_group, second_group, error_rates
    )
    rows = []
    for configuration, group in _configuration_groups(error_table):
        plan = _resolve_plan(group, plan, n_bootstrap, random_state)
        aligned = plan.align(group)
        outcomes = aligned["outcome"].to_numpy(dtype=int)
        scores = aligned["predicted_probability"].to_numpy(dtype=float)
        labels = aligned[group_column].to_numpy()
        for cohort in pd.unique(aligned["held_out_cohort"]):
            in_cohort = aligned["held_out_cohort"].eq(cohort).to_numpy()
            members = in_cohort & np.isin(labels, [first_group, second_group])
            threshold = _cohort_threshold(aligned, in_cohort)
            in_first = labels[members] == first_group
            support = {
                f"n_{name}_{label}": int(
                    ((labels[members] == value) & (outcomes[members] == outcome)).sum()
                )
                for name, value in (("first", first_group), ("second", second_group))
                for label, outcome in (("cases", 1), ("controls", 0))
            }
            for error_rate in error_rates:
                summaries = _summarize_weighted_statistic(
                    partial(
                        _group_gap_components,
                        outcomes[members],
                        scores[members],
                        in_first,
                        threshold,
                        error_rate=error_rate,
                    ),
                    plan,
                    members,
                    confidence_level,
                    interval_method,
                )
                for component in GROUP_GAP_COMPONENTS:
                    rows.append(
                        {
                            **configuration,
                            "held_out_cohort": cohort,
                            "threshold": threshold,
                            "group_column": group_column,
                            "first_group": first_group,
                            "second_group": second_group,
                            "error_rate": error_rate,
                            "component": component,
                            **summaries[component],
                            **support,
                        }
                    )
    return pd.DataFrame(rows)


_PER_CONFIGURATION_COLUMNS = (
    "predicted_probability",
    "n_component_predictions",
    "component_probability_sd",
    "component_probability_min",
    "component_probability_max",
    "predicted_positive",
    "correct",
    "error_type",
    "margin",
    "on_boundary",
    "log_loss",
    "brier",
    "threshold_strategy",
    "threshold",
)


def classify_error_transitions(
    error_table: pd.DataFrame,
    comparison_column: str,
    reference_value: Any,
    candidate_value: Any,
) -> pd.DataFrame:
    """Pair two configurations on shared participants and label each transition.

    Rows are matched on participant and every configuration column except
    ``comparison_column`` and the threshold columns. Participants present in
    only one configuration are dropped. Each pair is ``correct_to_correct``,
    ``rescued`` (incorrect to correct), ``newly_harmed`` (correct to
    incorrect), or ``persistent_error``. ``operating_point`` is
    ``common_threshold`` when both sides used the same threshold and
    ``configuration_specific`` otherwise, in which case transitions mix model
    and threshold changes. Per-configuration columns carry ``_reference`` and
    ``_candidate`` suffixes; ``delta_*`` columns are candidate minus reference.

    Raises
    ------
    KeyError
        If a required column is absent.
    ValueError
        If either value is absent, the comparison is not a configuration
        column, or no participant is shared.
    """
    if comparison_column not in ANALYSIS_CONFIGURATION_COLUMNS:
        raise ValueError(
            f"comparison_column must be one of {ANALYSIS_CONFIGURATION_COLUMNS}, "
            f"got {comparison_column!r}."
        )
    _require_columns(error_table, ("participant_id", *_PER_CONFIGURATION_COLUMNS))
    sides = {}
    for label, value in (
        ("reference", reference_value),
        ("candidate", candidate_value),
    ):
        side = error_table.loc[error_table[comparison_column].eq(value)]
        if side.empty:
            raise ValueError(f"No rows with {comparison_column}={value!r}.")
        sides[label] = side

    match_columns = [
        "participant_id",
        *(
            column
            for column in ANALYSIS_CONFIGURATION_COLUMNS
            if column not in {comparison_column, "threshold_strategy", "threshold"}
        ),
    ]
    per_configuration = list(_PER_CONFIGURATION_COLUMNS)
    reference = sides["reference"].drop(columns=comparison_column)
    candidate = sides["candidate"][match_columns + per_configuration]
    pairs = reference.merge(
        candidate,
        on=match_columns,
        how="inner",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    if pairs.empty:
        raise ValueError(
            f"No participant is shared by {comparison_column}={reference_value!r} "
            f"and {candidate_value!r}."
        )

    was_correct = pairs["correct_reference"].to_numpy(dtype=bool)
    is_correct = pairs["correct_candidate"].to_numpy(dtype=bool)
    transition = np.select(
        [
            was_correct & is_correct,
            ~was_correct & is_correct,
            was_correct & ~is_correct,
        ],
        ["correct_to_correct", "rescued", "newly_harmed"],
        default="persistent_error",
    )
    same_threshold = (
        pairs["threshold_reference"].to_numpy()
        == pairs["threshold_candidate"].to_numpy()
    )
    return pairs.assign(
        comparison_column=comparison_column,
        reference_value=reference_value,
        candidate_value=candidate_value,
        contrast=f"{candidate_value} - {reference_value}",
        transition=transition,
        operating_point=np.where(
            same_threshold, "common_threshold", "configuration_specific"
        ),
        delta_error=(~is_correct).astype(int) - (~was_correct).astype(int),
        **{
            f"delta_{column}": pairs[f"{column}_candidate"]
            - pairs[f"{column}_reference"]
            for column in ("predicted_probability", "margin", "log_loss", "brier")
        },
    )


_TRANSITION_KEY = (
    "comparison_column",
    "reference_value",
    "candidate_value",
    "contrast",
)


def _transition_groups(
    transitions: pd.DataFrame,
) -> Iterable[tuple[dict[str, Any], pd.DataFrame]]:
    # Not grouped by operating_point: thresholds are chosen per held-out cohort,
    # so it can differ between cohorts of one contrast, which must stay whole to
    # match the shared bootstrap plan.
    keys = [
        *_TRANSITION_KEY,
        *(column for column in _CONFIGURATION_KEY if column in transitions.columns),
    ]
    for key, group in transitions.groupby(keys, dropna=False, sort=False):
        if group["participant_id"].duplicated().any():
            raise ValueError("Each contrast must have one row per participant.")
        yield dict(zip(keys, key, strict=True)), group


def summarize_error_transitions(
    transitions: pd.DataFrame,
    *,
    subgroup_dimensions: Sequence[str] = ERROR_ANALYSIS_SUBGROUP_DIMENSIONS,
    plan: ParticipantBootstrapPlan | None = None,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
) -> pd.DataFrame:
    """Count rescued and newly harmed participants and estimate the error-rate change.

    Within each contrast, held-out cohort, subgroup, and outcome class,
    ``delta_error_rate = (newly_harmed - rescued) / n``: the change in FNR
    among cases or in FPR among controls. Its interval, and that of the mean
    log-loss change, reuse one bootstrap draw for both configurations, so they
    are paired. ``operating_point`` is reported per held-out cohort, which
    has its own thresholds. Probability and margin changes are reported because an
    unchanged classification can hide a large change in probability.

    Raises
    ------
    KeyError
        If a required column is absent.
    ValueError
        If a subgroup dimension is unknown or a contrast repeats a participant.
    """
    dimensions = _validate_dimensions(subgroup_dimensions)
    _require_columns(
        transitions,
        (*_TRANSITION_KEY, "operating_point", "transition", "delta_error", "outcome"),
    )

    rows = []
    for contrast, group in _transition_groups(transitions):
        plan = _resolve_plan(group, plan, n_bootstrap, random_state)
        aligned = plan.align(group)
        outcomes = aligned["outcome"].to_numpy(dtype=int)
        transition = aligned["transition"].to_numpy()
        delta_error = aligned["delta_error"].to_numpy(dtype=float)
        delta_log_loss = aligned["delta_log_loss"].to_numpy(dtype=float)
        for cohort in pd.unique(aligned["held_out_cohort"]):
            in_cohort = aligned["held_out_cohort"].eq(cohort).to_numpy()
            operating_point = aligned.loc[in_cohort, "operating_point"].iloc[0]
            for dimension, subgroup, in_subgroup in _subgroups(aligned, dimensions):
                for outcome, rate_name in _ERROR_RATE_BY_OUTCOME.items():
                    mask = in_cohort & in_subgroup & (outcomes == outcome)
                    n = int(mask.sum())
                    if dimension != "overall" and n == 0:
                        continue
                    counts = {
                        name: int((transition[mask] == name).sum())
                        for name in TRANSITIONS
                    }
                    error_change = _masked_mean_summary(
                        delta_error, mask, plan, confidence_level, interval_method
                    )
                    loss_change = _masked_mean_summary(
                        delta_log_loss, mask, plan, confidence_level, interval_method
                    )
                    rows.append(
                        {
                            **{key: contrast[key] for key in _TRANSITION_KEY},
                            "operating_point": operating_point,
                            **contrast,
                            "held_out_cohort": cohort,
                            "subgroup_dimension": dimension,
                            "subgroup": subgroup,
                            "outcome_class": _OUTCOME_CLASS[outcome],
                            "error_rate": rate_name,
                            "n": n,
                            **counts,
                            **{
                                f"{name}_rate": counts[name] / n if n else np.nan
                                for name in TRANSITIONS
                            },
                            "delta_error_rate": error_change["estimate"],
                            "delta_error_rate_ci_low": error_change["ci_low"],
                            "delta_error_rate_ci_high": error_change["ci_high"],
                            "mean_delta_log_loss": loss_change["estimate"],
                            "mean_delta_log_loss_ci_low": loss_change["ci_low"],
                            "mean_delta_log_loss_ci_high": loss_change["ci_high"],
                            "mean_delta_probability": float(
                                aligned.loc[mask, "delta_predicted_probability"].mean()
                            )
                            if n
                            else np.nan,
                            "mean_delta_margin": float(
                                aligned.loc[mask, "delta_margin"].mean()
                            )
                            if n
                            else np.nan,
                            "n_valid_bootstrap": error_change["n_valid_bootstrap"],
                            "interval_method": error_change["interval_method"],
                            "support_flag": _class_support_flag(
                                n, MIN_CASES_FOR_SUPPORT
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def _fold_components(
    seed_result: Mapping[str, Any],
) -> list[tuple[Any, Any, np.ndarray]]:
    """Return ``(model, processor, stored held-out probabilities)`` per fold."""
    required = (
        "model",
        "processor",
        "X_test_out",
        "Z_test_out",
        "test_out_pred",
        "test_out_fold_id",
        "participant_id_test_out",
        "predictor_set",
    )
    missing = [field for field in required if field not in seed_result]
    if missing:
        raise KeyError(
            f"LOCO result is missing {missing}; re-run LOCO to retain the fitted "
            "fold components and held-out inputs."
        )
    models, processors = seed_result["model"], seed_result["processor"]
    fold_ids = np.asarray(seed_result["test_out_fold_id"])
    stored = np.asarray(seed_result["test_out_pred"])
    stored = stored[:, 1] if stored.ndim == 2 else stored
    participant_ids = np.asarray(seed_result["participant_id_test_out"])
    expected_ids = np.asarray(seed_result["X_test_out"].index)
    components = []
    for position, fold_id in enumerate(sorted(np.unique(fold_ids))):
        in_fold = fold_ids == fold_id
        if not np.array_equal(participant_ids[in_fold], expected_ids):
            raise ValueError("Held-out predictions are not in X_test_out row order.")
        components.append((models[position], processors[position], stored[in_fold]))
    if len(components) != len(models):
        raise ValueError(
            f"Expected {len(models)} folds of held-out predictions; got {len(components)}."
        )
    return components


def _stored_held_out_compositions(
    seed_result: Mapping[str, Any],
    compositions: pd.DataFrame,
    cohort: Any,
) -> pd.DataFrame:
    """Return a seed's stored held-out GPs after checking them against ``compositions``."""
    if "X_test_out" not in seed_result:
        raise KeyError(
            "LOCO result is missing X_test_out; re-run LOCO to retain held-out inputs."
        )
    stored = seed_result["X_test_out"]
    if list(stored.columns) != list(compositions.columns):
        raise ValueError(
            "Stored held-out GP columns differ from the supplied compositions."
        )
    missing = sorted(set(stored.index).difference(compositions.index), key=str)
    if missing:
        raise KeyError(f"No composition for held-out participants: {missing[:5]}.")
    if not np.allclose(
        stored.to_numpy(dtype=float),
        compositions.loc[stored.index].to_numpy(dtype=float),
    ):
        raise ValueError(
            f"Stored held-out GPs for {cohort!r} differ from the supplied compositions."
        )
    return stored


def _component_features(
    processor: Any,
    predictor_set: str,
    compositions: pd.DataFrame,
    covariates: np.ndarray,
) -> np.ndarray:
    # The scale-uncertain CLR reseeds its noise on every call, so the noise
    # depends only on the matrix shape: always transform the whole cohort at
    # once, never a stacked or partial matrix, or delta = 0 would not
    # reproduce the stored predictions.
    if predictor_set not in ("gp", "gp_demographic"):
        # Other predictor sets add features (e.g. an interaction standardized
        # with each fold's training statistics) that this replay cannot rebuild.
        raise ValueError(
            f"Perturbation replay does not support predictor_set {predictor_set!r}."
        )
    transformed = np.asarray(processor.transform(compositions), dtype=float)
    if predictor_set == "gp_demographic":
        return np.concatenate(
            [transformed, np.asarray(covariates, dtype=float)], axis=1
        )
    return transformed


# ---------------------------------------------------------------------------
# Confidently wrong predictions
# ---------------------------------------------------------------------------


def classify_prediction_confidence(
    errors: pd.DataFrame, *, confident_margin: float = 1.0
) -> pd.DataFrame:
    """Label each prediction as correct, a near error, or a confident error.

    An error is confident when it lies more than ``confident_margin`` logit
    units on the wrong side of its threshold (``margin < -confident_margin``).
    Confidence is relative to the operating threshold, not to 0.5: under a
    screening threshold, a false negative cannot have a very low probability
    without also lying far below the threshold.
    ``every_component_wrong`` marks an error that every fold and seed fit
    makes on its own (each component probability on the wrong side of the
    threshold); it is ``False`` for correct predictions.

    Raises
    ------
    KeyError
        If a required column is absent.
    ValueError
        If ``confident_margin`` is negative.
    """
    _require_columns(
        errors,
        (
            "correct",
            "margin",
            "error_type",
            "threshold",
            "component_probability_min",
            "component_probability_max",
        ),
    )
    if confident_margin < 0:
        raise ValueError("confident_margin must be non-negative.")
    correct = errors["correct"].to_numpy(dtype=bool)
    confident = ~correct & (errors["margin"].to_numpy(dtype=float) < -confident_margin)
    threshold = errors["threshold"].to_numpy(dtype=float)
    # A case is predicted only when p > t, so a component at t predicts a control.
    all_wrong = np.where(
        errors["error_type"].eq("FN").to_numpy(),
        errors["component_probability_max"].to_numpy(dtype=float) <= threshold,
        errors["component_probability_min"].to_numpy(dtype=float) > threshold,
    )
    return errors.assign(
        confidence_group=np.select(
            [correct, confident], ["correct", "confident_error"], default="near_error"
        ),
        every_component_wrong=~correct & all_wrong,
    )


def summarize_confident_errors(
    errors: pd.DataFrame, *, confident_margin: float = 1.0
) -> pd.DataFrame:
    """Count confident errors per configuration, held-out cohort, and outcome class.

    Returns
    -------
    pandas.DataFrame
        ``n``, ``n_errors``, ``n_confident`` and their share of the errors,
        the largest distance of an error from the threshold (logit units),
        the most extreme erroneous probability (lowest for missed cases,
        highest for false positives), and the share of confident and of near
        errors that every component fit makes.
    """
    labeled = classify_prediction_confidence(errors, confident_margin=confident_margin)
    rows = []
    keys = [*_CONFIGURATION_KEY, "held_out_cohort", "outcome_class"]
    for key, group in labeled.groupby(keys, dropna=False, sort=False):
        wrong = group.loc[~group["correct"]]
        confident = wrong["confidence_group"].eq("confident_error")
        probabilities = wrong["predicted_probability"]
        is_case = group["outcome_class"].iloc[0] == _OUTCOME_CLASS[1]
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n": len(group),
                "n_errors": len(wrong),
                "n_confident": int(confident.sum()),
                "confident_share_of_errors": confident.mean() if len(wrong) else np.nan,
                "largest_error_margin": float(-wrong["margin"].min())
                if len(wrong)
                else np.nan,
                "most_extreme_error_probability": (
                    (probabilities.min() if is_case else probabilities.max())
                    if len(wrong)
                    else np.nan
                ),
                "every_component_wrong_confident": (
                    wrong.loc[confident, "every_component_wrong"].mean()
                    if confident.any()
                    else np.nan
                ),
                "every_component_wrong_near": (
                    wrong.loc[~confident, "every_component_wrong"].mean()
                    if (~confident).any()
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _poisson_binomial_pmf(probabilities: np.ndarray) -> np.ndarray:
    pmf = np.ones(1)
    for probability in probabilities:
        pmf = np.convolve(pmf, [1 - probability, probability])
    return pmf


def _central_count_range(probabilities: np.ndarray, alpha: float) -> tuple[int, int]:
    cdf = np.cumsum(_poisson_binomial_pmf(probabilities))
    low, high = np.searchsorted(cdf, [alpha / 2, 1 - alpha / 2])
    return int(low), int(min(high, probabilities.size))


def expected_confident_errors(
    errors: pd.DataFrame, *, confident_margin: float = 1.0, alpha: float = 0.05
) -> pd.DataFrame:
    """Compare confident-error counts with the counts calibrated probabilities imply.

    A confident false positive is a control scored more than
    ``confident_margin`` logit units above its threshold. If the predicted
    probabilities were calibrated, the number of controls among all
    participants scored there would follow a Poisson-binomial distribution
    with mean ``sum(1 - p)``; likewise ``sum(p)`` cases among participants
    scored more than ``confident_margin`` below the threshold. Observed counts
    outside the central range therefore indicate miscalibration in that score
    range. The distribution treats the fitted probabilities as fixed.

    Parameters
    ----------
    errors
        Participant error table from :func:`build_participant_error_table`.
    confident_margin
        Distance from the threshold in logit units, as in
        :func:`classify_prediction_confidence`.
    alpha
        One minus the coverage of the reported count range.

    Returns
    -------
    pandas.DataFrame
        One row per configuration, held-out cohort, and error type (FP, FN):
        the threshold and the probability cutoff the margin corresponds to
        (NaN when thresholds differ within the cohort), the number of
        participants beyond the cutoff, the observed confident errors among
        them, their expected number, and the central ``1 - alpha`` range.

    Raises
    ------
    KeyError
        If a required column is absent.
    ValueError
        If ``confident_margin`` is negative or ``alpha`` is not in (0, 1).
    """
    _require_columns(
        errors,
        (
            *_CONFIGURATION_KEY,
            "held_out_cohort",
            "outcome",
            "predicted_probability",
            "threshold",
            "margin",
        ),
    )
    if confident_margin < 0:
        raise ValueError(
            f"confident_margin must be non-negative; got {confident_margin}."
        )
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}.")
    rows = []
    keys = [*_CONFIGURATION_KEY, "held_out_cohort"]
    for key, group in errors.groupby(keys, dropna=False, sort=False):
        outcomes = group["outcome"].to_numpy()
        probabilities = group["predicted_probability"].to_numpy(dtype=float)
        # Signed logit distance above the threshold, undoing the outcome orientation.
        distance = np.where(outcomes == 1, 1.0, -1.0) * group["margin"].to_numpy(
            dtype=float
        )
        thresholds = group["threshold"].unique()
        threshold = float(thresholds[0]) if thresholds.size == 1 else np.nan
        for error_type, direction in (("FP", 1.0), ("FN", -1.0)):
            in_range = direction * distance > confident_margin
            # Beyond the cutoff, every control above the threshold is a false
            # positive (probability 1 - p) and every case below it a false negative (p).
            if error_type == "FP":
                error_probabilities = 1 - probabilities[in_range]
                wrong = outcomes[in_range] == 0
            else:
                error_probabilities = probabilities[in_range]
                wrong = outcomes[in_range] == 1
            low, high = _central_count_range(error_probabilities, alpha)
            rows.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    "error_type": error_type,
                    "threshold": threshold,
                    "probability_cutoff": float(
                        expit(
                            _logit(np.array([threshold]))[0]
                            + direction * confident_margin
                        )
                    ),
                    "n_beyond_cutoff": int(in_range.sum()),
                    "n_confident": int(wrong.sum()),
                    "expected_confident": float(error_probabilities.sum()),
                    "range_low": low,
                    "range_high": high,
                }
            )
    return pd.DataFrame(rows)
