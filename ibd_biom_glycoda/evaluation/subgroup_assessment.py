"""Participant-level subgroup performance and disparity assessment."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ibd_biom_glycoda.evaluation.bootstrap_scoring import (
    COVARIATE_ADJUSTED_METRICS,
    DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
    LIKELIHOOD_RATIO_METRICS,
    OUTCOME_CONDITIONED_METRICS,
    REPLICATE_ONLY_METRICS,
    RESIDUAL_COVARIATE_METRICS,
    BootstrapScores,
    score_bootstrap_sample,
    summarize_bootstrap_replicates,
    validate_interval_settings,
)
from ibd_biom_glycoda.evaluation.metrics import (
    ALL_METRIC_NAMES,
    case_fraction,
    compute_support,
    metric_distance_from_ideal,
    support_flag,
)
from ibd_biom_glycoda.evaluation.participant_predictions import (
    ANALYSIS_CONFIGURATION_COLUMNS,
    BOOTSTRAP_STRATUM_COLUMNS,
    PARTICIPANT_BOOTSTRAP_METHOD,
    PARTICIPANT_CONFIGURATION_COLUMNS,
    ParticipantBootstrapPlan,
    _validate_component_frame,
    create_participant_bootstrap_plan,
    participant_bootstrap_strata,
)

__all__ = [
    "BOOTSTRAP_STANDARD_ERROR_METHOD",
    "COMPARABLE_CONFIGURATION_COLUMNS",
    "COVARIATE_ADJUSTMENT_AGE_EDGES",
    "DEFAULT_SUBGROUP_METRICS",
    "ENSEMBLE_MATCHED_GAP_DEFINITION",
    "OUTCOME_CONDITIONED_METRICS",
    "PARTICIPANT_BOOTSTRAP_METHOD",
    "SUBGROUP_DIMENSIONS",
    "covariate_adjustment_strata",
    "evaluate_configuration_comparisons",
    "evaluate_generalization_gaps",
    "evaluate_subgroup_gap_changes",
    "evaluate_subgroup_uncertainty",
    "residual_calibration_covariates",
]


BOOTSTRAP_STANDARD_ERROR_METHOD = "bootstrap_replicate_sd"
DEFAULT_SUBGROUP_METRICS = (
    "AUROC",
    "AUPRC",
    "LogLoss",
    "Brier",
    "CalibrationIntercept",
    "CalibrationSlope",
    "Sensitivity",
    "Specificity",
    "FPR",
    "FNR",
    "Precision",
    "NPV",
    *LIKELIHOOD_RATIO_METRICS,
    *OUTCOME_CONDITIONED_METRICS,
)
SUBGROUP_DIMENSIONS = ("cohort", "age", "sex", "age_sex")
COMPARABLE_CONFIGURATION_COLUMNS = (
    "pipeline",
    "predictor_set",
    "weight_strategy",
    "training_objective",
    "selection_strategy",
    "deployment_mode",
)
_MISSING_GROUP = "<MISSING>"
ENSEMBLE_MATCHED_GAP_DEFINITION = "mean_metric_over_fold_model_seed_ensembles"


@dataclass(frozen=True)
class _GroupBootstrapScores:
    scores: BootstrapScores
    support: dict[str, int]
    mask: np.ndarray


def _plan_for(
    predictions: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
) -> ParticipantBootstrapPlan:
    return create_participant_bootstrap_plan(
        predictions["participant_id"],
        participant_bootstrap_strata(predictions),
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )


COVARIATE_ADJUSTMENT_AGE_EDGES = (30, 40, 50, 60)
"""Pre-specified 10-year age bands (<30, 30-39, 40-49, 50-59, >=60) for the
covariate-adjusted AUROC. The edge at 40 keeps the reported age groups intact
up to how each labels age exactly 40."""


def covariate_adjustment_strata(predictions: pd.DataFrame) -> np.ndarray:
    """Return one age-band-by-sex stratum code per row for covariate adjustment.

    Codes only need to be equal within one call, so they are not stable across
    tables. A row with missing age or sex gets ``-1`` and cannot be matched.

    Raises
    ------
    KeyError
        If ``age`` or ``sex`` is absent.
    """
    _require_columns(predictions, ("age", "sex"))
    age = pd.to_numeric(predictions["age"], errors="coerce").to_numpy(dtype=float)
    sex = predictions["sex"].astype(object)
    missing = np.isnan(age) | sex.isna().to_numpy()
    bands = np.digitize(np.nan_to_num(age), COVARIATE_ADJUSTMENT_AGE_EDGES)
    sex_codes, sex_levels = pd.factorize(sex.where(~missing), sort=True)
    codes = bands * max(len(sex_levels), 1) + sex_codes
    return np.where(missing, -1, codes).astype(int)


RESIDUAL_AGE_CENTER = 40.0
"""Fixed center for age in the residual calibration model; a fixed value keeps
the covariate identical in every bootstrap and jackknife sample."""
FEMALE_LABEL = "F"
MALE_LABEL = "M"


def residual_calibration_covariates(predictions: pd.DataFrame) -> np.ndarray:
    """Return (age in decades from 40, female indicator) per row.

    Rows with missing age, or a sex other than ``"F"`` or ``"M"``, are NaN and
    are left out of the residual calibration metrics.

    Raises
    ------
    KeyError
        If ``age`` or ``sex`` is absent.
    """
    _require_columns(predictions, ("age", "sex"))
    age = pd.to_numeric(predictions["age"], errors="coerce").to_numpy(dtype=float)
    female = (
        predictions["sex"]
        .map({FEMALE_LABEL: 1.0, MALE_LABEL: 0.0})
        .to_numpy(dtype=float)
    )
    return np.column_stack([(age - RESIDUAL_AGE_CENTER) / 10.0, female])


def _covariate_inputs(
    predictions: pd.DataFrame, metrics: Sequence[str]
) -> dict[str, np.ndarray]:
    """Covariate arrays the requested metrics need, keyed by scorer argument."""
    inputs = {}
    if set(metrics).intersection(COVARIATE_ADJUSTED_METRICS):
        inputs["covariate_strata"] = covariate_adjustment_strata(predictions)
    if set(metrics).intersection(RESIDUAL_COVARIATE_METRICS):
        inputs["residual_covariates"] = residual_calibration_covariates(predictions)
    return inputs


def _select_inputs(
    inputs: dict[str, np.ndarray], selected: np.ndarray
) -> dict[str, np.ndarray]:
    return {name: values[selected] for name, values in inputs.items()}


def _subgroup_jackknife(
    plan: ParticipantBootstrapPlan,
    values: np.ndarray,
    estimate: float,
    selected: np.ndarray,
) -> list[np.ndarray]:
    return plan.split_by_stratum(plan.pad_jackknife(values, estimate, selected))


@dataclass(frozen=True)
class _SubgroupBootstrapEvaluation:
    table: pd.DataFrame
    scores: dict[tuple[str, Any], _GroupBootstrapScores]
    plan: ParticipantBootstrapPlan
    provenance: dict[str, Any]


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"Missing required columns: {missing}.")


def _validate_metrics(metrics: Sequence[str]) -> tuple[str, ...]:
    if isinstance(metrics, str):
        raise TypeError("metrics must be a sequence of metric names, not one string.")
    metrics = tuple(metrics)
    if not metrics:
        raise ValueError("At least one subgroup metric is required.")
    known = set(ALL_METRIC_NAMES) | set(REPLICATE_ONLY_METRICS)
    unknown = sorted(set(metrics).difference(known))
    if unknown:
        raise KeyError(f"Unknown metrics: {unknown}.")
    return metrics


def _subgroup_labels(
    predictions: pd.DataFrame,
    dimension: str,
) -> pd.Series:
    if dimension == "cohort":
        values = predictions["held_out_cohort"]
    elif dimension == "age":
        values = predictions["age_group"]
    elif dimension == "sex":
        values = predictions["sex"]
    elif dimension == "age_sex":
        missing = predictions[["age_group", "sex"]].isna().any(axis=1)
        values = (
            predictions["age_group"].astype(str)
            + " | "
            + predictions["sex"].astype(str)
        )
        values = values.mask(missing, _MISSING_GROUP)
    else:
        raise KeyError(
            f"Unknown subgroup dimension {dimension!r}; choose from {SUBGROUP_DIMENSIONS}."
        )
    return values.astype(object).where(values.notna(), _MISSING_GROUP)


def _validate_prediction_table(predictions: pd.DataFrame) -> None:
    _require_columns(
        predictions,
        (*PARTICIPANT_CONFIGURATION_COLUMNS, "predicted_probability"),
    )
    if predictions.empty:
        raise ValueError("The participant prediction table is empty.")
    identity = [*ANALYSIS_CONFIGURATION_COLUMNS, "participant_id"]
    if predictions.duplicated(identity).any():
        raise ValueError("Expected one prediction per participant and configuration.")
    if predictions["participant_id"].isna().any():
        raise ValueError("participant_id must not contain missing values.")
    if not np.isin(predictions["outcome"], (0, 1)).all():
        raise ValueError("Subgroup assessment requires outcomes encoded as 0 and 1.")
    probabilities = predictions["predicted_probability"].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Predicted probabilities must be finite and lie in [0, 1].")
    thresholds = predictions["threshold"].to_numpy(dtype=float)
    if not np.isfinite(thresholds).all() or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("Thresholds must be finite and lie in [0, 1].")


def _validate_single_configuration(predictions: pd.DataFrame) -> None:
    varying = [
        column
        for column in ANALYSIS_CONFIGURATION_COLUMNS
        if predictions[column].nunique(dropna=False) != 1
    ]
    if varying:
        raise ValueError(
            "A subgroup gap requires one analysis configuration; "
            f"filter columns {varying} before comparison."
        )


def _validate_uncertainty_settings(
    n_bootstrap: int,
    confidence_level: float,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> None:
    validate_interval_settings(interval_method, min_valid_bootstrap_fraction)
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")
    if not 0 < confidence_level < 1:
        raise ValueError(
            "confidence_level must lie strictly between 0 and 1, "
            f"got {confidence_level}."
        )


def evaluate_subgroup_uncertainty(
    predictions: pd.DataFrame,
    metrics: Sequence[str] = DEFAULT_SUBGROUP_METRICS,
    subgroup_dimensions: Sequence[str] = SUBGROUP_DIMENSIONS,
    *,
    include_overall: bool = True,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> pd.DataFrame:
    """Return subgroup estimates and stratified participant-bootstrap intervals.

    One bootstrap plan is shared by every metric and subgroup within an
    analysis configuration. Cases and controls are resampled separately within
    each source cohort, so the overall numbers of cases and controls are fixed
    while subgroup size and subgroup prevalence still change in each replicate.
    Intervals are BCa
    by default, with one jackknife sample per resampling stratum; see
    :func:`summarize_bootstrap_replicates` for validity rules.

    Raises
    ------
    KeyError
        If required columns, metrics, or subgroup dimensions are unknown.
    ValueError
        If prediction identities or uncertainty settings are invalid.
    """
    _validate_prediction_table(predictions)
    tables = [
        _evaluate_subgroup_uncertainty_with_replicates(
            configuration,
            metrics=metrics,
            subgroup_dimensions=subgroup_dimensions,
            include_overall=include_overall,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            confidence_level=confidence_level,
            interval_method=interval_method,
            min_valid_bootstrap_fraction=min_valid_bootstrap_fraction,
        ).table
        for _, configuration in predictions.groupby(
            list(ANALYSIS_CONFIGURATION_COLUMNS), dropna=False, sort=False
        )
    ]
    return pd.concat(tables, ignore_index=True)


def _evaluate_subgroup_uncertainty_with_replicates(
    predictions: pd.DataFrame,
    metrics: Sequence[str] = DEFAULT_SUBGROUP_METRICS,
    subgroup_dimensions: Sequence[str] = SUBGROUP_DIMENSIONS,
    *,
    include_overall: bool = True,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> _SubgroupBootstrapEvaluation:
    _validate_prediction_table(predictions)
    _validate_single_configuration(predictions)
    metrics = _validate_metrics(metrics)
    if isinstance(subgroup_dimensions, str):
        raise TypeError(
            "subgroup_dimensions must be a sequence of names, not one string."
        )
    dimensions = tuple(subgroup_dimensions)
    unknown = sorted(set(dimensions).difference(SUBGROUP_DIMENSIONS))
    if unknown:
        raise KeyError(f"Unknown subgroup dimensions: {unknown}.")
    if not dimensions and not include_overall:
        raise ValueError(
            "Request at least one subgroup dimension or include_overall=True."
        )
    _validate_uncertainty_settings(
        n_bootstrap, confidence_level, interval_method, min_valid_bootstrap_fraction
    )

    keys = tuple(
        predictions[column].iloc[0] for column in ANALYSIS_CONFIGURATION_COLUMNS
    )
    provenance = dict(zip(ANALYSIS_CONFIGURATION_COLUMNS, keys, strict=True))
    plan = _plan_for(predictions, n_bootstrap, random_state)
    configuration = plan.align(predictions)
    dimension_labels = {
        dimension: _subgroup_labels(configuration, dimension)
        for dimension in dimensions
    }
    if include_overall:
        dimension_labels = {
            "overall": pd.Series("All", index=configuration.index),
            **dimension_labels,
        }
    outcomes = configuration["outcome"].to_numpy(dtype=int)
    probabilities = configuration["predicted_probability"].to_numpy(dtype=float)
    threshold = float(provenance["threshold"])
    covariate_inputs = _covariate_inputs(configuration, metrics)

    rows: list[dict[str, Any]] = []
    scores: dict[tuple[str, Any], _GroupBootstrapScores] = {}
    scores_by_mask: dict[bytes, _GroupBootstrapScores] = {}
    for dimension, label_series in dimension_labels.items():
        labels = label_series.to_numpy()
        for subgroup in pd.unique(labels):
            observed = labels == subgroup
            mask_key = observed.tobytes()
            group_scores = scores_by_mask.get(mask_key)
            if group_scores is None:
                group_scores = _GroupBootstrapScores(
                    scores=score_bootstrap_sample(
                        outcomes[observed],
                        probabilities[observed],
                        plan.counts[:, observed],
                        metrics,
                        threshold,
                        **_select_inputs(covariate_inputs, observed),
                    ),
                    support=compute_support(outcomes[observed]),
                    mask=observed,
                )
                scores_by_mask[mask_key] = group_scores
            scores[(dimension, subgroup)] = group_scores

            group = group_scores.scores
            for metric in metrics:
                estimate = group.estimates[metric]
                rows.append(
                    {
                        **provenance,
                        "subgroup_dimension": dimension,
                        "subgroup": subgroup,
                        "metric": metric,
                        "estimate": estimate,
                        **summarize_bootstrap_replicates(
                            group.replicates[metric],
                            estimate,
                            jackknife=_subgroup_jackknife(
                                plan, group.jackknife[metric], estimate, observed
                            ),
                            confidence_level=confidence_level,
                            interval_method=interval_method,
                            min_valid_bootstrap_fraction=min_valid_bootstrap_fraction,
                        ),
                        **group_scores.support,
                        "case_fraction": float(case_fraction(group_scores.support)),
                        "support_flag": support_flag(group_scores.support),
                        "estimable": bool(np.isfinite(estimate)),
                        "n_bootstrap": plan.n_bootstrap,
                        "confidence_level": confidence_level,
                        "bootstrap_random_state": plan.random_state,
                        "bootstrap_method": PARTICIPANT_BOOTSTRAP_METHOD,
                        "bootstrap_standard_error_method": (
                            BOOTSTRAP_STANDARD_ERROR_METHOD
                        ),
                        "bootstrap_plan_fingerprint": plan.fingerprint,
                    }
                )
    return _SubgroupBootstrapEvaluation(
        table=pd.DataFrame(rows),
        scores=scores,
        plan=plan,
        provenance=provenance,
    )


def _average_member_scores(per_member: list[BootstrapScores]) -> BootstrapScores:
    def mean(field: str) -> dict[str, Any]:
        first = getattr(per_member[0], field)
        return {
            metric: np.mean(
                [getattr(member, field)[metric] for member in per_member], axis=0
            )
            for metric in first
        }

    estimates = {metric: float(value) for metric, value in mean("estimates").items()}
    return BootstrapScores(
        estimates=estimates,
        replicates=mean("replicates"),
        jackknife=mean("jackknife"),
    )


@dataclass(frozen=True)
class _SplitEnsembles:
    participants: pd.DataFrame
    member_probabilities: np.ndarray
    seeds: frozenset[Any]
    plan: ParticipantBootstrapPlan


def _matched_split_ensembles(
    components: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
) -> _SplitEnsembles:
    """Build one seed ensemble per fold model that scored each participant.

    Within a seed, an out-of-fold participant is scored by one fold model and
    a held-out participant by every fold model. Ranking a participant's
    components by fold within each seed and averaging rank ``k`` over seeds
    gives ensembles of the same size, one seed per member, in both splits.
    """
    per_seed = components.groupby(["participant_id", "seed"], sort=False).size()
    if per_seed.nunique() != 1:
        raise ValueError(
            "Every participant must be scored by the same number of fold models "
            f"in every seed; got {sorted(per_seed.unique().tolist())}."
        )
    seed_sets = components.groupby("participant_id", sort=False)["seed"].agg(frozenset)
    if seed_sets.nunique() != 1:
        raise ValueError(
            "Every participant in a split must be scored in the same seeds."
        )

    member = (
        components.groupby(["participant_id", "seed"], sort=False)["fold_id"]
        .rank(method="first")
        .astype(int)
    )
    member_means = (
        components.assign(_member=member)
        .groupby(["participant_id", "_member"], sort=False)["predicted_probability"]
        .mean()
        .unstack("_member")
        .sort_index(axis=1)
    )
    participants = components.drop_duplicates("participant_id").loc[
        :, list(PARTICIPANT_CONFIGURATION_COLUMNS)
    ]
    plan = _plan_for(participants, n_bootstrap, random_state)
    return _SplitEnsembles(
        participants=plan.align(participants),
        member_probabilities=member_means.loc[list(plan.participant_ids)]
        .to_numpy(dtype=float)
        .T,
        seeds=seed_sets.iloc[0],
        plan=plan,
    )


def _member_mean_scores(
    ensembles: _SplitEnsembles,
    selected: np.ndarray,
    metrics: Sequence[str],
    threshold: float,
) -> BootstrapScores:
    outcomes = ensembles.participants["outcome"].to_numpy(dtype=int)[selected]
    counts = ensembles.plan.counts[:, selected]
    return _average_member_scores(
        [
            score_bootstrap_sample(
                outcomes, member[selected], counts, metrics, threshold
            )
            for member in ensembles.member_probabilities
        ]
    )


def _distance_gap(
    metric: str,
    reference: float | np.ndarray,
    comparison: float | np.ndarray,
) -> np.ndarray:
    distance = np.vectorize(
        lambda value: metric_distance_from_ideal(metric, value), otypes=[float]
    )
    return distance(comparison) - distance(reference)


def evaluate_generalization_gaps(
    components: pd.DataFrame,
    metrics: Sequence[str] = ("AUROC", "LogLoss"),
    subgroup_dimensions: Sequence[str] = ("age_sex",),
    *,
    reference_split: str = "test_in",
    comparison_split: str = "test_out",
    include_overall: bool = True,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> pd.DataFrame:
    """Compare equally sized seed ensembles across two disjoint splits.

    ``components`` are fold- and seed-level predictions, not participant
    ensembles. Out-of-fold (``test_in``) participants are scored by one fold
    model per seed and held-out (``test_out``) participants by every fold
    model, so averaging all components would pit a ``K``-times larger ensemble
    against the out-of-fold one and understate deterioration. Each split is
    instead summarized as the mean metric over its seed ensembles, one per
    scoring fold model, so both sides average the same number of models.

    Positive gaps indicate deterioration from ``reference_split`` to
    ``comparison_split``. Each split is resampled independently, within
    source cohort and outcome, and a split's replicates are shared by all of
    its fold ensembles. For ``test_in`` this keeps the pooled training
    cohorts' mix fixed, as it is by design.
    Comparison estimates therefore differ from the full-ensemble estimates in
    the subgroup performance table, which describe the deployed ensemble.

    Raises
    ------
    KeyError
        If required columns, metrics, splits, or subgroup dimensions are unknown.
    ValueError
        If components are invalid, the two splits cannot be matched on
        ensemble size, or uncertainty settings are invalid.
    """
    _validate_component_frame(components)
    metrics = _validate_metrics(metrics)
    if isinstance(subgroup_dimensions, str):
        raise TypeError(
            "subgroup_dimensions must be a sequence of names, not one string."
        )
    dimensions = tuple(subgroup_dimensions)
    unknown = sorted(set(dimensions).difference(SUBGROUP_DIMENSIONS))
    if unknown:
        raise KeyError(f"Unknown subgroup dimensions: {unknown}.")
    if not dimensions and not include_overall:
        raise ValueError("Request a subgroup dimension or include_overall=True.")
    if reference_split == comparison_split:
        raise ValueError("reference_split and comparison_split must be different.")
    missing_splits = {reference_split, comparison_split}.difference(
        set(components["split"])
    )
    if missing_splits:
        raise KeyError(f"Components lack required splits: {sorted(missing_splits)}.")
    _validate_uncertainty_settings(
        n_bootstrap, confidence_level, interval_method, min_valid_bootstrap_fraction
    )

    split_random_states = np.random.default_rng(random_state).integers(
        0, np.iinfo(np.int32).max, size=2
    )
    configuration_columns = [
        column for column in ANALYSIS_CONFIGURATION_COLUMNS if column != "split"
    ]
    rows: list[dict[str, Any]] = []
    for keys, configuration in components.groupby(
        configuration_columns, dropna=False, sort=False
    ):
        provenance = dict(zip(configuration_columns, keys, strict=True))
        split_components = [
            configuration.loc[configuration["split"].eq(split)]
            for split in (reference_split, comparison_split)
        ]
        if any(frame.empty for frame in split_components):
            raise ValueError(
                "Every analysis configuration must contain both generalization "
                f"splits; missing one for {provenance}."
            )
        reference, comparison = (
            _matched_split_ensembles(frame, n_bootstrap, int(state))
            for frame, state in zip(split_components, split_random_states, strict=True)
        )
        if reference.seeds != comparison.seeds:
            raise ValueError(
                "Generalization splits must be ensembled over the same seeds; got "
                f"{sorted(reference.seeds)} and {sorted(comparison.seeds)}."
            )
        threshold = float(provenance["threshold"])

        dimension_labels = {
            dimension: (
                _subgroup_labels(reference.participants, dimension).to_numpy(),
                _subgroup_labels(comparison.participants, dimension).to_numpy(),
            )
            for dimension in dimensions
        }
        if include_overall:
            dimension_labels = {
                "overall": (
                    np.full(len(reference.participants), "All", dtype=object),
                    np.full(len(comparison.participants), "All", dtype=object),
                ),
                **dimension_labels,
            }

        for dimension, (
            reference_labels,
            comparison_labels,
        ) in dimension_labels.items():
            subgroups = sorted(set(reference_labels).union(comparison_labels), key=str)
            for subgroup in subgroups:
                selected = {
                    "reference": (reference, reference_labels == subgroup),
                    "comparison": (comparison, comparison_labels == subgroup),
                }
                support = {
                    side: compute_support(
                        ensembles.participants["outcome"].to_numpy(dtype=int)[mask]
                    )
                    for side, (ensembles, mask) in selected.items()
                }
                scores = {
                    side: _member_mean_scores(ensembles, mask, metrics, threshold)
                    for side, (ensembles, mask) in selected.items()
                }
                estimates = {side: score.estimates for side, score in scores.items()}
                for metric in metrics:
                    reference_scores = scores["reference"]
                    comparison_scores = scores["comparison"]
                    gap = float(
                        _distance_gap(
                            metric,
                            reference_scores.estimates[metric],
                            comparison_scores.estimates[metric],
                        )
                    )
                    # The splits are resampled independently, and so is every
                    # stratum within a split: each is its own jackknife sample.
                    reference_padded, comparison_padded = (
                        ensembles.plan.pad_jackknife(
                            scores[side].jackknife[metric],
                            scores[side].estimates[metric],
                            mask,
                        )
                        for side, (ensembles, mask) in selected.items()
                    )
                    interval = summarize_bootstrap_replicates(
                        _distance_gap(
                            metric,
                            reference_scores.replicates[metric],
                            comparison_scores.replicates[metric],
                        ),
                        gap,
                        jackknife=[
                            *reference.plan.split_by_stratum(
                                _distance_gap(
                                    metric,
                                    reference_padded,
                                    comparison_scores.estimates[metric],
                                )
                            ),
                            *comparison.plan.split_by_stratum(
                                _distance_gap(
                                    metric,
                                    reference_scores.estimates[metric],
                                    comparison_padded,
                                )
                            ),
                        ],
                        confidence_level=confidence_level,
                        interval_method=interval_method,
                        min_valid_bootstrap_fraction=min_valid_bootstrap_fraction,
                    )
                    rows.append(
                        {
                            **provenance,
                            "reference_split": reference_split,
                            "comparison_split": comparison_split,
                            "subgroup_dimension": dimension,
                            "subgroup": subgroup,
                            "metric": metric,
                            "reference_estimate": estimates["reference"][metric],
                            "comparison_estimate": estimates["comparison"][metric],
                            "generalization_gap": gap,
                            **interval,
                            **{
                                f"{side}_{key}": value
                                for side, side_support in support.items()
                                for key, value in side_support.items()
                            },
                            **{
                                f"{side}_case_fraction": float(
                                    case_fraction(side_support)
                                )
                                for side, side_support in support.items()
                            },
                            **{
                                f"{side}_support_flag": support_flag(side_support)
                                for side, side_support in support.items()
                            },
                            "n_seeds_per_ensemble": len(reference.seeds),
                            "reference_ensemble_members": len(
                                reference.member_probabilities
                            ),
                            "comparison_ensemble_members": len(
                                comparison.member_probabilities
                            ),
                            "ensemble_definition": ENSEMBLE_MATCHED_GAP_DEFINITION,
                            "n_bootstrap": n_bootstrap,
                            "confidence_level": confidence_level,
                            "bootstrap_random_state": random_state,
                            "bootstrap_method": (
                                f"independent_{PARTICIPANT_BOOTSTRAP_METHOD}"
                            ),
                            "reference_bootstrap_plan_fingerprint": (
                                reference.plan.fingerprint
                            ),
                            "comparison_bootstrap_plan_fingerprint": (
                                comparison.plan.fingerprint
                            ),
                            "gap_definition": (
                                "comparison_distance_from_ideal_minus_reference"
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def _single_threshold(configuration: pd.DataFrame) -> float:
    thresholds = pd.unique(configuration["threshold"])
    if len(thresholds) != 1:
        raise ValueError(
            f"A configuration must have one threshold; got {sorted(thresholds)}."
        )
    return float(thresholds[0])


def _paired_configuration_frame(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "participant_id",
        *BOOTSTRAP_STRATUM_COLUMNS,
        "age",
        "sex",
        "predicted_probability",
    ]
    paired = candidate.loc[:, columns].merge(
        reference.loc[:, columns],
        on="participant_id",
        how="inner",
        suffixes=("_candidate", "_reference"),
        validate="one_to_one",
    )
    if paired.empty:
        raise ValueError("Configuration comparison has no shared participants.")
    if not np.array_equal(paired["outcome_candidate"], paired["outcome_reference"]):
        raise ValueError("Shared participants have conflicting outcomes.")
    if not paired["source_cohort_candidate"].equals(paired["source_cohort_reference"]):
        raise ValueError("Shared participants have conflicting source cohorts.")
    for column in ("age", "sex"):
        if not paired[f"{column}_candidate"].equals(paired[f"{column}_reference"]):
            raise ValueError(f"Shared participants have conflicting {column}.")
    return paired.rename(
        columns={
            f"{column}_candidate": column
            for column in (*BOOTSTRAP_STRATUM_COLUMNS, "age", "sex")
        }
    )


def evaluate_configuration_comparisons(
    predictions: pd.DataFrame,
    *,
    comparison_column: str,
    reference_value: Any,
    metrics: Sequence[str] = DEFAULT_SUBGROUP_METRICS,
    candidate_values: Sequence[Any] | None = None,
    skip_missing_reference: bool = False,
    subgroup_dimensions: Sequence[str] = (),
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> pd.DataFrame:
    """Compare configurations as ``candidate - reference`` on shared participants.

    All metrics for a candidate/reference pair use the same participant
    intersection and bootstrap plan. Diagnostic comparison and held-out cohort are never
    comparison columns because mixing either would change the scientific task.
    Pairs share their ``threshold_strategy`` but each side is scored at its
    own threshold; ``operating_point`` is ``configuration_specific`` when the
    two thresholds differ, so threshold metrics then compare operating
    procedures rather than models at one cut-off.

    Requested subgroups additionally receive paired absolute performance
    changes. Their resamples retain the full cohort's outcome-stratified
    draws and padded jackknife, allowing subgroup sizes to vary. Signed
    changes in calibration coefficients do not alone measure improvement.

    A configuration with candidates but no reference raises, unless
    ``skip_missing_reference`` is set for a deliberately uncrossed grid (for
    example, a weighting strategy fitted for only one predictor set).

    Raises
    ------
    KeyError
        If required columns, metrics, or ``comparison_column`` are unknown.
    ValueError
        If prediction identities, reference configurations, participant
        outcomes, or uncertainty settings are invalid.
    """
    _validate_prediction_table(predictions)
    metrics = _validate_metrics(metrics)
    if isinstance(subgroup_dimensions, str):
        raise TypeError("subgroup_dimensions must be a sequence, not a string.")
    dimensions = tuple(subgroup_dimensions)
    if len(dimensions) != len(set(dimensions)) or set(dimensions).difference(
        SUBGROUP_DIMENSIONS
    ):
        raise ValueError(f"Invalid comparison subgroup dimensions: {dimensions}.")
    if comparison_column not in COMPARABLE_CONFIGURATION_COLUMNS:
        raise KeyError(
            f"comparison_column must be one of {COMPARABLE_CONFIGURATION_COLUMNS}; "
            f"got {comparison_column!r}."
        )
    if predictions[comparison_column].isna().any():
        raise ValueError(f"{comparison_column} must not contain missing values.")
    _validate_uncertainty_settings(
        n_bootstrap, confidence_level, interval_method, min_valid_bootstrap_fraction
    )
    if candidate_values is None:
        requested_candidates = None
    elif isinstance(candidate_values, str):
        requested_candidates = (candidate_values,)
    else:
        requested_candidates = tuple(candidate_values)
    if requested_candidates is not None:
        if reference_value in requested_candidates:
            raise ValueError("candidate_values must not contain reference_value.")
        available_values = set(predictions[comparison_column])
        missing_candidates = set(requested_candidates).difference(available_values)
        if missing_candidates:
            raise KeyError(
                f"Candidate values are absent from {comparison_column}: "
                f"{sorted(missing_candidates, key=str)}."
            )

    # The threshold value is a property of each configuration, not a pairing
    # key: development-selected thresholds differ between the configurations
    # being compared, so each side is scored at its own threshold. Pairs still
    # share their threshold_strategy.
    strata_columns = [
        column
        for column in ANALYSIS_CONFIGURATION_COLUMNS
        if column not in {comparison_column, "threshold"}
    ]
    rows: list[dict[str, Any]] = []
    for keys, stratum in predictions.groupby(strata_columns, dropna=False, sort=False):
        provenance = dict(zip(strata_columns, keys, strict=True))
        available = pd.unique(stratum[comparison_column]).tolist()
        candidates = (
            [value for value in available if value != reference_value]
            if requested_candidates is None
            else [value for value in requested_candidates if value in available]
        )
        if not candidates:
            continue
        reference = stratum.loc[stratum[comparison_column] == reference_value]
        if reference.empty and skip_missing_reference:
            continue
        if reference.empty:
            raise ValueError(
                f"Reference {comparison_column}={reference_value!r} is absent for "
                f"configuration {provenance}."
            )
        for candidate_value in candidates:
            candidate = stratum.loc[stratum[comparison_column] == candidate_value]
            paired = _paired_configuration_frame(candidate, reference)
            plan = _plan_for(paired, n_bootstrap, random_state)
            paired = plan.align(paired)
            outcomes = paired["outcome"].to_numpy(dtype=int)
            thresholds = {
                "candidate": _single_threshold(candidate),
                "reference": _single_threshold(reference),
            }
            support = compute_support(outcomes)
            covariate_inputs = _covariate_inputs(paired, metrics)
            candidate_scores, reference_scores = (
                score_bootstrap_sample(
                    outcomes,
                    paired[f"predicted_probability_{side}"].to_numpy(dtype=float),
                    plan.counts,
                    metrics,
                    thresholds[side],
                    **covariate_inputs,
                )
                for side in ("candidate", "reference")
            )
            for metric in metrics:
                candidate_estimate = candidate_scores.estimates[metric]
                reference_estimate = reference_scores.estimates[metric]
                with np.errstate(invalid="ignore"):
                    interval = summarize_bootstrap_replicates(
                        candidate_scores.replicates[metric]
                        - reference_scores.replicates[metric],
                        candidate_estimate - reference_estimate,
                        jackknife=plan.split_by_stratum(
                            candidate_scores.jackknife[metric]
                            - reference_scores.jackknife[metric]
                        ),
                        confidence_level=confidence_level,
                        interval_method=interval_method,
                        min_valid_bootstrap_fraction=min_valid_bootstrap_fraction,
                    )
                rows.append(
                    {
                        **provenance,
                        "comparison_column": comparison_column,
                        "subgroup_dimension": "overall",
                        "subgroup": "All",
                        "candidate_value": candidate_value,
                        "reference_value": reference_value,
                        "threshold_candidate": thresholds["candidate"],
                        "threshold_reference": thresholds["reference"],
                        "operating_point": (
                            "common_threshold"
                            if thresholds["candidate"] == thresholds["reference"]
                            else "configuration_specific"
                        ),
                        "metric": metric,
                        "candidate_estimate": candidate_estimate,
                        "reference_estimate": reference_estimate,
                        "estimate_candidate_minus_reference": (
                            candidate_estimate - reference_estimate
                        ),
                        **interval,
                        **support,
                        "case_fraction": float(case_fraction(support)),
                        "support_flag": support_flag(support),
                        "n_participants_candidate": len(candidate),
                        "n_participants_reference": len(reference),
                        "n_participants_paired": len(paired),
                        "n_dropped_candidate": int(len(candidate) - len(paired)),
                        "n_dropped_reference": int(len(reference) - len(paired)),
                        "n_bootstrap": plan.n_bootstrap,
                        "bootstrap_random_state": plan.random_state,
                        "bootstrap_method": PARTICIPANT_BOOTSTRAP_METHOD,
                        "bootstrap_plan_fingerprint": plan.fingerprint,
                    }
                )
            if dimensions:
                rows.extend(
                    _configuration_subgroup_changes(
                        candidate.loc[
                            candidate["participant_id"].isin(paired["participant_id"])
                        ],
                        reference.loc[
                            reference["participant_id"].isin(paired["participant_id"])
                        ],
                        rows[-len(metrics) :],
                        dimensions,
                        metrics,
                        plan,
                        {
                            "confidence_level": confidence_level,
                            "interval_method": interval_method,
                            "min_valid_bootstrap_fraction": min_valid_bootstrap_fraction,
                        },
                    )
                )
    if not rows:
        raise ValueError("No candidate/reference configuration comparisons were found.")
    return pd.DataFrame(rows)


def _configuration_subgroup_changes(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    overall_rows: list[dict[str, Any]],
    dimensions: tuple[str, ...],
    metrics: Sequence[str],
    plan: ParticipantBootstrapPlan,
    interval_settings: Mapping[str, Any],
) -> list[dict[str, Any]]:
    evaluations = [
        _evaluate_subgroup_uncertainty_with_replicates(
            frame,
            metrics=metrics,
            subgroup_dimensions=dimensions,
            include_overall=False,
            n_bootstrap=plan.n_bootstrap,
            random_state=plan.random_state,
            **interval_settings,
        )
        for frame in (candidate, reference)
    ]
    if any(
        evaluation.plan.fingerprint != plan.fingerprint for evaluation in evaluations
    ):
        raise ValueError("Paired subgroups must share the full cohort bootstrap plan.")
    first, second = evaluations
    if first.scores.keys() != second.scores.keys():
        raise ValueError("Paired configurations have conflicting subgroup labels.")
    templates = {row["metric"]: row for row in overall_rows}
    rows = []
    for dimension, group in first.scores:
        support = first.scores[(dimension, group)].support
        if not np.array_equal(
            first.scores[(dimension, group)].mask,
            second.scores[(dimension, group)].mask,
        ):
            raise ValueError(
                "Shared participants have conflicting subgroup membership."
            )
        for metric in metrics:
            candidate_scores = _padded_group_scores(first, dimension, group, metric)
            reference_scores = _padded_group_scores(second, dimension, group, metric)
            change, interval = _paired_change(
                plan,
                interval_settings,
                (1.0, candidate_scores),
                (-1.0, reference_scores),
            )
            rows.append(
                {
                    **templates[metric],
                    "subgroup_dimension": dimension,
                    "subgroup": group,
                    "candidate_estimate": candidate_scores[0],
                    "reference_estimate": reference_scores[0],
                    "estimate_candidate_minus_reference": change,
                    **interval,
                    **support,
                    "case_fraction": float(case_fraction(support)),
                    "support_flag": support_flag(support),
                }
            )
    return rows


def _paired_change(
    plan: ParticipantBootstrapPlan,
    interval_settings: Mapping[str, Any],
    *terms: tuple[float, tuple[float, np.ndarray, np.ndarray]],
) -> tuple[float, dict[str, Any]]:
    """Signed sum of group scores with its paired bootstrap interval."""
    # Each score's estimate, replicates, and jackknife combine the same way.
    with np.errstate(invalid="ignore"):
        # A resampled subgroup can lose an outcome class: inf - inf remains
        # NaN and is counted as an invalid replicate by the interval summary.
        estimate, replicates, jackknife = (
            np.asarray([sign * scores[part] for sign, scores in terms]).sum(axis=0)
            for part in range(3)
        )
        interval = summarize_bootstrap_replicates(
            replicates,
            float(estimate),
            jackknife=plan.split_by_stratum(jackknife),
            **interval_settings,
        )
    return float(estimate), interval


def _padded_group_scores(
    evaluation: _SubgroupBootstrapEvaluation,
    dimension: str,
    group: Any,
    metric: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return one group's estimate, replicates, and cohort-wide jackknife."""
    group_scores = evaluation.scores[(dimension, group)]
    scores = group_scores.scores
    estimate = scores.estimates[metric]
    jackknife = evaluation.plan.pad_jackknife(
        scores.jackknife[metric], estimate, group_scores.mask
    )
    return estimate, scores.replicates[metric], jackknife


def evaluate_subgroup_gap_changes(
    predictions: pd.DataFrame,
    *,
    comparison_column: str,
    reference_value: Any,
    contrasts: Sequence[tuple[str, Any, Any]],
    metrics: Sequence[str] = ("FNR", "FPR"),
    candidate_values: Sequence[Any] | None = None,
    skip_missing_reference: bool = False,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> pd.DataFrame:
    """Compare a within-configuration subgroup gap between configurations.

    For each ``(dimension, first, second)`` contrast the gap is
    ``first - second`` within one configuration, and the change is
    ``gap(candidate) - gap(reference)``. Configurations are paired exactly as
    in :func:`evaluate_configuration_comparisons` and each side is scored at
    its own threshold. Both sides are restricted to their shared participants,
    so they share one bootstrap plan and the interval for the change comes
    from identical resamples rather than from subtracting separate intervals.

    Each group's own change (``first_change``, ``second_change``) is reported
    with its interval, because a gap can narrow by worsening the
    better-served group. ``abs_gap_change`` is ``|gap(candidate)| -
    |gap(reference)|``: negative when the gap narrowed, whatever its sign.
    ``skip_missing_reference`` is as in :func:`evaluate_configuration_comparisons`.

    Raises
    ------
    KeyError
        If columns, metrics, ``comparison_column``, subgroup dimensions, or
        contrast groups are unknown.
    ValueError
        If prediction identities, reference configurations, participant
        outcomes, or uncertainty settings are invalid, or no pairs exist.
    """
    _validate_prediction_table(predictions)
    metrics = _validate_metrics(metrics)
    contrasts = tuple(tuple(contrast) for contrast in contrasts)
    if not contrasts:
        raise ValueError("At least one subgroup contrast is required.")
    for dimension, first_group, second_group in contrasts:
        if dimension not in SUBGROUP_DIMENSIONS:
            raise KeyError(
                f"Unknown subgroup dimension {dimension!r}; choose from {SUBGROUP_DIMENSIONS}."
            )
        if first_group == second_group:
            raise ValueError("A contrast needs two different groups.")
    if comparison_column not in COMPARABLE_CONFIGURATION_COLUMNS:
        raise KeyError(
            f"comparison_column must be one of {COMPARABLE_CONFIGURATION_COLUMNS}; "
            f"got {comparison_column!r}."
        )
    _validate_uncertainty_settings(
        n_bootstrap, confidence_level, interval_method, min_valid_bootstrap_fraction
    )
    requested = (
        None
        if candidate_values is None
        else tuple(
            (candidate_values,)
            if isinstance(candidate_values, str)
            else candidate_values
        )
    )
    if requested is not None and reference_value in requested:
        raise ValueError("candidate_values must not contain reference_value.")
    dimensions = tuple(dict.fromkeys(dimension for dimension, _, _ in contrasts))
    interval_settings: dict[str, Any] = {
        "confidence_level": confidence_level,
        "interval_method": interval_method,
        "min_valid_bootstrap_fraction": min_valid_bootstrap_fraction,
    }

    strata_columns = [
        column
        for column in ANALYSIS_CONFIGURATION_COLUMNS
        if column not in {comparison_column, "threshold"}
    ]
    rows: list[dict[str, Any]] = []
    for keys, stratum in predictions.groupby(strata_columns, dropna=False, sort=False):
        provenance = dict(zip(strata_columns, keys, strict=True))
        available = pd.unique(stratum[comparison_column]).tolist()
        candidates = (
            [value for value in available if value != reference_value]
            if requested is None
            else [value for value in requested if value in available]
        )
        if not candidates:
            continue
        reference = stratum.loc[stratum[comparison_column] == reference_value]
        if reference.empty and skip_missing_reference:
            continue
        if reference.empty:
            raise ValueError(
                f"Reference {comparison_column}={reference_value!r} is absent for "
                f"configuration {provenance}."
            )
        for candidate_value in candidates:
            candidate = stratum.loc[stratum[comparison_column] == candidate_value]
            shared = _paired_configuration_frame(candidate, reference)["participant_id"]
            evaluations = {
                side: _evaluate_subgroup_uncertainty_with_replicates(
                    frame.loc[frame["participant_id"].isin(shared)],
                    metrics=metrics,
                    subgroup_dimensions=dimensions,
                    include_overall=False,
                    n_bootstrap=n_bootstrap,
                    random_state=random_state,
                    **interval_settings,
                )
                for side, frame in (("candidate", candidate), ("reference", reference))
            }
            plan = evaluations["candidate"].plan
            if plan.fingerprint != evaluations["reference"].plan.fingerprint:
                raise ValueError(
                    "Paired configurations did not share a bootstrap plan."
                )

            for dimension, first_group, second_group in contrasts:
                for side in evaluations.values():
                    missing = [
                        group
                        for group in (first_group, second_group)
                        if (dimension, group) not in side.scores
                    ]
                    if missing:
                        raise KeyError(
                            f"Groups {missing} are absent from {dimension!r} for "
                            f"configuration {provenance}."
                        )
                first_support = (
                    evaluations["reference"].scores[(dimension, first_group)].support
                )
                second_support = (
                    evaluations["reference"].scores[(dimension, second_group)].support
                )
                for metric in metrics:
                    (
                        candidate_first,
                        candidate_second,
                        reference_first,
                        reference_second,
                    ) = (
                        _padded_group_scores(
                            evaluations[side], dimension, group, metric
                        )
                        for side in ("candidate", "reference")
                        for group in (first_group, second_group)
                    )

                    gap = {
                        "candidate": candidate_first[0] - candidate_second[0],
                        "reference": reference_first[0] - reference_second[0],
                    }
                    gap_change, gap_interval = _paired_change(
                        plan,
                        interval_settings,
                        (1.0, candidate_first),
                        (-1.0, candidate_second),
                        (-1.0, reference_first),
                        (1.0, reference_second),
                    )
                    first_change, first_interval = _paired_change(
                        plan,
                        interval_settings,
                        (1.0, candidate_first),
                        (-1.0, reference_first),
                    )
                    second_change, second_interval = _paired_change(
                        plan,
                        interval_settings,
                        (1.0, candidate_second),
                        (-1.0, reference_second),
                    )
                    rows.append(
                        {
                            **provenance,
                            "comparison_column": comparison_column,
                            "candidate_value": candidate_value,
                            "reference_value": reference_value,
                            "threshold_candidate": _single_threshold(candidate),
                            "threshold_reference": _single_threshold(reference),
                            "subgroup_dimension": dimension,
                            "first_group": first_group,
                            "second_group": second_group,
                            "metric": metric,
                            "gap_reference": gap["reference"],
                            "gap_candidate": gap["candidate"],
                            "estimate_gap_change": gap_change,
                            "abs_gap_change": abs(gap["candidate"])
                            - abs(gap["reference"]),
                            **gap_interval,
                            "first_reference": reference_first[0],
                            "first_candidate": candidate_first[0],
                            "first_change": first_change,
                            "first_change_ci_low": first_interval["ci_low"],
                            "first_change_ci_high": first_interval["ci_high"],
                            "second_reference": reference_second[0],
                            "second_candidate": candidate_second[0],
                            "second_change": second_change,
                            "second_change_ci_low": second_interval["ci_low"],
                            "second_change_ci_high": second_interval["ci_high"],
                            **{
                                f"{key}_first": value
                                for key, value in first_support.items()
                            },
                            **{
                                f"{key}_second": value
                                for key, value in second_support.items()
                            },
                            "support_flag_first": support_flag(first_support),
                            "support_flag_second": support_flag(second_support),
                            "n_participants_paired": len(shared),
                            "n_bootstrap": plan.n_bootstrap,
                            "bootstrap_random_state": plan.random_state,
                            "bootstrap_method": PARTICIPANT_BOOTSTRAP_METHOD,
                            "bootstrap_plan_fingerprint": plan.fingerprint,
                        }
                    )
    if not rows:
        raise ValueError("No candidate/reference configuration comparisons were found.")
    return pd.DataFrame(rows)


def _subgroup_gap_interval(
    plan: ParticipantBootstrapPlan,
    first: _GroupBootstrapScores,
    second: _GroupBootstrapScores,
    metric: str,
    *,
    confidence_level: float,
    interval_method: str,
    min_valid_bootstrap_fraction: float,
) -> tuple[float, dict[str, Any]]:
    """Return ``first - second`` and its interval from one shared resample.

    Both groups come from the same resampled cohort. Leaving out a participant
    changes only the estimate of the group it belongs to, so the gap's
    leave-one-out values cover the whole cohort and split by stratum.
    """
    first_scores, second_scores = first.scores, second.scores
    with np.errstate(invalid="ignore"):
        estimate = first_scores.estimates[metric] - second_scores.estimates[metric]
        jackknife = plan.pad_jackknife(
            first_scores.jackknife[metric], first_scores.estimates[metric], first.mask
        ) - plan.pad_jackknife(
            second_scores.jackknife[metric],
            second_scores.estimates[metric],
            second.mask,
        )
        interval = summarize_bootstrap_replicates(
            first_scores.replicates[metric] - second_scores.replicates[metric],
            estimate,
            jackknife=plan.split_by_stratum(jackknife),
            confidence_level=confidence_level,
            interval_method=interval_method,
            min_valid_bootstrap_fraction=min_valid_bootstrap_fraction,
        )
    return float(estimate), interval


def _summarize_cached_subgroup_gap(
    evaluation: _SubgroupBootstrapEvaluation,
    metric: str,
    *,
    subgroup_dimension: str,
    first_group: Any,
    second_group: Any,
    confidence_level: float,
    interval_method: str = "bca",
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
) -> dict[str, Any]:
    available = {
        subgroup
        for dimension, subgroup in evaluation.scores
        if dimension == subgroup_dimension
    }
    missing_groups = [
        group for group in (first_group, second_group) if group not in available
    ]
    if missing_groups:
        raise KeyError(
            f"Groups {missing_groups} are absent from {subgroup_dimension!r}; "
            f"available groups are {sorted(available, key=str)}."
        )

    first = evaluation.scores[(subgroup_dimension, first_group)]
    second = evaluation.scores[(subgroup_dimension, second_group)]
    estimate, interval = _subgroup_gap_interval(
        evaluation.plan,
        first,
        second,
        metric,
        confidence_level=confidence_level,
        interval_method=interval_method,
        min_valid_bootstrap_fraction=min_valid_bootstrap_fraction,
    )
    plan = evaluation.plan
    return {
        **evaluation.provenance,
        "metric": metric,
        "subgroup_dimension": subgroup_dimension,
        "first_group": first_group,
        "second_group": second_group,
        "estimate_first_minus_second": estimate,
        **interval,
        "n_bootstrap": plan.n_bootstrap,
        "bootstrap_random_state": plan.random_state,
        "bootstrap_method": PARTICIPANT_BOOTSTRAP_METHOD,
        "bootstrap_plan_fingerprint": plan.fingerprint,
        "n_participants": len(plan.participant_ids),
        **{f"{key}_first": value for key, value in first.support.items()},
        **{f"{key}_second": value for key, value in second.support.items()},
        "case_fraction_first": float(case_fraction(first.support)),
        "case_fraction_second": float(case_fraction(second.support)),
        "support_flag_first": support_flag(first.support),
        "support_flag_second": support_flag(second.support),
    }
