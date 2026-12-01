"""Orchestration for participant-level LOCO assessment artifacts."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from ibd_biom_glycoda.data.diagnostic_comparisons import OperatingPointRule
from ibd_biom_glycoda.evaluation.bootstrap_scoring import (
    DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION,
    REPLICATE_ONLY_METRICS,
    validate_interval_settings,
)
from ibd_biom_glycoda.evaluation.metrics import (
    ALL_METRIC_NAMES,
    MIN_CASES_FOR_SUPPORT,
    MIN_CONTROLS_FOR_SUPPORT,
)
from ibd_biom_glycoda.evaluation.participant_predictions import (
    ANALYSIS_CONFIGURATION_COLUMNS,
    THRESHOLD_SELECTION_SPLIT,
    aggregate_participant_predictions,
    apply_development_thresholds,
    build_loco_prediction_components,
)
from ibd_biom_glycoda.evaluation.subgroup_assessment import (
    BOOTSTRAP_STANDARD_ERROR_METHOD,
    COMPARABLE_CONFIGURATION_COLUMNS,
    DEFAULT_SUBGROUP_METRICS,
    PARTICIPANT_BOOTSTRAP_METHOD,
    SUBGROUP_DIMENSIONS,
    _evaluate_subgroup_uncertainty_with_replicates,
    _summarize_cached_subgroup_gap,
    evaluate_configuration_comparisons,
    evaluate_generalization_gaps,
    evaluate_subgroup_gap_changes,
)

__all__ = [
    "ASSESSMENT_SCHEMA_VERSION",
    "AssessmentProvenance",
    "AssessmentSpecification",
    "ConfigurationComparisonSpec",
    "ParticipantAssessment",
    "SubgroupContrastSpec",
    "SubgroupGapChangeSpec",
    "assess_loco_configurations",
    "assess_loco_results",
    "assess_participant_predictions",
    "run_participant_assessment",
]


ASSESSMENT_SCHEMA_VERSION = "1.10"


def _validated_metrics(metrics: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    metrics = tuple(metrics)
    if not metrics:
        raise ValueError(f"{field_name} must contain at least one metric.")
    if len(metrics) != len(set(metrics)):
        raise ValueError(f"{field_name} must not contain duplicate metrics.")
    known = set(ALL_METRIC_NAMES) | set(REPLICATE_ONLY_METRICS)
    unknown = sorted(set(metrics).difference(known))
    if unknown:
        raise KeyError(f"Unknown metrics in {field_name}: {unknown}.")
    return metrics


def _as_tuple(values: Any, field_name: str) -> tuple[Any, ...]:
    if isinstance(values, str):
        raise TypeError(f"{field_name} must be a sequence, not one string.")
    return tuple(values)


@dataclass(frozen=True)
class ConfigurationComparisonSpec:
    """Declare one candidate-versus-reference configuration comparison."""

    comparison_column: str
    reference_value: Any
    candidate_values: tuple[Any, ...] | None = None
    metrics: tuple[str, ...] = ()
    skip_missing_reference: bool = False
    """Skip, rather than reject, configurations that lack the reference."""
    subgroup_dimensions: tuple[str, ...] = ()
    """Also compare absolute subgroup performance using the cohort's shared draws."""

    def __post_init__(self) -> None:
        dimensions = _as_tuple(
            self.subgroup_dimensions, "comparison subgroup_dimensions"
        )
        if len(dimensions) != len(set(dimensions)) or set(dimensions).difference(
            SUBGROUP_DIMENSIONS
        ):
            raise ValueError(f"Invalid comparison subgroup dimensions: {dimensions}.")
        object.__setattr__(self, "subgroup_dimensions", dimensions)
        if self.comparison_column not in COMPARABLE_CONFIGURATION_COLUMNS:
            raise KeyError(
                "comparison_column must be one of "
                f"{COMPARABLE_CONFIGURATION_COLUMNS}; got {self.comparison_column!r}."
            )
        if self.candidate_values is not None:
            candidates = _as_tuple(self.candidate_values, "candidate_values")
            if not candidates:
                raise ValueError("candidate_values must not be empty when provided.")
            if self.reference_value in candidates:
                raise ValueError("candidate_values must not contain reference_value.")
            if len(candidates) != len(set(candidates)):
                raise ValueError("candidate_values must not contain duplicates.")
            object.__setattr__(self, "candidate_values", candidates)
        if self.metrics:
            object.__setattr__(
                self,
                "metrics",
                _validated_metrics(
                    _as_tuple(self.metrics, "comparison metrics"),
                    "comparison metrics",
                ),
            )


@dataclass(frozen=True)
class SubgroupContrastSpec:
    """Declare one directed subgroup contrast as first minus second."""

    subgroup_dimension: str
    first_group: Any
    second_group: Any
    metrics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.subgroup_dimension not in SUBGROUP_DIMENSIONS:
            raise KeyError(
                f"subgroup_dimension must be one of {SUBGROUP_DIMENSIONS}; "
                f"got {self.subgroup_dimension!r}."
            )
        if self.first_group == self.second_group:
            raise ValueError("first_group and second_group must be different.")
        if self.metrics:
            object.__setattr__(
                self,
                "metrics",
                _validated_metrics(
                    _as_tuple(self.metrics, "contrast metrics"),
                    "contrast metrics",
                ),
            )


@dataclass(frozen=True)
class SubgroupGapChangeSpec:
    """Declare how subgroup gaps change between paired configurations.

    Each contrast's gap (``first - second``) is compared as ``candidate -
    reference`` across the configurations paired by ``comparison``. Metrics
    come from each contrast, else from ``comparison``, else from the
    assessment's metrics.
    """

    comparison: ConfigurationComparisonSpec
    contrasts: tuple[SubgroupContrastSpec, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.comparison, ConfigurationComparisonSpec):
            raise TypeError("comparison must be a ConfigurationComparisonSpec.")
        contrasts = _as_tuple(self.contrasts, "contrasts")
        if not contrasts:
            raise ValueError("contrasts must not be empty.")
        if not all(isinstance(value, SubgroupContrastSpec) for value in contrasts):
            raise TypeError("contrasts must contain SubgroupContrastSpec values.")
        object.__setattr__(self, "contrasts", contrasts)


@dataclass(frozen=True)
class AssessmentSpecification:
    """Scientific choices controlling participant-level assessment."""

    metrics: tuple[str, ...] = DEFAULT_SUBGROUP_METRICS
    generalization_metrics: tuple[str, ...] = ("AUROC", "LogLoss")
    generalization_subgroup_dimensions: tuple[str, ...] = ("age_sex",)
    subgroup_dimensions: tuple[str, ...] = SUBGROUP_DIMENSIONS
    configuration_comparisons: tuple[ConfigurationComparisonSpec, ...] = ()
    subgroup_contrasts: tuple[SubgroupContrastSpec, ...] = ()
    subgroup_gap_changes: tuple[SubgroupGapChangeSpec, ...] = ()
    n_bootstrap: int = 2_000
    bootstrap_random_state: int = 42
    n_jobs: int = 1
    confidence_level: float = 0.95
    interval_method: str = "bca"
    min_valid_bootstrap_fraction: float = DEFAULT_MIN_VALID_BOOTSTRAP_FRACTION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "metrics",
            _validated_metrics(_as_tuple(self.metrics, "metrics"), "metrics"),
        )

        generalization_metrics = _validated_metrics(
            _as_tuple(self.generalization_metrics, "generalization_metrics"),
            "generalization_metrics",
        )
        if set(generalization_metrics).intersection(REPLICATE_ONLY_METRICS):
            raise ValueError(
                "generalization_metrics must use registered prediction metrics."
            )
        object.__setattr__(self, "generalization_metrics", generalization_metrics)

        dimensions = _as_tuple(self.subgroup_dimensions, "subgroup_dimensions")
        if not dimensions or len(dimensions) != len(set(dimensions)):
            raise ValueError("subgroup_dimensions must be non-empty and unique.")
        unknown = sorted(set(dimensions).difference(SUBGROUP_DIMENSIONS))
        if unknown:
            raise KeyError(f"Unknown subgroup dimensions: {unknown}.")
        object.__setattr__(self, "subgroup_dimensions", dimensions)
        generalization_dimensions = _as_tuple(
            self.generalization_subgroup_dimensions,
            "generalization_subgroup_dimensions",
        )
        if len(generalization_dimensions) != len(set(generalization_dimensions)):
            raise ValueError(
                "generalization_subgroup_dimensions must not contain duplicates."
            )
        unknown_generalization_dimensions = sorted(
            set(generalization_dimensions).difference(SUBGROUP_DIMENSIONS)
        )
        if unknown_generalization_dimensions:
            raise KeyError(
                "Unknown generalization subgroup dimensions: "
                f"{unknown_generalization_dimensions}."
            )
        object.__setattr__(
            self,
            "generalization_subgroup_dimensions",
            generalization_dimensions,
        )
        comparisons = _as_tuple(
            self.configuration_comparisons, "configuration_comparisons"
        )
        if not all(
            isinstance(value, ConfigurationComparisonSpec) for value in comparisons
        ):
            raise TypeError(
                "configuration_comparisons must contain ConfigurationComparisonSpec values."
            )
        contrasts = _as_tuple(self.subgroup_contrasts, "subgroup_contrasts")
        if not all(isinstance(value, SubgroupContrastSpec) for value in contrasts):
            raise TypeError(
                "subgroup_contrasts must contain SubgroupContrastSpec values."
            )
        object.__setattr__(self, "configuration_comparisons", comparisons)
        object.__setattr__(self, "subgroup_contrasts", contrasts)
        gap_changes = _as_tuple(self.subgroup_gap_changes, "subgroup_gap_changes")
        if not all(isinstance(value, SubgroupGapChangeSpec) for value in gap_changes):
            raise TypeError(
                "subgroup_gap_changes must contain SubgroupGapChangeSpec values."
            )
        object.__setattr__(self, "subgroup_gap_changes", gap_changes)

        if self.n_bootstrap < 1:
            raise ValueError("n_bootstrap must be positive.")
        if isinstance(self.n_jobs, bool) or not isinstance(self.n_jobs, int):
            raise TypeError("n_jobs must be an integer.")
        if self.n_jobs == 0:
            raise ValueError("n_jobs must not be zero.")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must lie strictly between 0 and 1.")
        validate_interval_settings(
            self.interval_method, self.min_valid_bootstrap_fraction
        )


@dataclass(frozen=True)
class AssessmentProvenance:
    """Execution settings and observed scope for one assessment."""

    schema_version: str
    bootstrap_method: str
    bootstrap_standard_error_method: str
    n_bootstrap: int
    bootstrap_random_state: int
    n_jobs: int
    confidence_level: float
    interval_method: str
    min_valid_bootstrap_fraction: float
    min_cases_for_support: int
    min_controls_for_support: int
    diagnostic_comparisons: tuple[Any, ...]
    held_out_cohorts: tuple[Any, ...]
    evaluation_splits: tuple[Any, ...]
    pipelines: tuple[Any, ...]
    threshold_strategies: tuple[Any, ...]
    n_components: int
    n_participant_predictions: int
    n_analysis_configurations: int
    specification: AssessmentSpecification

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly provenance dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ParticipantAssessment:
    """Materialized outputs from every participant-assessment stage."""

    prediction_components: pd.DataFrame
    predictions: pd.DataFrame
    subgroup_performance: pd.DataFrame
    subgroup_gaps: pd.DataFrame
    generalization_gaps: pd.DataFrame
    configuration_comparisons: pd.DataFrame
    provenance: AssessmentProvenance
    operating_thresholds: pd.DataFrame = field(default_factory=pd.DataFrame)
    """One row per configuration when thresholds were selected from development data."""
    subgroup_gap_changes: pd.DataFrame = field(default_factory=pd.DataFrame)
    """Paired changes in subgroup gaps; empty unless the specification requests them."""


def _ordered_unique(values: pd.Series) -> tuple[Any, ...]:
    return tuple(sorted(pd.unique(values).tolist(), key=str))


def _build_configuration_comparisons(
    predictions: pd.DataFrame,
    specification: AssessmentSpecification,
) -> pd.DataFrame:
    if not specification.configuration_comparisons:
        return pd.DataFrame()

    tables = []
    for comparison in specification.configuration_comparisons:
        tables.append(
            evaluate_configuration_comparisons(
                predictions,
                comparison_column=comparison.comparison_column,
                reference_value=comparison.reference_value,
                candidate_values=comparison.candidate_values,
                skip_missing_reference=comparison.skip_missing_reference,
                subgroup_dimensions=comparison.subgroup_dimensions,
                metrics=comparison.metrics or specification.metrics,
                n_bootstrap=specification.n_bootstrap,
                random_state=specification.bootstrap_random_state,
                confidence_level=specification.confidence_level,
                interval_method=specification.interval_method,
                min_valid_bootstrap_fraction=specification.min_valid_bootstrap_fraction,
            )
        )
    return pd.concat(tables, ignore_index=True)


def _build_subgroup_gap_changes(
    predictions: pd.DataFrame,
    specification: AssessmentSpecification,
) -> pd.DataFrame:
    tables = []
    for gap_change in specification.subgroup_gap_changes:
        comparison = gap_change.comparison
        # One call per metric set, so contrasts sharing metrics share the
        # subgroup bootstrap evaluation of every paired configuration.
        by_metrics: dict[tuple[str, ...], list[tuple[str, Any, Any]]] = {}
        for contrast in gap_change.contrasts:
            metrics = contrast.metrics or comparison.metrics or specification.metrics
            by_metrics.setdefault(metrics, []).append(
                (
                    contrast.subgroup_dimension,
                    contrast.first_group,
                    contrast.second_group,
                )
            )
        for metrics, contrasts in by_metrics.items():
            tables.append(
                evaluate_subgroup_gap_changes(
                    predictions,
                    comparison_column=comparison.comparison_column,
                    reference_value=comparison.reference_value,
                    candidate_values=comparison.candidate_values,
                    skip_missing_reference=comparison.skip_missing_reference,
                    contrasts=contrasts,
                    metrics=metrics,
                    n_bootstrap=specification.n_bootstrap,
                    random_state=specification.bootstrap_random_state,
                    confidence_level=specification.confidence_level,
                    interval_method=specification.interval_method,
                    min_valid_bootstrap_fraction=specification.min_valid_bootstrap_fraction,
                )
            )
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _assess_configuration(
    configuration: pd.DataFrame,
    specification: AssessmentSpecification,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    with threadpool_limits(limits=1):
        contrast_metrics = tuple(
            metric
            for contrast in specification.subgroup_contrasts
            for metric in (contrast.metrics or specification.metrics)
        )
        evaluation_metrics = tuple(
            dict.fromkeys((*specification.metrics, *contrast_metrics))
        )
        contrast_dimensions = tuple(
            contrast.subgroup_dimension for contrast in specification.subgroup_contrasts
        )
        evaluation_dimensions = tuple(
            dict.fromkeys((*specification.subgroup_dimensions, *contrast_dimensions))
        )
        evaluation = _evaluate_subgroup_uncertainty_with_replicates(
            configuration,
            metrics=evaluation_metrics,
            subgroup_dimensions=evaluation_dimensions,
            n_bootstrap=specification.n_bootstrap,
            random_state=specification.bootstrap_random_state,
            confidence_level=specification.confidence_level,
            interval_method=specification.interval_method,
            min_valid_bootstrap_fraction=specification.min_valid_bootstrap_fraction,
        )
        performance = evaluation.table.loc[
            evaluation.table["metric"].isin(specification.metrics)
            & evaluation.table["subgroup_dimension"].isin(
                ("overall", *specification.subgroup_dimensions)
            )
        ].reset_index(drop=True)
        gap_rows = [
            _summarize_cached_subgroup_gap(
                evaluation,
                metric,
                subgroup_dimension=contrast.subgroup_dimension,
                first_group=contrast.first_group,
                second_group=contrast.second_group,
                confidence_level=specification.confidence_level,
                interval_method=specification.interval_method,
                min_valid_bootstrap_fraction=specification.min_valid_bootstrap_fraction,
            )
            for contrast in specification.subgroup_contrasts
            for metric in (contrast.metrics or specification.metrics)
        ]
        gaps = pd.DataFrame(gap_rows)
    return performance, gaps


def _build_subgroup_outputs(
    predictions: pd.DataFrame,
    specification: AssessmentSpecification,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    configurations = [
        configuration
        for _, configuration in predictions.groupby(
            list(ANALYSIS_CONFIGURATION_COLUMNS), dropna=False, sort=False
        )
    ]
    if specification.n_jobs == 1 or len(configurations) == 1:
        outputs = [
            _assess_configuration(configuration, specification)
            for configuration in configurations
        ]
    else:
        outputs = Parallel(n_jobs=specification.n_jobs, backend="loky")(
            delayed(_assess_configuration)(configuration, specification)
            for configuration in configurations
        )

    performance = pd.concat(
        [configuration_output[0] for configuration_output in outputs],
        ignore_index=True,
    )
    gap_tables = [
        configuration_output[1]
        for configuration_output in outputs
        if not configuration_output[1].empty
    ]
    gaps = pd.concat(gap_tables, ignore_index=True) if gap_tables else pd.DataFrame()
    return performance, gaps


def _assess_generalization_configuration(
    configuration: pd.DataFrame,
    specification: AssessmentSpecification,
) -> pd.DataFrame:
    with threadpool_limits(limits=1):
        return evaluate_generalization_gaps(
            configuration,
            metrics=specification.generalization_metrics,
            subgroup_dimensions=specification.generalization_subgroup_dimensions,
            n_bootstrap=specification.n_bootstrap,
            random_state=specification.bootstrap_random_state,
            confidence_level=specification.confidence_level,
            interval_method=specification.interval_method,
            min_valid_bootstrap_fraction=specification.min_valid_bootstrap_fraction,
        )


def _build_generalization_gaps(
    components: pd.DataFrame,
    specification: AssessmentSpecification,
) -> pd.DataFrame:
    configuration_columns = [
        column for column in ANALYSIS_CONFIGURATION_COLUMNS if column != "split"
    ]
    configurations = [
        configuration
        for _, configuration in components.groupby(
            configuration_columns, dropna=False, sort=False
        )
    ]
    if specification.n_jobs == 1 or len(configurations) == 1:
        tables = [
            _assess_generalization_configuration(configuration, specification)
            for configuration in configurations
        ]
    else:
        tables = Parallel(n_jobs=specification.n_jobs, backend="loky")(
            delayed(_assess_generalization_configuration)(configuration, specification)
            for configuration in configurations
        )
    return pd.concat(tables, ignore_index=True)


def _build_provenance(
    components: pd.DataFrame,
    predictions: pd.DataFrame,
    specification: AssessmentSpecification,
) -> AssessmentProvenance:
    n_configurations = predictions.groupby(
        list(ANALYSIS_CONFIGURATION_COLUMNS), dropna=False
    ).ngroups
    return AssessmentProvenance(
        schema_version=ASSESSMENT_SCHEMA_VERSION,
        bootstrap_method=PARTICIPANT_BOOTSTRAP_METHOD,
        bootstrap_standard_error_method=BOOTSTRAP_STANDARD_ERROR_METHOD,
        n_bootstrap=specification.n_bootstrap,
        bootstrap_random_state=specification.bootstrap_random_state,
        n_jobs=specification.n_jobs,
        confidence_level=specification.confidence_level,
        interval_method=specification.interval_method,
        min_valid_bootstrap_fraction=specification.min_valid_bootstrap_fraction,
        min_cases_for_support=MIN_CASES_FOR_SUPPORT,
        min_controls_for_support=MIN_CONTROLS_FOR_SUPPORT,
        diagnostic_comparisons=_ordered_unique(predictions["diagnostic_comparison"]),
        held_out_cohorts=_ordered_unique(predictions["held_out_cohort"]),
        evaluation_splits=_ordered_unique(predictions["split"]),
        pipelines=_ordered_unique(predictions["pipeline"]),
        threshold_strategies=_ordered_unique(predictions["threshold_strategy"]),
        n_components=len(components),
        n_participant_predictions=len(predictions),
        n_analysis_configurations=int(n_configurations),
        specification=specification,
    )


def run_participant_assessment(
    components: pd.DataFrame,
    specification: AssessmentSpecification | None = None,
    operating_thresholds: pd.DataFrame | None = None,
) -> ParticipantAssessment:
    """Materialize prediction, subgroup, and comparison artifacts.

    ``components`` must contain fold- and seed-level participant predictions.
    When both ``test_in`` and ``test_out`` are present, generalization gaps
    compare seed ensembles of equal size from the two splits. This function performs
    evaluation only; it never fits, selects, or recalibrates a model using
    held-out outcomes.

    Raises
    ------
    TypeError
        If ``specification`` is not an :class:`AssessmentSpecification`.
    KeyError, ValueError
        If component data or requested comparisons violate downstream contracts.
    """
    if specification is None:
        specification = AssessmentSpecification()
    if not isinstance(specification, AssessmentSpecification):
        raise TypeError("specification must be an AssessmentSpecification.")

    predictions = aggregate_participant_predictions(components)
    subgroup_performance, subgroup_gaps = _build_subgroup_outputs(
        predictions, specification
    )
    if {"test_in", "test_out"}.issubset(set(components["split"])):
        generalization_gaps = _build_generalization_gaps(components, specification)
    else:
        generalization_gaps = pd.DataFrame()
    comparisons = _build_configuration_comparisons(predictions, specification)
    gap_changes = _build_subgroup_gap_changes(predictions, specification)
    provenance = _build_provenance(components, predictions, specification)
    return ParticipantAssessment(
        prediction_components=components,
        predictions=predictions,
        subgroup_performance=subgroup_performance,
        subgroup_gaps=subgroup_gaps,
        generalization_gaps=generalization_gaps,
        configuration_comparisons=comparisons,
        provenance=provenance,
        operating_thresholds=(
            pd.DataFrame() if operating_thresholds is None else operating_thresholds
        ),
        subgroup_gap_changes=gap_changes,
    )


def assess_participant_predictions(
    predictions: pd.DataFrame,
    specification: AssessmentSpecification | None = None,
) -> ParticipantAssessment:
    """Assess participant-level predictions that have no fold or seed components.

    Use this for predictions derived from the evaluated ensemble after the
    fact, such as cross-fitted local updates, which are compared with their
    ready-made counterparts through ``configuration_comparisons`` on
    ``deployment_mode``. Subgroup performance, subgroup contrasts, and
    configuration comparisons are computed exactly as in
    :func:`run_participant_assessment`. Generalization gaps need fold and seed
    components, so that table is empty.

    Raises
    ------
    TypeError
        If ``specification`` is not an :class:`AssessmentSpecification`.
    KeyError, ValueError
        If the prediction table or requested comparisons violate downstream contracts.
    """
    if specification is None:
        specification = AssessmentSpecification()
    if not isinstance(specification, AssessmentSpecification):
        raise TypeError("specification must be an AssessmentSpecification.")

    subgroup_performance, subgroup_gaps = _build_subgroup_outputs(
        predictions, specification
    )
    comparisons = _build_configuration_comparisons(predictions, specification)
    return ParticipantAssessment(
        prediction_components=pd.DataFrame(),
        predictions=predictions,
        subgroup_performance=subgroup_performance,
        subgroup_gaps=subgroup_gaps,
        generalization_gaps=pd.DataFrame(),
        configuration_comparisons=comparisons,
        provenance=_build_provenance(pd.DataFrame(), predictions, specification),
        subgroup_gap_changes=_build_subgroup_gap_changes(predictions, specification),
    )


def _resolve_threshold_labels(
    threshold_strategy: str | None,
    threshold: float | None,
    operating_point: OperatingPointRule | None,
) -> tuple[str, float]:
    if operating_point is None:
        threshold = 0.5 if threshold is None else threshold
        return (threshold_strategy or f"fixed_{threshold:g}"), threshold
    if threshold_strategy is not None or threshold is not None:
        raise ValueError(
            "Pass either operating_point or a fixed threshold, not both; the "
            "operating point is selected from development data."
        )
    # Placeholders, replaced per configuration by apply_development_thresholds.
    return "unassigned", 0.5


def _build_assessed_components(
    results_by_configuration: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    diagnostic_comparison: str,
    training_objective: str,
    selection_strategy: str,
    threshold_strategy: str | None,
    threshold: float | None,
    operating_point: OperatingPointRule | None,
    deployment_mode: str,
    splits: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Build components for every run, applying development-selected thresholds if asked.

    Selection needs ``test_in``; when it was not requested it is built for
    selection only and dropped before assessment. Runs are processed one at a
    time so selection-only rows never accumulate across runs: thresholds are
    per run anyway, and holding every run's ``test_in`` rows at once
    exhausted memory for the full ablation grid.
    """
    strategy, fixed_threshold = _resolve_threshold_labels(
        threshold_strategy, threshold, operating_point
    )
    build_splits = tuple(splits)
    if operating_point is not None and THRESHOLD_SELECTION_SPLIT not in build_splits:
        build_splits = (*build_splits, THRESHOLD_SELECTION_SPLIT)
    component_tables, threshold_tables = [], []
    for (predictor_set, weight_strategy), results in results_by_configuration.items():
        components = build_loco_prediction_components(
            results,
            diagnostic_comparison=diagnostic_comparison,
            predictor_set=predictor_set,
            weight_strategy=weight_strategy,
            training_objective=training_objective,
            selection_strategy=selection_strategy,
            threshold_strategy=strategy,
            threshold=fixed_threshold,
            deployment_mode=deployment_mode,
            splits=build_splits,
        )
        if operating_point is not None:
            components, thresholds = apply_development_thresholds(
                components, operating_point
            )
            components = components.loc[components["split"].isin(splits)]
            threshold_tables.append(thresholds)
        component_tables.append(components)
    components = pd.concat(component_tables, ignore_index=True)
    if operating_point is None:
        return components, None
    return components, pd.concat(threshold_tables, ignore_index=True)


def assess_loco_results(
    results: Mapping[str, Any],
    *,
    diagnostic_comparison: str,
    predictor_set: str,
    weight_strategy: str,
    specification: AssessmentSpecification | None = None,
    training_objective: str = "erm",
    selection_strategy: str = "frozen",
    threshold_strategy: str | None = None,
    threshold: float | None = None,
    operating_point: OperatingPointRule | None = None,
    deployment_mode: str = "ready_made",
    splits: tuple[str, ...] = ("test_out",),
) -> ParticipantAssessment:
    """Build canonical LOCO components and run participant assessment.

    Parameters
    ----------
    threshold_strategy, threshold
        A fixed group-blind threshold and its label; 0.5 when neither this nor
        ``operating_point`` is given.
    operating_point
        Select each held-out cohort's threshold from its development
        predictions by this rule, usually the diagnostic comparison's
        ``DiagnosticComparison.operating_point``; see
        :func:`apply_development_thresholds`.

    Raises
    ------
    KeyError, ValueError
        If LOCO results, configuration labels, or assessment choices violate
        the component or assessment contracts, or both threshold rules are given.
    """
    return assess_loco_configurations(
        {(predictor_set, weight_strategy): results},
        diagnostic_comparison=diagnostic_comparison,
        specification=specification,
        training_objective=training_objective,
        selection_strategy=selection_strategy,
        threshold_strategy=threshold_strategy,
        threshold=threshold,
        operating_point=operating_point,
        deployment_mode=deployment_mode,
        splits=splits,
    )


def assess_loco_configurations(
    results_by_configuration: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    diagnostic_comparison: str,
    specification: AssessmentSpecification | None = None,
    training_objective: str = "erm",
    selection_strategy: str = "frozen",
    threshold_strategy: str | None = None,
    threshold: float | None = None,
    operating_point: OperatingPointRule | None = None,
    deployment_mode: str = "ready_made",
    splits: tuple[str, ...] = ("test_out",),
) -> ParticipantAssessment:
    """Assess several LOCO runs together so they can be compared pairwise.

    Parameters
    ----------
    results_by_configuration
        ``run_loco_cv`` outputs keyed by ``(predictor_set, weight_strategy)``.
        The runs must share cohorts and seeds, which fixes their splits;
        ``specification.configuration_comparisons`` then pairs them on the
        same participants and bootstrap resamples.
    threshold_strategy, threshold, operating_point
        As :func:`assess_loco_results`. With an operating point, every
        configuration has its own development-selected threshold, so
        threshold-dependent comparisons compare operating procedures.

    Raises
    ------
    TypeError
        If a key is not a ``(predictor_set, weight_strategy)`` pair.
    ValueError
        If no runs are supplied, a key contradicts the configuration a run
        recorded when it was fitted, or both threshold rules are given.
    KeyError
        If LOCO results or assessment choices violate downstream contracts.
    """
    if not results_by_configuration:
        raise ValueError("results_by_configuration must contain at least one run.")
    for key in results_by_configuration:
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError(
                "results_by_configuration keys must be (predictor_set, weight_strategy) "
                f"pairs; got {key!r}."
            )
    components, thresholds = _build_assessed_components(
        results_by_configuration,
        diagnostic_comparison=diagnostic_comparison,
        training_objective=training_objective,
        selection_strategy=selection_strategy,
        threshold_strategy=threshold_strategy,
        threshold=threshold,
        operating_point=operating_point,
        deployment_mode=deployment_mode,
        splits=tuple(splits),
    )
    return run_participant_assessment(components, specification, thresholds)
