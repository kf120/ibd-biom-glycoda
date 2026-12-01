"""Participant-level prediction and uncertainty interfaces for LOCO evaluation."""

import hashlib
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from ibd_biom_glycoda.data.diagnostic_comparisons import OperatingPointRule
from ibd_biom_glycoda.evaluation.bootstrap_scoring import (
    bootstrap_counts,
)
from ibd_biom_glycoda.evaluation.metrics import (
    ALL_METRIC_NAMES,
    compute_scoring_metrics,
)

__all__ = [
    "ANALYSIS_CONFIGURATION_COLUMNS",
    "BOOTSTRAP_STRATUM_COLUMNS",
    "COMPONENT_COLUMNS",
    "ENSEMBLE_EVALUATION_SPLITS",
    "PARTICIPANT_BOOTSTRAP_METHOD",
    "PARTICIPANT_CONFIGURATION_COLUMNS",
    "THRESHOLD_SELECTION_SPLIT",
    "ParticipantBootstrapPlan",
    "aggregate_participant_predictions",
    "apply_development_thresholds",
    "build_loco_prediction_components",
    "create_participant_bootstrap_plan",
    "participant_bootstrap_strata",
    "score_binary_metric",
    "score_binary_metrics",
    "select_balanced_threshold",
    "select_development_threshold",
    "select_screening_threshold",
]


PARTICIPANT_BOOTSTRAP_METHOD = "cohort_outcome_stratified_participant"
BOOTSTRAP_STRATUM_COLUMNS = ("source_cohort", "outcome")
"""Each cohort's case/control mix was fixed by recruitment design (healthy
controls cannot come from consecutive clinical referral), so cases are
resampled from cases and controls from controls within each source cohort.
Subgroups are never strata: their size remains genuine sampling uncertainty."""

COMPONENT_COLUMNS = (
    "participant_id",
    "diagnostic_comparison",
    "held_out_cohort",
    "source_cohort",
    "split",
    "outcome",
    "age",
    "age_group",
    "sex",
    "pipeline",
    "predictor_set",
    "weight_strategy",
    "training_objective",
    "selection_strategy",
    "threshold_strategy",
    "threshold",
    "deployment_mode",
    "seed",
    "fold_id",
    "predicted_probability",
)

PARTICIPANT_CONFIGURATION_COLUMNS = (
    "participant_id",
    "diagnostic_comparison",
    "held_out_cohort",
    "source_cohort",
    "split",
    "outcome",
    "age",
    "age_group",
    "sex",
    "pipeline",
    "predictor_set",
    "weight_strategy",
    "training_objective",
    "selection_strategy",
    "threshold_strategy",
    "threshold",
    "deployment_mode",
)

_INVARIANT_COLUMNS = ("source_cohort", "outcome", "age", "age_group", "sex")

ANALYSIS_CONFIGURATION_COLUMNS = tuple(
    column
    for column in PARTICIPANT_CONFIGURATION_COLUMNS
    if column not in {"participant_id", *_INVARIANT_COLUMNS}
)


ENSEMBLE_EVALUATION_SPLITS = ("test_in", "test_out")


def _canonical_key(value: Any) -> tuple[str, str]:
    return (type(value).__name__, repr(value))


def _stratum_codes(strata: Sequence[Any]) -> np.ndarray:
    lookup = {
        label: code
        for code, label in enumerate(sorted(set(strata), key=_canonical_key))
    }
    return np.fromiter(
        (lookup[label] for label in strata), dtype=int, count=len(strata)
    )


@dataclass(frozen=True)
class ParticipantBootstrapPlan:
    """Identity-aware participant-bootstrap samples drawn within strata.

    Column ``j`` of ``indices`` is always drawn from participant ``j``'s
    stratum, so every replicate keeps each stratum's size.
    """

    participant_ids: tuple[Any, ...]
    strata: tuple[Any, ...]
    indices: np.ndarray
    random_state: int

    def __post_init__(self) -> None:
        if not self.participant_ids:
            raise ValueError("A bootstrap plan requires at least one participant.")
        if pd.Series(self.participant_ids, dtype=object).isna().any():
            raise ValueError("Bootstrap-plan participant IDs must not be missing.")
        if pd.Index(self.participant_ids).has_duplicates:
            raise ValueError("Bootstrap-plan participant IDs must be unique.")
        if len(self.strata) != len(self.participant_ids):
            raise ValueError(
                f"Expected one stratum per participant; got {len(self.strata)} "
                f"strata for {len(self.participant_ids)} participants."
            )
        indices = np.asarray(self.indices, dtype=int).copy()
        expected_columns = len(self.participant_ids)
        if indices.ndim != 2 or indices.shape[1] != expected_columns:
            raise ValueError(
                "Bootstrap indices must have shape (n_bootstrap, n_participants); "
                f"got {indices.shape} for {expected_columns} participants."
            )
        if len(indices) < 1:
            raise ValueError("A bootstrap plan requires at least one replicate.")
        if np.any((indices < 0) | (indices >= expected_columns)):
            raise ValueError(
                "Bootstrap indices refer to an unknown participant position."
            )
        codes = _stratum_codes(self.strata)
        if not np.array_equal(codes[indices], np.broadcast_to(codes, indices.shape)):
            raise ValueError(
                "Every bootstrap draw must stay within its participant's stratum."
            )
        indices.setflags(write=False)
        object.__setattr__(self, "indices", indices)

    @property
    def n_bootstrap(self) -> int:
        """Return the number of bootstrap replicates."""
        return len(self.indices)

    @cached_property
    def stratum_codes(self) -> np.ndarray:
        """Return integer stratum codes in plan order."""
        codes = _stratum_codes(self.strata)
        codes.setflags(write=False)
        return codes

    @cached_property
    def counts(self) -> np.ndarray:
        """Return how often each participant is drawn, shape (n_bootstrap, n)."""
        counts = bootstrap_counts(self.indices, len(self.participant_ids))
        counts.setflags(write=False)
        return counts

    @cached_property
    def fingerprint(self) -> str:
        """Return a stable digest of participant order, strata, and sampled indices."""
        identity = "\n".join(
            f"{type(value).__name__}:{value!r}|{stratum!r}"
            for value, stratum in zip(self.participant_ids, self.strata, strict=True)
        ).encode()
        digest = hashlib.sha256(identity)
        digest.update(self.indices.tobytes())
        return digest.hexdigest()

    def pad_jackknife(
        self,
        values: np.ndarray,
        estimate: float,
        selected: np.ndarray,
    ) -> np.ndarray:
        """Extend a subgroup's leave-one-out values to every plan participant.

        Leaving out a participant outside ``selected`` does not change the
        subgroup statistic, so those positions take ``estimate``.

        Raises
        ------
        ValueError
            If ``selected`` is not a plan-length boolean mask matching ``values``.
        """
        selected = np.asarray(selected)
        values = np.asarray(values, dtype=float)
        if selected.dtype != bool or selected.shape != (len(self.participant_ids),):
            raise ValueError("selected must be a boolean mask over plan participants.")
        if values.shape != (int(selected.sum()),):
            raise ValueError(
                f"Expected {int(selected.sum())} leave-one-out values; got {values.shape}."
            )
        padded = np.full(len(self.participant_ids), estimate, dtype=float)
        padded[selected] = values
        return padded

    def split_by_stratum(self, values: np.ndarray) -> list[np.ndarray]:
        """Split plan-ordered leave-one-out values into one sample per stratum.

        Strata are resampled independently, so BCa acceleration treats each as
        its own jackknife sample.

        Raises
        ------
        ValueError
            If ``values`` does not have one entry per plan participant.
        """
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.participant_ids),):
            raise ValueError(
                f"Expected {len(self.participant_ids)} leave-one-out values; "
                f"got {values.shape}."
            )
        codes = self.stratum_codes
        return [values[codes == code] for code in range(int(codes.max()) + 1)]

    def align(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Return predictions in plan order after exact identity validation.

        Raises
        ------
        KeyError
            If ``participant_id`` or a stratum column is absent.
        ValueError
            If participant IDs are missing, duplicated, or differ from the
            plan, or if a participant's stratum differs from the plan's.
        """
        _require_columns(predictions, ("participant_id", *BOOTSTRAP_STRATUM_COLUMNS))
        ids = predictions["participant_id"]
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError(
                "Predictions must contain unique, non-missing participant IDs."
            )
        observed = set(ids.tolist())
        expected = set(self.participant_ids)
        if observed != expected:
            missing = expected.difference(observed)
            extra = observed.difference(expected)
            raise ValueError(
                "Prediction participants do not match the bootstrap plan; "
                f"missing={sorted(missing, key=str)}, extra={sorted(extra, key=str)}."
            )
        aligned = (
            predictions.set_index("participant_id")
            .loc[list(self.participant_ids)]
            .reset_index()
        )
        if participant_bootstrap_strata(aligned) != list(self.strata):
            raise ValueError("Prediction strata do not match the bootstrap plan.")
        return aligned


def _positive_class_probability(predictions: Any) -> np.ndarray:
    values = np.asarray(predictions)
    if values.ndim == 1:
        probabilities = values.astype(float, copy=False)
    elif values.ndim == 2 and values.shape[1] == 2:
        probabilities = values[:, 1].astype(float, copy=False)
    else:
        raise ValueError(
            "Participant prediction tables currently require binary probabilities "
            f"with shape (n,) or (n, 2); got {values.shape}."
        )
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Predicted probabilities must all be finite.")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Predicted probabilities must lie in [0, 1].")
    return probabilities


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"Missing required columns: {missing}.")


def participant_bootstrap_strata(predictions: pd.DataFrame) -> list[tuple[Any, int]]:
    """Return each row's ``(source_cohort, outcome)`` resampling stratum.

    Raises
    ------
    KeyError
        If a stratum column is absent.
    ValueError
        If a source cohort is missing or an outcome is not 0 or 1.
    """
    _require_columns(predictions, BOOTSTRAP_STRATUM_COLUMNS)
    if predictions["source_cohort"].isna().any():
        raise ValueError("source_cohort must not contain missing values.")
    if not np.isin(predictions["outcome"], (0, 1)).all():
        raise ValueError("Bootstrap strata require outcomes encoded as 0 and 1.")
    return list(
        zip(
            predictions["source_cohort"].tolist(),
            predictions["outcome"].astype(int).tolist(),
            strict=True,
        )
    )


def create_participant_bootstrap_plan(
    participant_ids: Iterable[Any],
    strata: Iterable[Any],
    *,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
) -> ParticipantBootstrapPlan:
    """Create reproducible stratified bootstrap samples keyed by participant ID.

    Each participant is resampled only from its own stratum, so stratum sizes
    are fixed in every replicate. IDs are put in a canonical order, so a
    reordered table produces the same samples. With one stratum this is the
    ordinary participant bootstrap.

    Parameters
    ----------
    participant_ids
        Unique participant identifiers.
    strata
        One hashable stratum label per participant, in the same order; see
        :func:`participant_bootstrap_strata`.

    Raises
    ------
    ValueError
        If IDs are empty, missing, or duplicated, strata are missing or
        misaligned, or ``n_bootstrap`` is invalid.
    """
    ids = pd.Series(list(participant_ids), dtype=object)
    labels = list(strata)
    if ids.empty:
        raise ValueError("A bootstrap plan requires at least one participant.")
    if ids.isna().any():
        raise ValueError("Bootstrap-plan participant IDs must not be missing.")
    if ids.duplicated().any():
        raise ValueError("Bootstrap-plan participant IDs must be unique.")
    if len(labels) != len(ids):
        raise ValueError(
            f"Expected one stratum per participant; got {len(labels)} strata "
            f"for {len(ids)} participants."
        )
    if pd.Series(labels, dtype=object).isna().any():
        raise ValueError("Bootstrap strata must not be missing.")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")

    order = sorted(
        range(len(ids)), key=lambda position: _canonical_key(ids.iloc[position])
    )
    ordered_ids = tuple(ids.iloc[position] for position in order)
    ordered_strata = tuple(labels[position] for position in order)
    codes = _stratum_codes(ordered_strata)

    rng = np.random.default_rng(random_state)
    indices = np.empty((n_bootstrap, len(ordered_ids)), dtype=int)
    for code in range(int(codes.max()) + 1):
        members = np.flatnonzero(codes == code)
        indices[:, members] = members[
            rng.integers(0, members.size, size=(n_bootstrap, members.size))
        ]
    return ParticipantBootstrapPlan(
        participant_ids=ordered_ids,
        strata=ordered_strata,
        indices=indices,
        random_state=int(random_state),
    )


def _validate_participant_invariants(frame: pd.DataFrame) -> None:
    identity_columns = [
        column
        for column in PARTICIPANT_CONFIGURATION_COLUMNS
        if column not in _INVARIANT_COLUMNS
    ]
    counts = frame.groupby(identity_columns, dropna=False)[
        list(_INVARIANT_COLUMNS)
    ].nunique(dropna=False)
    conflicts = counts.gt(1).any(axis=1)
    if conflicts.any():
        example = conflicts[conflicts].index[0]
        raise ValueError(
            "Outcome and demographic values must be constant for each participant "
            f"and analysis configuration; conflict found for {example}."
        )


def _source_cohorts(seed_result: Mapping[str, Any], held_out_cohort: Any) -> np.ndarray:
    """Decode each inner out-of-fold participant's training cohort from ``V_test_in``."""
    missing = [
        field for field in ("V_test_in", "cohort_locations") if field not in seed_result
    ]
    if missing:
        raise KeyError(
            f"LOCO result for cohort={held_out_cohort!r}, split='test_in' is missing "
            f"{missing}; they identify each participant's source cohort."
        )
    locations = list(seed_result["cohort_locations"])
    # Older results nest the encoder categories one level deep.
    if locations and isinstance(locations[0], (list, tuple, np.ndarray)):
        locations = list(locations[0])
    encoded = np.asarray(seed_result["V_test_in"], dtype=float)
    if encoded.ndim != 2 or encoded.shape[1] != len(locations):
        raise ValueError(
            f"V_test_in must have one column per cohort in {locations}; "
            f"got shape {encoded.shape}."
        )
    if not (np.isin(encoded, (0.0, 1.0)).all() and (encoded.sum(axis=1) == 1).all()):
        raise ValueError("V_test_in must one-hot encode exactly one cohort per row.")
    return np.asarray(locations, dtype=object)[encoded.argmax(axis=1)]


def _validate_component_frame(components: pd.DataFrame) -> None:
    _require_columns(components, COMPONENT_COLUMNS)
    if components["participant_id"].isna().any():
        raise ValueError("participant_id must not contain missing values.")
    if components["source_cohort"].isna().any():
        raise ValueError("source_cohort must not contain missing values.")
    if not np.isin(components["outcome"], (0, 1)).all():
        raise ValueError(
            "LOCO prediction components require binary outcomes encoded as 0 and 1."
        )
    thresholds = components["threshold"].to_numpy(dtype=float)
    if not np.isfinite(thresholds).all() or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("All component thresholds must be finite and lie in [0, 1].")
    _positive_class_probability(components["predicted_probability"].to_numpy())
    _validate_participant_invariants(components)

    component_key = [
        column
        for column in COMPONENT_COLUMNS
        if column not in {*_INVARIANT_COLUMNS, "predicted_probability"}
    ]
    if components.duplicated(component_key).any():
        raise ValueError(
            "Each participant, fold, seed, and configuration must be unique."
        )


def build_loco_prediction_components(
    results: Mapping[str, Any],
    *,
    diagnostic_comparison: str,
    predictor_set: str,
    weight_strategy: str,
    training_objective: str = "erm",
    selection_strategy: str = "frozen",
    threshold_strategy: str = "fixed_0.5",
    threshold: float = 0.5,
    deployment_mode: str = "ready_made",
    splits: Sequence[str] = ("test_out",),
) -> pd.DataFrame:
    """Build one row per participant, split, fold, seed, and pipeline.

    Parameters
    ----------
    results
        Raw LOCO output, either ``run_loco_cv(...)`` or its ``raw`` entry.
    diagnostic_comparison, predictor_set, weight_strategy, training_objective,
    selection_strategy, threshold_strategy, deployment_mode
        Scientific configuration labels attached unchanged to every row.
    threshold
        Group-blind probability threshold in [0, 1].
    splits
        Evaluation splits to materialize. ``test_in`` contains inner
        out-of-fold predictions; ``test_out`` contains predictions for the
        completely held-out cohort. ``source_cohort`` is the held-out cohort
        for ``test_out`` and is decoded from ``V_test_in`` for ``test_in``.

    Raises
    ------
    KeyError
        If required participant-level LOCO fields are absent.
    ValueError
        If component lengths, identities, outcomes, or probabilities are
        invalid, or ``predictor_set`` or ``weight_strategy`` contradicts the
        value a LOCO result recorded when it was fitted.
    """
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")
    if isinstance(splits, str):
        raise TypeError("splits must be a sequence, not one string.")
    splits = tuple(dict.fromkeys(splits))
    if not splits:
        raise ValueError("At least one evaluation split is required.")
    unknown_splits = sorted(set(splits).difference(ENSEMBLE_EVALUATION_SPLITS))
    if unknown_splits:
        raise ValueError(
            "Participant ensemble evaluation supports only test_in and test_out; "
            f"got {unknown_splits}."
        )

    raw_results = results.get("raw", results)
    frames: list[pd.DataFrame] = []
    labels = {"predictor_set": predictor_set, "weight_strategy": weight_strategy}

    for cohort, cohort_results in raw_results.items():
        for pipeline, seed_results in cohort_results.items():
            for seed_result in seed_results:
                # Runs record how they were fitted; a label must not contradict it.
                for field, label in labels.items():
                    if field in seed_result and seed_result[field] != label:
                        raise ValueError(
                            f"LOCO result for cohort={cohort!r}, pipeline={pipeline!r} "
                            f"was fitted with {field}={seed_result[field]!r} but is "
                            f"labeled {label!r}."
                        )
                for split in splits:
                    per_sample_fields = {
                        "participant_id": f"participant_id_{split}",
                        "outcome": f"{split}_true",
                        "age": f"age_{split}",
                        "age_group": f"age_group_{split}",
                        "sex": f"sex_{split}",
                        "fold_id": f"{split}_fold_id",
                    }
                    prediction_field = f"{split}_pred"
                    missing = [
                        field
                        for field in (
                            *per_sample_fields.values(),
                            prediction_field,
                            "seed",
                        )
                        if field not in seed_result
                    ]
                    if missing:
                        raise KeyError(
                            f"LOCO result for cohort={cohort!r}, "
                            f"pipeline={pipeline!r}, split={split!r} is missing "
                            f"{missing}. Re-run LOCO with participant metadata enabled."
                        )

                    probabilities = _positive_class_probability(
                        seed_result[prediction_field]
                    )
                    values = {
                        output_name: np.asarray(seed_result[source_name])
                        for output_name, source_name in per_sample_fields.items()
                    }
                    invalid_lengths = {
                        name: len(value)
                        for name, value in values.items()
                        if len(value) != len(probabilities)
                    }
                    if invalid_lengths:
                        raise ValueError(
                            "Participant metadata and predictions must have equal "
                            f"lengths for {split}; expected {len(probabilities)}, "
                            f"got {invalid_lengths}."
                        )

                    if split == "test_in":
                        source_cohort = _source_cohorts(seed_result, cohort)
                        if len(source_cohort) != len(probabilities):
                            raise ValueError(
                                "V_test_in and test_in predictions must have equal "
                                f"lengths; got {len(source_cohort)} and "
                                f"{len(probabilities)}."
                            )
                        if np.any(source_cohort == cohort):
                            raise ValueError(
                                f"Held-out cohort {cohort!r} appears among test_in "
                                "source cohorts."
                            )
                    else:
                        source_cohort = np.full(
                            len(probabilities), cohort, dtype=object
                        )

                    frame = pd.DataFrame(values)
                    frame = frame.assign(
                        diagnostic_comparison=diagnostic_comparison,
                        held_out_cohort=cohort,
                        source_cohort=source_cohort,
                        split=split,
                        pipeline=pipeline,
                        predictor_set=predictor_set,
                        weight_strategy=weight_strategy,
                        training_objective=training_objective,
                        selection_strategy=selection_strategy,
                        threshold_strategy=threshold_strategy,
                        threshold=float(threshold),
                        deployment_mode=deployment_mode,
                        seed=int(seed_result["seed"]),
                        predicted_probability=probabilities,
                    )
                    frames.append(frame.loc[:, COMPONENT_COLUMNS])

    if not frames:
        raise ValueError("No LOCO prediction components were supplied.")

    components = pd.concat(frames, ignore_index=True)
    _validate_component_frame(components)
    return components


def aggregate_participant_predictions(components: pd.DataFrame) -> pd.DataFrame:
    """Average fold and seed components into one ensemble probability per participant.

    Raises
    ------
    KeyError
        If a required component column is absent.
    ValueError
        If component identities are duplicated or participant metadata conflicts.
    """
    _validate_component_frame(components)

    aggregated = (
        components.groupby(
            list(PARTICIPANT_CONFIGURATION_COLUMNS), dropna=False, sort=False
        )["predicted_probability"]
        .agg(predicted_probability="mean", n_component_predictions="size")
        .reset_index()
    )
    return aggregated


THRESHOLD_SELECTION_SPLIT = "test_in"
_THRESHOLD_KEY = tuple(
    column
    for column in ANALYSIS_CONFIGURATION_COLUMNS
    if column not in {"split", "threshold_strategy", "threshold"}
)


def _selection_scores(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    outcomes = np.asarray(outcomes)
    probabilities = _positive_class_probability(probabilities)
    if len(outcomes) != len(probabilities):
        raise ValueError(
            f"Outcomes and probabilities differ in length: {len(outcomes)} and {len(probabilities)}."
        )
    if not np.isin(outcomes, (0, 1)).all():
        raise ValueError("Threshold selection requires outcomes encoded as 0 and 1.")
    if not np.any(outcomes == 1):
        raise ValueError("Threshold selection requires at least one development case.")
    return outcomes.astype(int), probabilities


def select_screening_threshold(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    target_sensitivity: float,
) -> float:
    """Return the highest threshold whose sensitivity reaches ``target_sensitivity``.

    A case is predicted when ``p > threshold``. With ``k`` the largest number of
    cases that may be missed, the threshold is the highest observed score
    strictly below the ``(k + 1)``-th lowest case score, or 0 when no score
    lies below it. Every score above that threshold and below the
    ``(k + 1)``-th case score would also be a case, so no higher threshold keeps
    the target, and specificity is the highest the target allows.

    Raises
    ------
    ValueError
        If the target is not in (0, 1], inputs are misaligned or invalid,
        there are no cases, or the target needs a case scored exactly 0 to be
        predicted, which no threshold in [0, 1] can do.
    """
    if not 0 < target_sensitivity <= 1:
        raise ValueError(
            f"target_sensitivity must lie in (0, 1], got {target_sensitivity}."
        )
    outcomes, probabilities = _selection_scores(outcomes, probabilities)
    case_scores = np.sort(probabilities[outcomes == 1])
    # Rounding guards against 0.9 * 10 evaluating to 8.999...; ties can only
    # raise sensitivity, never lower it below the target.
    max_missed = int(np.floor(round((1 - target_sensitivity) * case_scores.size, 9)))
    boundary = case_scores[max_missed]
    if boundary <= 0:
        raise ValueError(
            "target_sensitivity cannot be reached: a case scored exactly 0 is never "
            "predicted under p > threshold with a threshold in [0, 1]."
        )
    below = probabilities[probabilities < boundary]
    return float(below.max()) if below.size else 0.0


def select_balanced_threshold(outcomes: np.ndarray, probabilities: np.ndarray) -> float:
    """Return the threshold that maximizes balanced accuracy (Youden's J).

    A case is predicted when ``p > threshold``. Candidates are 0 and every
    observed score, which covers every distinct partition the rule can make.
    Balanced accuracy weights the two outcome classes equally, so the maximum
    does not depend on which class is coded positive. Ties go to the lowest
    maximizing threshold.

    Raises
    ------
    ValueError
        If inputs are misaligned or invalid, or either outcome class is absent.
    """
    outcomes, probabilities = _selection_scores(outcomes, probabilities)
    if not np.any(outcomes == 0):
        raise ValueError(
            "Balanced threshold selection requires at least one development control."
        )
    candidates = np.unique(np.concatenate([[0.0], probabilities]))
    case_scores = np.sort(probabilities[outcomes == 1])
    control_scores = np.sort(probabilities[outcomes == 0])
    sensitivity = (
        1 - np.searchsorted(case_scores, candidates, side="right") / case_scores.size
    )
    specificity = (
        np.searchsorted(control_scores, candidates, side="right") / control_scores.size
    )
    return float(candidates[np.argmax(sensitivity + specificity)])


def select_development_threshold(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    rule: OperatingPointRule,
) -> float:
    """Select a threshold from development predictions by a diagnostic comparison's rule.

    Raises
    ------
    ValueError
        As :func:`select_screening_threshold` or :func:`select_balanced_threshold`.
    """
    if rule.kind == "screening":
        assert rule.target_sensitivity is not None  # OperatingPointRule validates it
        return select_screening_threshold(
            outcomes, probabilities, rule.target_sensitivity
        )
    return select_balanced_threshold(outcomes, probabilities)


def apply_development_thresholds(
    components: pd.DataFrame,
    rule: OperatingPointRule,
    group_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set each configuration's threshold from its development predictions only.

    For every diagnostic comparison, held-out cohort, and model configuration, the
    threshold is selected by ``rule`` (see :func:`select_development_threshold`)
    from the ``test_in`` participants: inner out-of-fold predictions for the
    development cohorts, averaged over seeds. The held-out cohort never
    contributes. The threshold is then applied unchanged to every split of
    that configuration, so ``test_out`` threshold metrics are honest
    estimates, while ``test_in`` threshold metrics are in-sample for the
    threshold.

    With ``group_column`` (for example ``"sex"``), the rule is applied
    separately to each group's development participants and each held-out
    participant receives its own group's threshold. This is a group-specific
    decision rule on unchanged probabilities; ``threshold_strategy`` becomes
    ``"<rule strategy>_by_<group_column>"`` so it is never mistaken for the
    group-blind rule. A held-out group with no development participants has
    no threshold and raises.

    Returns
    -------
    tuple of pandas.DataFrame
        The components with ``threshold`` and ``threshold_strategy`` replaced,
        and one row per configuration recording the rule, the threshold, and
        its development sensitivity, specificity, and support.

    Raises
    ------
    KeyError
        If a component column is missing.
    ValueError
        If the components contain no ``test_in`` split, a configuration's (or
        group's) development predictions cannot support the rule, or
        ``group_column`` has missing values.
    """
    _validate_component_frame(components)
    key = _THRESHOLD_KEY
    strategy = rule.strategy
    if group_column is not None:
        _require_columns(components, (group_column,))
        if components[group_column].isna().any():
            raise ValueError(f"{group_column} must not contain missing values.")
        key = (*_THRESHOLD_KEY, group_column)
        strategy = f"{rule.strategy}_by_{group_column}"
    development = components.loc[components["split"].eq(THRESHOLD_SELECTION_SPLIT)]
    if development.empty:
        raise ValueError(
            "Development thresholds are selected from test_in predictions; build the "
            "components with splits including 'test_in'."
        )
    participants = (
        development.groupby(
            [*key, "participant_id", "outcome"], dropna=False, sort=False
        )["predicted_probability"]
        .mean()
        .reset_index()
    )
    rows = []
    for values, group in participants.groupby(list(key), dropna=False, sort=False):
        outcomes = group["outcome"].to_numpy(dtype=int)
        probabilities = group["predicted_probability"].to_numpy(dtype=float)
        threshold = select_development_threshold(outcomes, probabilities, rule)
        predicted = probabilities > threshold
        cases, controls = outcomes == 1, outcomes == 0
        rows.append(
            {
                **dict(zip(key, values, strict=True)),
                "threshold_strategy": strategy,
                "threshold": threshold,
                "threshold_rule": rule.kind,
                "target_sensitivity": (
                    np.nan
                    if rule.target_sensitivity is None
                    else float(rule.target_sensitivity)
                ),
                "development_sensitivity": float(predicted[cases].mean()),
                "development_specificity": (
                    float((~predicted[controls]).mean()) if controls.any() else np.nan
                ),
                "n_development_cases": int(cases.sum()),
                "n_development_controls": int(controls.sum()),
            }
        )
    thresholds = pd.DataFrame(rows)

    assigned = components.drop(columns=["threshold_strategy", "threshold"]).merge(
        thresholds[[*key, "threshold_strategy", "threshold"]],
        on=list(key),
        how="left",
        validate="many_to_one",
    )
    if assigned["threshold"].isna().any():
        missing = assigned.loc[
            assigned["threshold"].isna(), list(key)
        ].drop_duplicates()
        raise ValueError(
            "Some configurations have no development predictions to select a threshold "
            f"from: {missing.to_dict('records')[:3]}."
        )
    return assigned.loc[:, list(COMPONENT_COLUMNS)], thresholds


def score_binary_metric(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    metric: str,
    threshold: float = 0.5,
) -> float:
    """Score one binary metric, returning NaN when it is not estimable.

    Raises
    ------
    KeyError
        If ``metric`` is unknown.
    ValueError
        If arrays are misaligned, labels are not binary, probabilities are
        invalid, or ``threshold`` is outside [0, 1].
    """
    return score_binary_metrics(
        outcomes,
        probabilities,
        (metric,),
        threshold=threshold,
    )[metric]


def score_binary_metrics(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    metrics: Sequence[str],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Score binary metrics jointly, returning NaN where each is not estimable.

    Raises
    ------
    KeyError
        If a requested metric is unknown.
    ValueError
        If arrays are misaligned, labels or probabilities are invalid, or
        ``threshold`` is outside [0, 1].
    """
    outcomes = np.asarray(outcomes)
    probabilities = _positive_class_probability(probabilities)
    if len(outcomes) != len(probabilities):
        raise ValueError(
            "Outcomes and probabilities must have equal lengths; "
            f"got {len(outcomes)} and {len(probabilities)}."
        )
    if not np.isin(outcomes, (0, 1)).all():
        raise ValueError("Binary metrics require outcomes encoded as 0 and 1.")
    requested = tuple(dict.fromkeys(metrics))
    unknown = sorted(set(requested).difference(ALL_METRIC_NAMES))
    if unknown:
        raise KeyError(f"Unknown metrics: {unknown}.")
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")

    results = {metric: np.nan for metric in requested}
    if len(outcomes) == 0:
        return results

    has_cases = bool(np.any(outcomes == 1))
    has_controls = bool(np.any(outcomes == 0))
    two_class_metrics = {
        "AUROC",
        "AUPRC",
        "MCC",
        "BAcc",
        "CalibrationIntercept",
        "CalibrationSlope",
    }
    predicted_cases = probabilities > threshold
    estimable = [
        metric
        for metric in requested
        if not (
            (metric in two_class_metrics and not (has_cases and has_controls))
            or (metric in {"Sensitivity", "FNR"} and not has_cases)
            or (metric in {"Specificity", "FPR"} and not has_controls)
            or (metric == "Precision" and not predicted_cases.any())
            or (metric == "NPV" and predicted_cases.all())
        )
    ]
    if "LogLoss" in estimable and not (has_cases and has_controls):
        epsilon = np.finfo(float).eps
        clipped = np.clip(probabilities, epsilon, 1 - epsilon)
        results["LogLoss"] = float(
            -np.mean(outcomes * np.log(clipped) + (1 - outcomes) * np.log1p(-clipped))
        )
        estimable.remove("LogLoss")

    if not estimable:
        return results

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="A single label was found in 'y_true' and 'y_pred'.*",
                category=UserWarning,
            )
            values = compute_scoring_metrics(
                outcomes,
                probabilities,
                metrics=estimable,
                threshold=threshold,
            )
    except ValueError:
        if np.unique(outcomes).size < 2:
            return results
        raise
    results.update({metric: float(values[metric]) for metric in estimable})
    return results
