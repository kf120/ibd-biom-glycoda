"""Cross-fitted local recalibration of held-out LOCO predictions.

Ready-made LOCO predictions use nothing from the target cohort. A local update
refits how those predictions map to probabilities using outcomes from the
target cohort, so an updated prediction is **not** a held-out result. Updates
are therefore cross-fitted inside each held-out cohort: the cohort is split
into outcome-stratified local folds, each fold's update is fitted on the other
folds only, and the update is evaluated on that fold. No participant
contributes to both the fit and the evaluation of one update.

Two common updates are available:

``intercept_update``
    ``logit(p') = a + logit(p)``, refitting calibration-in-the-large only.
``intercept_and_slope``
    ``logit(p') = a + b * logit(p)``, also refitting the calibration slope.

``age_update`` and ``age_sex_update`` additionally correct residual age and
recorded-sex effects, with ridge shrinkage towards the identity mapping.
They target group calibration relevant to sufficiency. A common update is
monotone, so within one local fold it preserves ranking. Demographic updates
can change ranking between participants with different demographics.
Different folds receive different updates, so pooling the cohort's
cross-fitted predictions can reorder participants across folds and change
AUROC; that is a property of the adaptation procedure, not newly learned
discrimination.

Each participant keeps the ready-made configuration's threshold. Threshold
metrics for an update therefore apply that probability cut-off to locally
updated probabilities, which is a different operating procedure from the
ready-made one.

Bootstrap intervals computed from these predictions hold the cross-fitted
updates fixed, as the ready-made intervals hold the fitted ensemble fixed;
they do not include the variation from re-estimating the updates.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from ibd_biom_glycoda.evaluation.metrics import (
    PROBABILITY_EPSILON,
    _is_separated,
    _prediction_logit,
    compute_calibration_intercept,
    compute_calibration_line,
)
from ibd_biom_glycoda.evaluation.participant_predictions import (
    ANALYSIS_CONFIGURATION_COLUMNS,
    PARTICIPANT_CONFIGURATION_COLUMNS,
)

__all__ = [
    "DEFAULT_MIN_CLASS_COUNTS",
    "DEMOGRAPHIC_UPDATE_MODES",
    "LOCAL_UPDATE_MODES",
    "READY_MADE",
    "DemographicLocalUpdate",
    "LocalRecalibrationResult",
    "apply_local_update",
    "cross_fit_local_recalibration",
    "fit_demographic_update",
    "fit_local_update",
]

READY_MADE = "ready_made"
LOCAL_UPDATE_MODES = ("intercept_update", "intercept_and_slope")
DEMOGRAPHIC_UPDATE_MODES = ("age_update", "age_sex_update")
RECALIBRATION_SPLIT = "test_out"

DEFAULT_MIN_CLASS_COUNTS = {
    "intercept_update": 1,
    "intercept_and_slope": 10,
    "age_update": 20,
    "age_sex_update": 20,
}
"""Pre-specified minimum cases and minimum controls in a fitting set.

One of each makes the intercept estimable. The common slope update requires
ten per class; demographic updates require twenty. These are feasibility
rules against fits driven by a handful of participants, not precision guarantees."""

_COHORT_KEY = ("diagnostic_comparison", "held_out_cohort")
_UPDATE_KEY = tuple(
    column for column in ANALYSIS_CONFIGURATION_COLUMNS if column != "deployment_mode"
)


@dataclass(frozen=True)
class LocalRecalibrationResult:
    """Ready-made and cross-fitted locally updated predictions with their audit trail."""

    predictions: pd.DataFrame
    """One row per participant, configuration, and deployment mode. Ready-made
    rows are the input unchanged; updated rows carry ``local_fold`` and
    ``n_local_fit``. A mode is absent for a configuration whose update failed
    in any local fold, so no cohort is scored on a subset of its participants."""
    updates: pd.DataFrame
    """One row per configuration, update mode, and local fold: fitting counts,
    coefficients, and failure reason."""
    status: pd.DataFrame
    """One row per configuration and update mode: whether every fold was fitted."""
    settings: dict[str, Any]
    """Pre-specified fitting choices, recorded for provenance."""


def _validate_mode(mode: str, allowed: Sequence[str] = LOCAL_UPDATE_MODES) -> None:
    if mode not in allowed:
        raise ValueError(
            f"Unknown local update mode {mode!r}; expected one of {tuple(allowed)}."
        )


def _demographic_design(predictions: pd.DataFrame, mode: str) -> np.ndarray:
    from ibd_biom_glycoda.evaluation.subgroup_assessment import (
        residual_calibration_covariates,
    )

    frame = predictions if mode == "age_sex_update" else predictions.assign(sex="M")
    covariates = residual_calibration_covariates(frame)
    return covariates[:, : (2 if mode == "age_sex_update" else 1)]


@dataclass(frozen=True)
class DemographicLocalUpdate:
    """Fitted logit correction; age is per decade from 40 and female is F=1, M=0."""

    mode: str
    intercept: float
    slope: float
    age_effect: float
    female_effect: float
    failure_reason: str = ""

    def apply(
        self, predictions: pd.DataFrame, *, epsilon: float = PROBABILITY_EPSILON
    ) -> np.ndarray:
        """Apply the fitted correction without accessing evaluation outcomes.

        Raises
        ------
        ValueError
            If fitting failed or required demographics are missing/non-finite.
        KeyError
            If required prediction or demographic columns are absent.
        """
        if self.failure_reason:
            raise ValueError(self.failure_reason)
        if not 0 < epsilon < 0.5:
            raise ValueError("epsilon must lie strictly between 0 and 0.5.")
        probabilities = predictions["predicted_probability"].to_numpy(dtype=float)
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0) | (probabilities > 1)
        ):
            raise ValueError(
                "Predicted probabilities must be finite and lie in [0, 1]."
            )
        covariates = _demographic_design(predictions, self.mode)
        if not np.isfinite(covariates).all():
            raise ValueError("missing or invalid evaluation demographics")
        correction = covariates[:, 0] * self.age_effect
        if self.mode == "age_sex_update":
            correction = correction + covariates[:, 1] * self.female_effect
        return expit(
            self.intercept
            + self.slope * _prediction_logit(probabilities, epsilon=epsilon)
            + correction
        )


def fit_demographic_update(
    predictions: pd.DataFrame,
    mode: str,
    *,
    ridge_strength: float = 1.0,
    min_cases: int = 20,
    min_controls: int = 20,
    epsilon: float = PROBABILITY_EPSILON,
) -> DemographicLocalUpdate:
    """Fit a local age or age/sex correction of probability-scale predictions.

    Minimize summed binomial negative log likelihood plus
    ``ridge_strength / 2 * ((slope - 1)**2 + age_effect**2 + female_effect**2)``.
    The intercept is unpenalized. Age uses the residual-assessment coding:
    decades from 40; sex is F=1, M=0. The fixed positive penalty stabilizes
    small fitting sets; it is not selected using evaluation outcomes.
    Insufficient support, constant covariates, invalid demographics,
    non-convergence, or a non-positive slope return an explicit failed fit.

    Raises
    ------
    KeyError
        If required columns are absent.
    ValueError
        If the mode, ridge strength, labels, or probabilities are invalid.
    """
    _validate_mode(mode, DEMOGRAPHIC_UPDATE_MODES)
    if not np.isfinite(ridge_strength) or ridge_strength <= 0:
        raise ValueError("ridge_strength must be finite and positive.")
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must lie strictly between 0 and 0.5.")
    y = predictions["outcome"].to_numpy(dtype=float)
    p = predictions["predicted_probability"].to_numpy(dtype=float)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Local updates require outcomes encoded as 0 and 1.")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Predicted probabilities must be finite and lie in [0, 1].")
    covariates = _demographic_design(predictions, mode)

    def failed(reason: str) -> DemographicLocalUpdate:
        return DemographicLocalUpdate(mode, np.nan, np.nan, np.nan, np.nan, reason)

    if (y == 1).sum() < max(1, min_cases) or (y == 0).sum() < max(1, min_controls):
        return failed(f"fewer than {min_cases} cases or {min_controls} controls")
    if not np.isfinite(covariates).all():
        return failed("missing or invalid fitting demographics")
    if np.any(np.ptp(covariates, axis=0) == 0):
        return failed("constant requested demographic covariate")
    offset = _prediction_logit(p, epsilon=epsilon)
    design = np.column_stack([np.ones(len(y)), offset, covariates])

    def objective(delta: np.ndarray) -> tuple[float, np.ndarray]:
        logits = offset + design @ delta
        penalty = ridge_strength * delta.copy()
        penalty[0] = 0
        loss = np.logaddexp(0, logits).sum() - y @ logits + delta @ penalty / 2
        gradient = design.T @ (expit(logits) - y) + penalty
        return float(loss / len(y)), gradient / len(y)

    fitted = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 500},
    )
    if not np.isfinite(fitted.x).all() or np.max(np.abs(fitted.jac)) > 1e-6:
        return failed("demographic correction did not converge")
    if 1 + fitted.x[1] <= 0:
        return failed("non-positive slope")
    return DemographicLocalUpdate(
        mode,
        float(fitted.x[0]),
        float(1 + fitted.x[1]),
        float(fitted.x[2]),
        float(fitted.x[3]) if mode == "age_sex_update" else 0.0,
    )


def fit_local_update(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    mode: str,
    *,
    min_cases: int = 1,
    min_controls: int = 1,
    epsilon: float = PROBABILITY_EPSILON,
) -> tuple[float, float, str]:
    """Fit one local update by unpenalized maximum likelihood.

    Returns
    -------
    tuple
        ``(intercept, slope, failure_reason)``. On success the reason is ``""``;
        ``intercept_update`` always has slope 1. On failure both coefficients
        are NaN and the reason names the pre-specified rule that failed: too
        few cases or controls, predictions that separate the outcome classes,
        constant predictions, non-convergence, or a non-positive slope (which
        would reverse the ranking).

    Raises
    ------
    ValueError
        If ``mode`` is unknown or the inputs are misaligned or not binary.
    """
    _validate_mode(mode)
    outcomes = np.asarray(outcomes)
    probabilities = np.asarray(probabilities, dtype=float)
    if outcomes.shape != probabilities.shape:
        raise ValueError(
            f"Outcomes and probabilities differ in shape: {outcomes.shape} and {probabilities.shape}."
        )
    if not np.isin(outcomes, (0, 1)).all():
        raise ValueError("Local updates require outcomes encoded as 0 and 1.")
    n_cases, n_controls = int((outcomes == 1).sum()), int((outcomes == 0).sum())
    if n_cases < max(min_cases, 1) or n_controls < max(min_controls, 1):
        return (
            np.nan,
            np.nan,
            (
                f"fewer than {max(min_cases, 1)} cases or {max(min_controls, 1)} controls "
                f"({n_cases} cases, {n_controls} controls)"
            ),
        )

    if mode == "intercept_update":
        intercept = compute_calibration_intercept(
            outcomes, probabilities, epsilon=epsilon
        )
        if not np.isfinite(intercept):
            return np.nan, np.nan, "intercept did not converge"
        return float(intercept), 1.0, ""

    logits = _prediction_logit(probabilities, epsilon=epsilon)
    if np.allclose(logits, logits[0]):
        return np.nan, np.nan, "constant predictions"
    if _is_separated(outcomes, logits):
        return np.nan, np.nan, "predictions separate the outcome classes"
    intercept, slope = compute_calibration_line(
        outcomes, probabilities, epsilon=epsilon
    )
    if not (np.isfinite(intercept) and np.isfinite(slope)):
        return np.nan, np.nan, "calibration line did not converge"
    if slope <= 0:
        return np.nan, np.nan, f"non-positive slope ({slope:.3g})"
    return float(intercept), float(slope), ""


def apply_local_update(
    probabilities: np.ndarray,
    intercept: float,
    slope: float = 1.0,
    *,
    epsilon: float = PROBABILITY_EPSILON,
) -> np.ndarray:
    """Return ``expit(intercept + slope * logit(p))`` with the fitting clip applied."""
    return expit(intercept + slope * _prediction_logit(probabilities, epsilon=epsilon))


def _ready_made_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(
        set((*PARTICIPANT_CONFIGURATION_COLUMNS, "predicted_probability")).difference(
            predictions
        )
    )
    if missing:
        raise KeyError(f"Prediction table is missing columns: {missing}.")
    held_out = predictions.loc[predictions["split"].eq(RECALIBRATION_SPLIT)]
    if held_out.empty:
        raise ValueError(
            f"Local recalibration needs {RECALIBRATION_SPLIT!r} predictions; none were supplied."
        )
    modes = set(held_out["deployment_mode"])
    if modes != {READY_MADE}:
        raise ValueError(
            f"Only ready-made predictions can be updated; got deployment modes {sorted(modes)}."
        )
    if held_out.duplicated([*ANALYSIS_CONFIGURATION_COLUMNS, "participant_id"]).any():
        raise ValueError("Expected one prediction per participant and configuration.")
    if not np.isin(held_out["outcome"], (0, 1)).all():
        raise ValueError("Local recalibration requires outcomes encoded as 0 and 1.")
    probabilities = held_out["predicted_probability"].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Predicted probabilities must be finite and lie in [0, 1].")
    outcomes_per_participant = held_out.groupby([*_COHORT_KEY, "participant_id"])[
        "outcome"
    ].nunique()
    if outcomes_per_participant.gt(1).any():
        raise ValueError(
            "A participant has conflicting outcomes across configurations."
        )
    return held_out.reset_index(drop=True)


def _stratified_subsample(
    pool: pd.DataFrame,
    size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray | None, str]:
    """Draw ``size`` participants keeping the pool's case fraction, at least one per class."""
    if size > len(pool):
        return (
            None,
            f"adaptation size {size} exceeds the local fitting pool ({len(pool)})",
        )
    cases = pool.loc[pool["outcome"].eq(1), "participant_id"].to_numpy()
    controls = pool.loc[pool["outcome"].eq(0), "participant_id"].to_numpy()
    n_cases = (
        int(np.clip(round(size * len(cases) / len(pool)), 1, size - 1))
        if size > 1
        else 0
    )
    n_controls = size - n_cases
    if n_cases > len(cases) or n_controls > len(controls):
        return (
            None,
            f"adaptation size {size} needs more cases or controls than the pool holds",
        )
    chosen = np.concatenate(
        [
            rng.choice(cases, size=n_cases, replace=False),
            rng.choice(controls, size=n_controls, replace=False),
        ]
    )
    return chosen, ""


def _local_fit_sets(
    held_out: pd.DataFrame,
    n_folds: int,
    random_state: int,
    adaptation_size: int | None,
    repeat: int,
) -> dict[tuple[Any, Any], list[dict[str, Any]]]:
    """Assign local folds and fitting sets once per cohort, shared by every configuration."""
    fit_sets: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    participants = held_out.loc[
        :, [*_COHORT_KEY, "participant_id", "outcome"]
    ].drop_duplicates()
    for key, cohort in participants.groupby(list(_COHORT_KEY), sort=True):
        cohort = cohort.sort_values(
            "participant_id", key=lambda ids: ids.astype(str)
        ).reset_index(drop=True)
        smallest_class = int(
            cohort["outcome"].value_counts().reindex([0, 1], fill_value=0).min()
        )
        if smallest_class < n_folds:
            raise ValueError(
                f"Cohort {key} has {smallest_class} participants in its smaller outcome class, "
                f"too few for {n_folds} outcome-stratified local folds."
            )
        splitter = StratifiedKFold(
            n_splits=n_folds, shuffle=True, random_state=random_state
        )
        rng = np.random.default_rng([random_state, repeat, adaptation_size or 0])
        folds = []
        for fold, (fit_index, eval_index) in enumerate(
            splitter.split(cohort, cohort["outcome"])
        ):
            pool = cohort.iloc[fit_index]
            if adaptation_size is None:
                fit_ids, reason = pool["participant_id"].to_numpy(), ""
            else:
                fit_ids, reason = _stratified_subsample(pool, adaptation_size, rng)
            folds.append(
                {
                    "local_fold": fold,
                    "fit_ids": set() if fit_ids is None else set(fit_ids),
                    "eval_ids": set(cohort["participant_id"].iloc[eval_index]),
                    "sampling_failure": reason,
                }
            )
        fit_sets[key] = folds
    return fit_sets


def cross_fit_local_recalibration(
    predictions: pd.DataFrame,
    *,
    modes: Sequence[str] = LOCAL_UPDATE_MODES,
    n_folds: int = 5,
    random_state: int = 42,
    adaptation_size: int | None = None,
    min_class_counts: Mapping[str, int] | None = None,
    epsilon: float = PROBABILITY_EPSILON,
    repeat: int = 0,
    ridge_strength: float = 1.0,
) -> LocalRecalibrationResult:
    """Cross-fit local updates of ready-made held-out predictions within each cohort.

    Parameters
    ----------
    predictions
        Participant-level ensemble predictions, e.g. ``ParticipantAssessment.predictions``.
        Only ``test_out`` rows are used, and they must all be ``ready_made``.
    modes
        Common or demographic updates. Defaults retain the two common updates;
        add :data:`DEMOGRAPHIC_UPDATE_MODES` to target demographic calibration.
    n_folds
        Outcome-stratified local folds per held-out cohort. Folds are assigned
        once per diagnostic comparison and cohort from sorted participant IDs, so every
        configuration and mode uses the same folds.
    random_state
        Seed for fold assignment and adaptation subsampling.
    adaptation_size
        If given, each fold's update is fitted on this many participants drawn
        from the other folds, keeping their case fraction, instead of all of
        them. The draw is shared by every configuration. A size the pool
        cannot supply fails that fold rather than raising.
    min_class_counts
        Minimum cases and minimum controls in a fitting set, per mode;
        defaults to :data:`DEFAULT_MIN_CLASS_COUNTS`.
    repeat
        Index of the adaptation subsample draw, for repeated draws.
    ridge_strength
        Fixed positive penalty on demographic-update coefficients, towards
        identity (slope 1, demographic effects 0); intercept unpenalized.

    Raises
    ------
    KeyError
        If required columns are missing.
    ValueError
        If modes, ``n_folds``, or ``adaptation_size`` are invalid, the input
        has no ready-made ``test_out`` rows, or a cohort's smaller outcome
        class has fewer than ``n_folds`` participants.
    """
    if isinstance(modes, str):
        raise TypeError("modes must be a sequence, not one string.")
    modes = tuple(dict.fromkeys(modes))
    if not modes:
        raise ValueError("At least one local update mode is required.")
    for mode in modes:
        _validate_mode(mode, (*LOCAL_UPDATE_MODES, *DEMOGRAPHIC_UPDATE_MODES))
    if not np.isfinite(ridge_strength) or ridge_strength <= 0:
        raise ValueError("ridge_strength must be finite and positive.")
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must lie strictly between 0 and 0.5.")
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError(f"n_folds must be an integer of at least 2, got {n_folds!r}.")
    if adaptation_size is not None and (
        isinstance(adaptation_size, bool)
        or not isinstance(adaptation_size, int)
        or adaptation_size < 2
    ):
        raise ValueError(
            f"adaptation_size must be an integer of at least 2, got {adaptation_size!r}."
        )
    min_counts = {**DEFAULT_MIN_CLASS_COUNTS, **(min_class_counts or {})}

    held_out = _ready_made_predictions(predictions)
    if set(modes).intersection(DEMOGRAPHIC_UPDATE_MODES):
        columns = ["age", *(["sex"] if "age_sex_update" in modes else [])]
        for column in columns:
            counts = held_out.groupby([*_COHORT_KEY, "participant_id"])[column].nunique(
                dropna=False
            )
            if counts.gt(1).any():
                raise ValueError(
                    f"A participant has conflicting {column} across configurations."
                )
    fit_sets = _local_fit_sets(held_out, n_folds, random_state, adaptation_size, repeat)

    updated_frames, update_rows, status_rows = [], [], []
    for key, configuration in held_out.groupby(
        list(_UPDATE_KEY), dropna=False, sort=False
    ):
        provenance = dict(zip(_UPDATE_KEY, key, strict=True))
        cohort_folds = fit_sets[
            (provenance["diagnostic_comparison"], provenance["held_out_cohort"])
        ]
        by_id = configuration.set_index("participant_id", drop=False)
        for mode in modes:
            fold_frames, reasons = [], []
            for fold in cohort_folds:
                fitting = by_id.loc[by_id.index.isin(fold["fit_ids"])]
                evaluated = by_id.loc[by_id.index.isin(fold["eval_ids"])]
                age_effect, female_effect = 0.0, 0.0
                updated_probability = np.full(len(evaluated), np.nan)
                if fold["sampling_failure"]:
                    intercept, slope, reason = np.nan, np.nan, fold["sampling_failure"]
                elif mode in DEMOGRAPHIC_UPDATE_MODES:
                    fitted = fit_demographic_update(
                        fitting,
                        mode,
                        ridge_strength=ridge_strength,
                        min_cases=min_counts[mode],
                        min_controls=min_counts[mode],
                        epsilon=epsilon,
                    )
                    intercept, slope = fitted.intercept, fitted.slope
                    age_effect, female_effect = fitted.age_effect, fitted.female_effect
                    reason = fitted.failure_reason
                    if not reason:
                        covariates = _demographic_design(evaluated, mode)
                        if not np.isfinite(covariates).all():
                            reason = "missing or invalid evaluation demographics"
                        else:
                            updated_probability = fitted.apply(
                                evaluated, epsilon=epsilon
                            )
                else:
                    intercept, slope, reason = fit_local_update(
                        fitting["outcome"].to_numpy(dtype=int),
                        fitting["predicted_probability"].to_numpy(dtype=float),
                        mode,
                        min_cases=min_counts[mode],
                        min_controls=min_counts[mode],
                        epsilon=epsilon,
                    )
                    if not reason:
                        updated_probability = apply_local_update(
                            evaluated["predicted_probability"].to_numpy(dtype=float),
                            intercept,
                            slope,
                            epsilon=epsilon,
                        )
                update_rows.append(
                    {
                        **provenance,
                        "deployment_mode": mode,
                        "local_fold": fold["local_fold"],
                        "n_local_fit": len(fitting),
                        "n_local_fit_cases": int(fitting["outcome"].eq(1).sum()),
                        "n_local_fit_controls": int(fitting["outcome"].eq(0).sum()),
                        "n_local_evaluated": len(evaluated),
                        "intercept": intercept,
                        "slope": slope,
                        "age_effect_per_decade": age_effect,
                        "female_effect": female_effect,
                        "status": "failed" if reason else "fitted",
                        "failure_reason": reason,
                    }
                )
                if reason:
                    reasons.append(f"fold {fold['local_fold']}: {reason}")
                    continue
                fold_frames.append(
                    evaluated.reset_index(drop=True).assign(
                        predicted_probability=updated_probability,
                        deployment_mode=mode,
                        local_fold=fold["local_fold"],
                        n_local_fit=len(fitting),
                    )
                )
            estimable = not reasons
            status_rows.append(
                {
                    **provenance,
                    "deployment_mode": mode,
                    "n_local_folds": len(cohort_folds),
                    "n_failed_folds": len(reasons),
                    "estimable": estimable,
                    "failure_reasons": "; ".join(reasons),
                }
            )
            if estimable:
                updated_frames.extend(fold_frames)

    ready_made = held_out.assign(local_fold=pd.NA, n_local_fit=0)
    combined = pd.concat([ready_made, *updated_frames], ignore_index=True)
    combined["local_fold"] = combined["local_fold"].astype("Int64")
    combined["n_local_fit"] = combined["n_local_fit"].astype(int)
    settings = {
        "modes": modes,
        "n_folds": n_folds,
        "random_state": random_state,
        "adaptation_size": adaptation_size,
        "repeat": repeat,
        "min_class_counts": {mode: min_counts[mode] for mode in modes},
        "epsilon": epsilon,
        "split": RECALIBRATION_SPLIT,
        "fold_stratification": "outcome",
        "demographic_ridge_strength": ridge_strength,
        "demographic_penalty": "summed_logloss_plus_ridge_towards_identity",
        "age_coding": "(age_years - 40) / 10",
        "sex_coding": {"F": 1, "M": 0},
        "interval_scope": "participant_sampling_conditional_on_fitted_updates",
    }
    return LocalRecalibrationResult(
        predictions=combined,
        updates=pd.DataFrame(update_rows),
        status=pd.DataFrame(status_rows),
        settings=settings,
    )
