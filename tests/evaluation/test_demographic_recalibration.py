"""Evidence for demographic correction, leakage boundaries, and paired assessment."""

import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from ibd_biom_glycoda.evaluation.assessment import (
    AssessmentSpecification,
    ConfigurationComparisonSpec,
    assess_participant_predictions,
)
from ibd_biom_glycoda.evaluation.local_recalibration import (
    DEMOGRAPHIC_UPDATE_MODES,
    LOCAL_UPDATE_MODES,
    cross_fit_local_recalibration,
    fit_demographic_update,
)
from ibd_biom_glycoda.evaluation.participant_predictions import (
    create_participant_bootstrap_plan,
    participant_bootstrap_strata,
)
from ibd_biom_glycoda.evaluation.subgroup_assessment import (
    evaluate_configuration_comparisons,
    evaluate_subgroup_uncertainty,
)


def _predictions(n: int = 1200, seed: int = 83) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    score = rng.normal(size=n)
    age_decades = rng.uniform(-2, 3, size=n)
    female = rng.binomial(1, 0.5, size=n)
    outcome = rng.binomial(1, expit(-0.3 + 0.8 * score + age_decades - female))
    return pd.DataFrame(
        {
            "participant_id": [f"p{i:05}" for i in range(n)],
            "diagnostic_comparison": "ibd_vs_sc",
            "held_out_cohort": "UK",
            "source_cohort": "UK",
            "split": "test_out",
            "outcome": outcome,
            "age": 40 + 10 * age_decades,
            "sex": np.where(female, "F", "M"),
            "age_group": np.where(age_decades < 0, "<40", ">40"),
            "predicted_probability": expit(score),
            "pipeline": "LR+CLR",
            "predictor_set": "gp_demographic",
            "weight_strategy": "none",
            "training_objective": "erm",
            "selection_strategy": "frozen",
            "threshold_strategy": "fixed_0.5",
            "threshold": 0.5,
            "deployment_mode": "ready_made",
        }
    )


@pytest.mark.parametrize("mode", DEMOGRAPHIC_UPDATE_MODES)
def test_ridge_estimates_match_independent_statsmodels_fit(mode: str) -> None:
    frame = _predictions()
    p = frame["predicted_probability"].to_numpy()
    terms = [logit(p), (frame["age"].to_numpy() - 40) / 10]
    if mode == "age_sex_update":
        terms.append(frame["sex"].eq("F").to_numpy(dtype=float))
    design = sm.add_constant(np.column_stack(terms))
    penalty = np.full(design.shape[1], 2.0 / len(frame))
    penalty[0] = 0
    reference = sm.GLM(
        frame["outcome"], design, offset=logit(p), family=sm.families.Binomial()
    ).fit_regularized(alpha=penalty, L1_wt=0, opt_method="bfgs")

    fitted = fit_demographic_update(frame, mode, ridge_strength=2.0)

    assert not fitted.failure_reason
    actual = [fitted.intercept, fitted.slope - 1, fitted.age_effect]
    if mode == "age_sex_update":
        actual.append(fitted.female_effect)
    np.testing.assert_allclose(actual, reference.params, atol=2e-4)
    expected = expit(logit(p) + design @ reference.params)
    np.testing.assert_allclose(
        fitted.apply(frame.drop(columns="outcome")), expected, atol=5e-5
    )


def test_recovers_known_effects_and_shrinks_towards_identity() -> None:
    frame = _predictions(n=20_000)
    fitted = fit_demographic_update(frame, "age_sex_update")
    assert not fitted.failure_reason
    assert fitted.intercept == pytest.approx(-0.3, abs=0.08)
    assert fitted.slope == pytest.approx(0.8, abs=0.08)
    assert fitted.age_effect == pytest.approx(1.0, abs=0.08)
    assert fitted.female_effect == pytest.approx(-1.0, abs=0.15)
    shrunk = fit_demographic_update(frame, "age_sex_update", ridge_strength=1e7)
    assert not shrunk.failure_reason
    assert abs(shrunk.slope - 1) < 0.001
    assert abs(shrunk.age_effect) < 0.001
    assert abs(shrunk.female_effect) < 0.001


@pytest.mark.parametrize("mode", DEMOGRAPHIC_UPDATE_MODES)
def test_cross_fitted_predictions_match_other_fold_reference_fits(mode: str) -> None:
    frame = _predictions(n=500)
    result = cross_fit_local_recalibration(frame, modes=(mode,), random_state=7)
    observed = result.predictions.query("deployment_mode == @mode").set_index(
        "participant_id"
    )
    ordered = frame.sort_values("participant_id").reset_index(drop=True)
    for fold, (fit_index, evaluated_index) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=7).split(
            ordered, ordered["outcome"]
        )
    ):
        fitting = ordered.iloc[fit_index]
        evaluated = ordered.iloc[evaluated_index]
        assert set(fitting["participant_id"]).isdisjoint(evaluated["participant_id"])
        fitted = fit_demographic_update(fitting, mode)
        expected = fitted.apply(evaluated)
        actual = observed.loc[evaluated["participant_id"]]
        np.testing.assert_allclose(
            actual["predicted_probability"], expected, atol=1e-10
        )
        assert actual["local_fold"].eq(fold).all()
    shuffled = cross_fit_local_recalibration(
        frame.sample(frac=1, random_state=12), modes=(mode,), random_state=7
    )
    other = shuffled.predictions.query("deployment_mode == @mode").set_index(
        "participant_id"
    )
    np.testing.assert_allclose(
        other.loc[observed.index, "predicted_probability"],
        observed["predicted_probability"],
        atol=1e-10,
    )


def test_rewriting_evaluation_demographics_cannot_change_their_fitted_update() -> None:
    frame = _predictions(n=500)
    original = cross_fit_local_recalibration(frame, modes=DEMOGRAPHIC_UPDATE_MODES)
    target_ids = original.predictions.query(
        "deployment_mode == 'age_update' and local_fold == 0"
    )["participant_id"]
    changed = frame.copy()
    changed.loc[changed["participant_id"].isin(target_ids), "age"] += 17
    rerun = cross_fit_local_recalibration(changed, modes=DEMOGRAPHIC_UPDATE_MODES)
    coefficients = ["intercept", "slope", "age_effect_per_decade", "female_effect"]
    np.testing.assert_allclose(
        original.updates.query("local_fold == 0")[coefficients],
        rerun.updates.query("local_fold == 0")[coefficients],
        atol=1e-12,
    )
    assert not np.allclose(
        original.updates.query("local_fold != 0")["age_effect_per_decade"],
        rerun.updates.query("local_fold != 0")["age_effect_per_decade"],
    )


def test_correction_reduces_known_residual_miscalibration_on_new_patients() -> None:
    frame = _predictions(n=1000)
    result = cross_fit_local_recalibration(
        frame, modes=(*LOCAL_UPDATE_MODES, *DEMOGRAPHIC_UPDATE_MODES)
    )
    performance = evaluate_subgroup_uncertainty(
        result.predictions,
        metrics=("ResidualAgeEffect", "ResidualFemaleEffect", "LogLoss"),
        subgroup_dimensions=(),
        n_bootstrap=8,
    ).pivot(index="deployment_mode", columns="metric", values="estimate")
    assert abs(performance.loc["age_sex_update", "ResidualAgeEffect"]) < 0.2
    assert abs(performance.loc["age_sex_update", "ResidualFemaleEffect"]) < 0.25
    assert performance.loc["intercept_and_slope", "ResidualAgeEffect"] > 0.7
    assert (
        performance.loc["age_sex_update", "LogLoss"]
        < performance.loc["intercept_and_slope", "LogLoss"] - 0.08
    )


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("age", np.nan, "demographics"),
        ("age", 45, "constant"),
        ("sex", "unknown", "demographics"),
        ("sex", "F", "constant"),
    ],
)
def test_failed_modes_remain_visible_without_partial_participant_scoring(
    column: str,
    value: object,
    reason: str,
) -> None:
    frame = _predictions(n=200).assign(**{column: value})
    result = cross_fit_local_recalibration(
        frame, modes=("intercept_update", "age_sex_update")
    )
    failed = result.status.query("deployment_mode == 'age_sex_update'")
    assert not failed["estimable"].any()
    assert failed["failure_reasons"].str.contains(reason).all()
    assert set(result.predictions["deployment_mode"]) == {
        "ready_made",
        "intercept_update",
    }


def test_age_only_update_does_not_require_recorded_sex() -> None:
    frame = _predictions(n=200).assign(sex=np.nan)
    result = cross_fit_local_recalibration(frame, modes=("age_update",))
    assert result.status["estimable"].all()


def test_subgroup_changes_share_full_cohort_resamples_and_match_manual_logloss() -> (
    None
):
    frame = _predictions(n=500)
    result = cross_fit_local_recalibration(frame, modes=("age_sex_update",))
    specification = AssessmentSpecification(
        metrics=("LogLoss", "Brier"),
        subgroup_dimensions=("sex",),
        n_bootstrap=60,
        configuration_comparisons=(
            ConfigurationComparisonSpec(
                "deployment_mode",
                "ready_made",
                subgroup_dimensions=("sex",),
            ),
        ),
    )
    assessment = assess_participant_predictions(result.predictions, specification)
    changes = assessment.configuration_comparisons
    assert changes["bootstrap_plan_fingerprint"].nunique() == 1
    row = changes.query(
        "subgroup_dimension == 'sex' and subgroup == 'F' and metric == 'LogLoss'"
    ).iloc[0]
    updated = (
        result.predictions.query("deployment_mode == 'age_sex_update'")
        .set_index("participant_id")
        .loc[frame["participant_id"]]
    )
    mask = frame["sex"].eq("F").to_numpy()
    y = frame["outcome"].to_numpy()
    candidate = updated["predicted_probability"].to_numpy()
    reference = frame["predicted_probability"].to_numpy()
    expected = log_loss(y[mask], candidate[mask]) - log_loss(y[mask], reference[mask])
    assert row["estimate_candidate_minus_reference"] == pytest.approx(expected)
    plan = create_participant_bootstrap_plan(
        frame["participant_id"],
        participant_bootstrap_strata(frame),
        n_bootstrap=60,
        random_state=42,
    )
    draws = [
        log_loss(y[mask], candidate[mask], sample_weight=weights[mask])
        - log_loss(y[mask], reference[mask], sample_weight=weights[mask])
        for weights in plan.counts
    ]
    assert row["bootstrap_standard_error"] == pytest.approx(np.std(draws, ddof=1))
    assert row["n"] == mask.sum()


def test_paired_comparisons_reject_conflicting_demographics() -> None:
    frame = _predictions(n=200)
    candidate = frame.assign(deployment_mode="age_update", age=frame["age"] + 1)
    with pytest.raises(ValueError, match="conflicting age"):
        evaluate_configuration_comparisons(
            pd.concat([frame, candidate], ignore_index=True),
            comparison_column="deployment_mode",
            reference_value="ready_made",
            subgroup_dimensions=("sex",),
            n_bootstrap=5,
        )


def test_sparse_calibration_replicates_remain_invalid_in_paired_changes() -> None:
    frame = _predictions(n=30)
    frame["sex"] = "M"
    frame.loc[:4, "sex"] = "F"
    frame.loc[:4, "outcome"] = [1, 0, 0, 0, 0]
    candidate = frame.assign(
        deployment_mode="intercept_update",
        predicted_probability=expit(logit(frame["predicted_probability"]) + 0.3),
    )
    plan = create_participant_bootstrap_plan(
        frame["participant_id"],
        participant_bootstrap_strata(frame),
        n_bootstrap=100,
    )
    ordered = plan.align(frame)
    female_case = ordered["sex"].eq("F") & ordered["outcome"].eq(1)
    female_control = ordered["sex"].eq("F") & ordered["outcome"].eq(0)
    valid = (plan.counts[:, female_case].sum(axis=1) > 0) & (
        plan.counts[:, female_control].sum(axis=1) > 0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        compared = evaluate_configuration_comparisons(
            pd.concat([frame, candidate], ignore_index=True),
            comparison_column="deployment_mode",
            reference_value="ready_made",
            subgroup_dimensions=("sex",),
            metrics=("CalibrationIntercept",),
            n_bootstrap=100,
        )
    row = compared.query("subgroup_dimension == 'sex' and subgroup == 'F'").iloc[0]
    assert row["n_valid_bootstrap"] == valid.sum() < 100
    assert row["valid_bootstrap_fraction"] == pytest.approx(valid.mean())
