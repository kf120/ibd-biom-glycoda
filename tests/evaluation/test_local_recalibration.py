"""Tests for cross-fitted local recalibration of held-out predictions."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold

from ibd_biom_glycoda.evaluation.assessment import (
    AssessmentSpecification,
    ConfigurationComparisonSpec,
    assess_participant_predictions,
)
from ibd_biom_glycoda.evaluation.local_recalibration import (
    LOCAL_UPDATE_MODES,
    READY_MADE,
    apply_local_update,
    cross_fit_local_recalibration,
    fit_local_update,
)
from ibd_biom_glycoda.evaluation.metrics import compute_calibration_line
from ibd_biom_glycoda.evaluation.participant_predictions import score_binary_metrics

# Ready-made predictions in each cohort are miscalibrated by a known line:
# true logit = intercept + slope * predicted logit.
COHORT_MISCALIBRATION = {"UK": (1.0, 0.6), "NL": (-0.8, 1.0)}
COHORT_SIZES = {"UK": 400, "NL": 300}


def _cohort_predictions(cohort, n, intercept, slope, rng):
    predicted_logit = rng.normal(0.0, 1.5, n)
    outcomes = rng.binomial(1, expit(intercept + slope * predicted_logit))
    return pd.DataFrame(
        {
            "participant_id": [f"{cohort}{i:04d}" for i in range(n)],
            "diagnostic_comparison": "ibd_vs_sc",
            "held_out_cohort": cohort,
            "source_cohort": cohort,
            "split": "test_out",
            "outcome": outcomes,
            "age": rng.integers(18, 80, n),
            "sex": rng.choice(["F", "M"], n),
            "predicted_probability": expit(predicted_logit),
        }
    ).assign(age_group=lambda frame: np.where(frame["age"] < 40, "<40", ">40"))


@pytest.fixture
def predictions():
    """Two pipelines per cohort; the second is a monotone distortion of the first."""
    rng = np.random.default_rng(0)
    base = pd.concat(
        [
            _cohort_predictions(
                cohort, COHORT_SIZES[cohort], *COHORT_MISCALIBRATION[cohort], rng
            )
            for cohort in COHORT_MISCALIBRATION
        ],
        ignore_index=True,
    )
    labels = {
        "predictor_set": "gp_demographic",
        "weight_strategy": "none",
        "training_objective": "erm",
        "selection_strategy": "frozen",
        "threshold_strategy": "fixed_0.5",
        "threshold": 0.5,
        "deployment_mode": READY_MADE,
        "n_component_predictions": 25,
    }
    second = base.assign(
        predicted_probability=expit(0.5 * logit(base["predicted_probability"]) + 0.3)
    )
    return pd.concat(
        [
            base.assign(pipeline="LR+CLR", **labels),
            second.assign(pipeline="XB+CLR", **labels),
        ],
        ignore_index=True,
    )


class TestFitLocalUpdate:
    def test_intercept_update_matches_an_offset_logistic_fit(self, predictions):
        cohort = predictions.query("pipeline == 'LR+CLR' and held_out_cohort == 'NL'")
        y, p = cohort["outcome"].to_numpy(), cohort["predicted_probability"].to_numpy()

        intercept, slope, reason = fit_local_update(y, p, "intercept_update")

        reference = sm.GLM(
            y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=logit(p)
        ).fit()
        assert reason == ""
        assert slope == 1.0
        assert intercept == pytest.approx(reference.params[0], abs=1e-6)

    def test_intercept_and_slope_matches_a_logistic_calibration_fit(self, predictions):
        cohort = predictions.query("pipeline == 'LR+CLR' and held_out_cohort == 'UK'")
        y, p = cohort["outcome"].to_numpy(), cohort["predicted_probability"].to_numpy()

        intercept, slope, reason = fit_local_update(y, p, "intercept_and_slope")

        reference = sm.Logit(y, sm.add_constant(logit(p))).fit(disp=0)
        assert reason == ""
        assert (intercept, slope) == pytest.approx(tuple(reference.params), abs=1e-6)
        assert (intercept, slope) == pytest.approx(compute_calibration_line(y, p))

    def test_recovers_a_known_miscalibration_in_a_large_sample(self):
        rng = np.random.default_rng(1)
        predicted_logit = rng.normal(0.0, 1.5, 50_000)
        y = rng.binomial(1, expit(0.7 + 0.5 * predicted_logit))

        intercept, slope, _ = fit_local_update(
            y, expit(predicted_logit), "intercept_and_slope"
        )

        assert intercept == pytest.approx(0.7, abs=0.05)
        assert slope == pytest.approx(0.5, abs=0.03)

    @pytest.mark.parametrize(
        ("outcomes", "probabilities", "mode", "kwargs", "reason"),
        [
            (
                [1, 1, 1],
                [0.2, 0.5, 0.7],
                "intercept_update",
                {},
                "fewer than 1 cases or 1 controls",
            ),
            (
                [0, 1, 0, 1],
                [0.2, 0.5, 0.3, 0.7],
                "intercept_and_slope",
                {"min_cases": 3},
                "fewer than 3 cases",
            ),
            (
                [0, 0, 1, 1],
                [0.1, 0.2, 0.7, 0.8],
                "intercept_and_slope",
                {},
                "separate the outcome classes",
            ),
            (
                [0, 1, 0, 1],
                [0.4, 0.4, 0.4, 0.4],
                "intercept_and_slope",
                {},
                "constant predictions",
            ),
            (
                [1, 0, 1, 0, 0, 1],
                [0.1, 0.9, 0.2, 0.8, 0.3, 0.85],
                "intercept_and_slope",
                {},
                "non-positive slope",
            ),
        ],
    )
    def test_failures_are_reported_with_their_rule(
        self, outcomes, probabilities, mode, kwargs, reason
    ):
        intercept, slope, failure = fit_local_update(
            np.array(outcomes), np.array(probabilities), mode, **kwargs
        )

        assert np.isnan(intercept) and np.isnan(slope)
        assert reason in failure

    def test_rejects_unknown_modes_and_non_binary_outcomes(self):
        with pytest.raises(ValueError, match="Unknown local update mode"):
            fit_local_update(np.array([0, 1]), np.array([0.2, 0.8]), "isotonic")
        with pytest.raises(ValueError, match="encoded as 0 and 1"):
            fit_local_update(np.array([0, 2]), np.array([0.2, 0.8]), "intercept_update")


def test_apply_local_update_is_identity_at_zero_one_and_monotone():
    p = np.array([0.05, 0.3, 0.5, 0.9])

    np.testing.assert_allclose(apply_local_update(p, 0.0, 1.0), p)
    updated = apply_local_update(p, -1.2, 0.7)
    assert np.all(np.diff(updated) > 0)
    np.testing.assert_allclose(logit(updated), -1.2 + 0.7 * logit(p))


class TestCrossFitLocalRecalibration:
    def test_every_update_is_fitted_on_other_local_folds_only(self, predictions):
        """Independent recomputation: fixed folds from sorted IDs, fit elsewhere, apply here."""
        result = cross_fit_local_recalibration(predictions, n_folds=5, random_state=7)

        for cohort, frame in predictions.query("pipeline == 'LR+CLR'").groupby(  # noqa: B007 (read by query)
            "held_out_cohort"
        ):
            frame = frame.sort_values("participant_id").reset_index(drop=True)
            folds = StratifiedKFold(5, shuffle=True, random_state=7).split(
                frame, frame["outcome"]
            )
            for fold, (fit_index, eval_index) in enumerate(folds):
                fitting, evaluated = frame.iloc[fit_index], frame.iloc[eval_index]
                assert set(fitting["participant_id"]).isdisjoint(
                    evaluated["participant_id"]
                )
                for mode in LOCAL_UPDATE_MODES:
                    intercept, slope, _ = fit_local_update(
                        fitting["outcome"].to_numpy(),
                        fitting["predicted_probability"].to_numpy(),
                        mode,
                    )
                    expected = apply_local_update(
                        evaluated["predicted_probability"].to_numpy(), intercept, slope
                    )
                    observed = (
                        result.predictions.query(
                            "pipeline == 'LR+CLR' and held_out_cohort == @cohort and deployment_mode == @mode"
                        )
                        .set_index("participant_id")
                        .loc[evaluated["participant_id"]]
                    )
                    np.testing.assert_allclose(
                        observed["predicted_probability"], expected, rtol=1e-10
                    )
                    assert set(observed["local_fold"]) == {fold}
                    assert set(observed["n_local_fit"]) == {len(fitting)}

    def test_updates_never_use_the_evaluated_participants(self, predictions):
        """Metamorphic: rewriting fold 0's predictions leaves fold 0's updates unchanged.

        Fold 0's updates are fitted on folds 1-4 only, whose rows are
        untouched, while every other fold's fit includes fold 0 and must move.
        Outcomes are left alone so the fold assignment cannot change.
        """
        cohort = predictions.query(
            "pipeline == 'LR+CLR' and held_out_cohort == 'UK'"
        ).copy()
        reference = cross_fit_local_recalibration(cohort, n_folds=5, random_state=3)
        updated = reference.predictions.query("deployment_mode == 'intercept_update'")
        fold_zero = updated.loc[updated["local_fold"] == 0, "participant_id"]

        rewritten = cohort.copy()
        rewritten.loc[
            rewritten["participant_id"].isin(fold_zero), "predicted_probability"
        ] = 0.5
        rerun = cross_fit_local_recalibration(rewritten, n_folds=5, random_state=3)

        fold_zero_updates = reference.updates.query("local_fold == 0").set_index(
            "deployment_mode"
        )[["intercept", "slope"]]
        rerun_updates = rerun.updates.query("local_fold == 0").set_index(
            "deployment_mode"
        )[["intercept", "slope"]]
        pd.testing.assert_frame_equal(fold_zero_updates, rerun_updates)
        other_folds = reference.updates.query("local_fold != 0")
        assert not np.allclose(
            other_folds["intercept"],
            rerun.updates.query("local_fold != 0")["intercept"],
        )

    def test_folds_are_shared_by_every_configuration(self, predictions):
        result = cross_fit_local_recalibration(predictions)

        folds = result.predictions.query(
            "deployment_mode == 'intercept_update'"
        ).pivot_table(index="participant_id", columns="pipeline", values="local_fold")
        assert folds["LR+CLR"].equals(folds["XB+CLR"])

    def test_ready_made_rows_are_returned_unchanged(self, predictions):
        result = cross_fit_local_recalibration(predictions)

        ready = result.predictions.query("deployment_mode == @READY_MADE")
        pd.testing.assert_frame_equal(
            ready.drop(columns=["local_fold", "n_local_fit"]).reset_index(drop=True),
            predictions.reset_index(drop=True),
        )
        assert ready["local_fold"].isna().all()
        assert ready["n_local_fit"].eq(0).all()

    def test_each_mode_has_one_prediction_per_participant(self, predictions):
        result = cross_fit_local_recalibration(predictions)

        counts = result.predictions.groupby(["pipeline", "deployment_mode"]).size()
        assert counts.to_dict() == {
            (pipeline, mode): sum(COHORT_SIZES.values())
            for pipeline in ("LR+CLR", "XB+CLR")
            for mode in ("intercept_and_slope", "intercept_update", READY_MADE)
        }
        assert result.status["estimable"].all()
        assert (
            result.updates.eval("n_local_fit + n_local_evaluated")
            .groupby(result.updates["held_out_cohort"])
            .first()
            .to_dict()
            == COHORT_SIZES
        )

    def test_updates_correct_the_known_miscalibration(self, predictions):
        result = cross_fit_local_recalibration(
            predictions.query("pipeline == 'LR+CLR'")
        )

        for (_, mode), frame in result.predictions.groupby(
            ["held_out_cohort", "deployment_mode"]
        ):
            scores = score_binary_metrics(
                frame["outcome"].to_numpy(),
                frame["predicted_probability"].to_numpy(),
                ("CalibrationIntercept", "CalibrationSlope"),
            )
            if mode == READY_MADE:
                # The simulated cohorts are miscalibrated before updating.
                assert (
                    abs(scores["CalibrationIntercept"]) > 0.5
                    or abs(scores["CalibrationSlope"] - 1) > 0.3
                )
                continue
            assert abs(scores["CalibrationIntercept"]) < 0.35
            if mode == "intercept_and_slope":
                assert scores["CalibrationSlope"] == pytest.approx(1.0, abs=0.25)

    def test_an_intercept_update_preserves_ranking_within_each_fold(self, predictions):
        result = cross_fit_local_recalibration(predictions)
        updated = result.predictions.query("deployment_mode == 'intercept_update'")
        ready = result.predictions.query("deployment_mode == @READY_MADE")

        merged = updated.merge(
            ready, on=["participant_id", "pipeline"], suffixes=("", "_ready")
        )
        for _, fold in merged.groupby(["pipeline", "local_fold", "held_out_cohort"]):
            order = np.argsort(
                fold["predicted_probability_ready"].to_numpy(), kind="stable"
            )
            assert np.all(np.diff(fold["predicted_probability"].to_numpy()[order]) >= 0)

    def test_failed_updates_are_reported_and_withheld_from_predictions(
        self, predictions
    ):
        result = cross_fit_local_recalibration(
            predictions, min_class_counts={"intercept_and_slope": 10_000}
        )

        assert "intercept_and_slope" not in set(result.predictions["deployment_mode"])
        failed = result.status.query("deployment_mode == 'intercept_and_slope'")
        assert not failed["estimable"].any()
        assert failed["n_failed_folds"].eq(5).all()
        assert failed["failure_reasons"].str.contains("fewer than 10000 cases").all()
        assert result.status.query("deployment_mode == 'intercept_update'")[
            "estimable"
        ].all()

    def test_test_in_rows_are_ignored(self, predictions):
        with_test_in = pd.concat(
            [predictions, predictions.assign(split="test_in")], ignore_index=True
        )

        result = cross_fit_local_recalibration(with_test_in)

        assert set(result.predictions["split"]) == {"test_out"}

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"n_folds": 1}, "n_folds must be an integer of at least 2"),
            ({"n_folds": 500}, "too few for 500 outcome-stratified local folds"),
            ({"modes": ("isotonic",)}, "Unknown local update mode"),
            ({"modes": ()}, "At least one local update mode"),
            (
                {"adaptation_size": 1},
                "adaptation_size must be an integer of at least 2",
            ),
        ],
    )
    def test_rejects_invalid_settings(self, predictions, kwargs, message):
        with pytest.raises(ValueError, match=message):
            cross_fit_local_recalibration(predictions, **kwargs)

    def test_rejects_predictions_that_are_already_updated(self, predictions):
        with pytest.raises(ValueError, match="Only ready-made predictions"):
            cross_fit_local_recalibration(
                predictions.assign(deployment_mode="intercept_update")
            )

    def test_is_deterministic(self, predictions):
        first = cross_fit_local_recalibration(
            predictions, adaptation_size=40, random_state=5
        )
        second = cross_fit_local_recalibration(
            predictions, adaptation_size=40, random_state=5
        )

        pd.testing.assert_frame_equal(first.predictions, second.predictions)


class TestAdaptationSize:
    def test_each_fold_is_fitted_on_the_requested_number_of_participants(
        self, predictions
    ):
        result = cross_fit_local_recalibration(predictions, adaptation_size=40)

        assert result.updates["n_local_fit"].eq(40).all()
        assert result.updates["n_local_fit_cases"].between(1, 39).all()
        assert result.settings["adaptation_size"] == 40

    def test_the_adaptation_draw_is_shared_by_every_configuration(self, predictions):
        result = cross_fit_local_recalibration(
            predictions, adaptation_size=40, modes=("intercept_update",)
        )

        counts = result.updates.pivot_table(
            index=["held_out_cohort", "local_fold"],
            columns="pipeline",
            values="n_local_fit_cases",
        )
        assert counts["LR+CLR"].equals(counts["XB+CLR"])

    def test_a_size_beyond_the_fitting_pool_fails_that_cohort(self, predictions):
        result = cross_fit_local_recalibration(predictions, adaptation_size=300)

        status = result.status.set_index(
            ["pipeline", "held_out_cohort", "deployment_mode"]
        )["estimable"]
        assert status.xs("UK", level="held_out_cohort").all()
        assert not status.xs("NL", level="held_out_cohort").any()
        assert (
            result.updates.query("held_out_cohort == 'NL'")["failure_reason"]
            .str.contains("exceeds the local fitting pool")
            .all()
        )


def test_updated_predictions_are_assessed_against_ready_made_on_shared_draws(
    predictions,
):
    result = cross_fit_local_recalibration(predictions.query("pipeline == 'LR+CLR'"))
    specification = AssessmentSpecification(
        metrics=("LogLoss", "CalibrationIntercept"),
        subgroup_dimensions=("sex",),
        configuration_comparisons=(
            ConfigurationComparisonSpec("deployment_mode", READY_MADE),
        ),
        n_bootstrap=50,
    )

    assessment = assess_participant_predictions(result.predictions, specification)

    assert assessment.generalization_gaps.empty
    overall = assessment.subgroup_performance.query("subgroup_dimension == 'overall'")
    assert set(overall["deployment_mode"]) == {READY_MADE, *LOCAL_UPDATE_MODES}
    comparison = assessment.configuration_comparisons.query(
        "held_out_cohort == 'UK' and candidate_value == 'intercept_update' and metric == 'LogLoss'"
    ).iloc[0]
    estimates = overall.query(
        "held_out_cohort == 'UK' and metric == 'LogLoss'"
    ).set_index("deployment_mode")["estimate"]
    assert comparison["estimate_candidate_minus_reference"] == pytest.approx(
        estimates["intercept_update"] - estimates[READY_MADE]
    )
    assert comparison["n_participants_paired"] == COHORT_SIZES["UK"]
