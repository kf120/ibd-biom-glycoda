"""Tests for participant-level subgroup and disparity assessment."""

import numpy as np
import pandas as pd
import pytest

import ibd_biom_glycoda.evaluation.subgroup_assessment as subgroup_assessment
from ibd_biom_glycoda.evaluation.participant_predictions import (
    create_participant_bootstrap_plan,
    participant_bootstrap_strata,
    score_binary_metrics,
)
from ibd_biom_glycoda.evaluation.subgroup_assessment import (
    evaluate_configuration_comparisons,
    evaluate_subgroup_uncertainty,
)


@pytest.fixture
def predictions() -> pd.DataFrame:
    outcomes = np.tile([0, 1], 4)
    return pd.DataFrame(
        {
            "participant_id": [f"p{i}" for i in range(8)],
            "diagnostic_comparison": "ibd_vs_sc",
            "held_out_cohort": "UK",
            "source_cohort": "UK",
            "split": "test_out",
            "outcome": outcomes,
            "age": [30, 31, 32, 33, 50, 51, 52, 53],
            "age_group": ["<40"] * 4 + [">40"] * 4,
            "sex": ["F", "F", "M", "M"] * 2,
            "pipeline": "LR+CLR",
            "predictor_set": "gp_demographic",
            "weight_strategy": "none",
            "training_objective": "erm",
            "selection_strategy": "frozen",
            "threshold_strategy": "fixed_0.5",
            "threshold": 0.5,
            "deployment_mode": "ready_made",
            "predicted_probability": [0.1, 0.9, 0.2, 0.8, 0.4, 0.6, 0.3, 0.7],
            "n_component_predictions": 10,
        }
    )


def test_subgroup_uncertainty_adds_overall_intervals_and_provenance(predictions):
    result = evaluate_subgroup_uncertainty(
        predictions,
        metrics=["Brier"],
        n_bootstrap=50,
        random_state=23,
    )

    assert len(result) == 10
    overall = result.loc[result["subgroup_dimension"].eq("overall")].iloc[0]
    assert overall["subgroup"] == "All"
    assert overall["estimate"] == pytest.approx(0.075)
    assert overall["ci_low"] <= overall["estimate"] <= overall["ci_high"]
    assert result["bootstrap_random_state"].eq(23).all()
    assert result["bootstrap_method"].eq("cohort_outcome_stratified_participant").all()
    assert result["bootstrap_standard_error_method"].eq("bootstrap_replicate_sd").all()
    assert result["confidence_level"].eq(0.95).all()
    assert result["bootstrap_plan_fingerprint"].nunique() == 1

    plan = create_participant_bootstrap_plan(
        predictions["participant_id"],
        participant_bootstrap_strata(predictions),
        n_bootstrap=50,
        random_state=23,
    )
    aligned = plan.align(predictions)
    squared_errors = (
        aligned["outcome"].to_numpy() - aligned["predicted_probability"].to_numpy()
    ) ** 2
    expected_standard_error = np.array(
        [squared_errors[indices].mean() for indices in plan.indices]
    ).std(ddof=1)
    assert overall["bootstrap_standard_error"] == pytest.approx(expected_standard_error)


def test_subgroup_uncertainty_scores_metrics_jointly_and_reuses_identical_masks(
    predictions, monkeypatch
):
    original = subgroup_assessment.score_bootstrap_sample
    calls: list[tuple[tuple[str, ...], tuple[int, int]]] = []

    def counting_scorer(outcomes, probabilities, counts, metrics, threshold, **kwargs):
        calls.append((tuple(metrics), counts.shape))
        return original(outcomes, probabilities, counts, metrics, threshold, **kwargs)

    monkeypatch.setattr(subgroup_assessment, "score_bootstrap_sample", counting_scorer)
    result = evaluate_subgroup_uncertainty(
        predictions,
        metrics=("Brier", "Sensitivity", "Specificity"),
        subgroup_dimensions=("cohort",),
        n_bootstrap=4,
    )

    # The single cohort has the overall mask, so every metric and replicate is
    # scored in one call.
    assert len(result) == 6
    assert calls == [(("Brier", "Sensitivity", "Specificity"), (4, 8))]


def test_subgroup_uncertainty_is_invariant_to_participant_order(predictions):
    first = evaluate_subgroup_uncertainty(
        predictions,
        metrics=["Brier"],
        n_bootstrap=50,
        random_state=23,
    ).sort_values(["subgroup_dimension", "subgroup"])
    second = evaluate_subgroup_uncertainty(
        predictions.sample(frac=1, random_state=8),
        metrics=["Brier"],
        n_bootstrap=50,
        random_state=23,
    ).sort_values(["subgroup_dimension", "subgroup"])

    pd.testing.assert_frame_equal(
        first.reset_index(drop=True), second.reset_index(drop=True)
    )


def test_configuration_comparison_is_paired_and_reports_exclusions(predictions):
    reference = predictions.assign(
        predictor_set="demographic",
        predicted_probability=[0.4, 0.6] * 4,
    ).iloc[:-1]
    combined = pd.concat([predictions, reference], ignore_index=True)

    result = evaluate_configuration_comparisons(
        combined,
        comparison_column="predictor_set",
        reference_value="demographic",
        candidate_values=["gp_demographic"],
        metrics=["Brier"],
        n_bootstrap=50,
        random_state=4,
    ).iloc[0]

    assert result["estimate_candidate_minus_reference"] < 0
    assert result["n_participants_candidate"] == 8
    assert result["n_participants_reference"] == 7
    assert result["n_participants_paired"] == 7
    assert result["n_dropped_candidate"] == 1
    assert result["n_dropped_reference"] == 0
    assert result["bootstrap_random_state"] == 4
    assert len(result["bootstrap_plan_fingerprint"]) == 64


def test_adjustment_strata_follow_the_prespecified_age_bands_and_sex():
    frame = pd.DataFrame(
        {
            "age": [29.9, 30, 39.9, 40, 59.9, 60, 30, np.nan, 45],
            "sex": ["F", "F", "F", "F", "F", "F", "M", "F", None],
        }
    )

    codes = subgroup_assessment.covariate_adjustment_strata(frame)

    assert subgroup_assessment.COVARIATE_ADJUSTMENT_AGE_EDGES == (30, 40, 50, 60)
    assert codes[0] != codes[1] and codes[1] == codes[2]
    assert codes[2] != codes[3] and codes[4] != codes[5]
    assert codes[1] != codes[6]
    assert codes[7] == codes[8] == -1
    assert len(set(codes[:7])) == 6


def _stratum_confounded_predictions(seed=0, n=300):
    """Risk rises with age band; the reference model sees the age band alone."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(20, 70, n)
    sex = rng.choice(["F", "M"], n)
    band = np.digitize(age, (30, 40, 50, 60))
    outcome = rng.binomial(1, 0.15 + 0.15 * band)
    informative = np.clip(
        0.2 + 0.1 * band + 0.3 * (outcome - 0.5) + rng.normal(0, 0.1, n), 0, 1
    )
    base = {
        "participant_id": [f"p{i:03d}" for i in range(n)],
        "diagnostic_comparison": "ibd_vs_hc",
        "held_out_cohort": "IT",
        "source_cohort": "IT",
        "split": "test_out",
        "outcome": outcome,
        "age": age,
        "age_group": np.where(age < 40, "<40", ">40"),
        "sex": sex,
        "pipeline": "LR+CLR",
        "weight_strategy": "none",
        "training_objective": "erm",
        "selection_strategy": "frozen",
        "threshold_strategy": "fixed_0.5",
        "threshold": 0.5,
        "deployment_mode": "ready_made",
        "n_component_predictions": 10,
    }
    return pd.concat(
        [
            pd.DataFrame(
                {**base, "predictor_set": "gp", "predicted_probability": informative}
            ),
            pd.DataFrame(
                {
                    **base,
                    "predictor_set": "demographic",
                    "predicted_probability": 0.15 + 0.15 * band.astype(float),
                }
            ),
        ],
        ignore_index=True,
    )


def test_adjusted_auroc_is_assessed_with_intervals_overall_and_by_subgroup():
    predictions = _stratum_confounded_predictions()

    result = evaluate_subgroup_uncertainty(
        predictions,
        metrics=[
            "AUROC",
            "AdjustedAUROC",
            "CovariateAUROCGap",
            "AdjustedAUROCCoverage",
        ],
        subgroup_dimensions=["age_sex"],
        n_bootstrap=100,
        random_state=3,
    )

    demographic = result.loc[
        result["predictor_set"].eq("demographic")
        & result["subgroup_dimension"].eq("overall")
    ].set_index("metric")
    assert demographic.loc["AUROC", "estimate"] > 0.65
    assert demographic.loc["AdjustedAUROC", "estimate"] == pytest.approx(0.5)
    assert demographic.loc["AdjustedAUROCCoverage", "estimate"] == 1.0
    informative = result.loc[
        result["predictor_set"].eq("gp") & result["subgroup_dimension"].eq("overall")
    ].set_index("metric")
    assert informative.loc["AdjustedAUROC", "estimate"] > 0.8
    assert informative.loc["AdjustedAUROC", "n_valid_bootstrap"] == 100
    assert set(result["subgroup_dimension"]) == {"overall", "age_sex"}


def test_residual_covariates_are_age_decades_from_forty_and_a_female_indicator():
    frame = pd.DataFrame({"age": [40, 60, 25, np.nan], "sex": ["F", "M", "X", "F"]})

    covariates = subgroup_assessment.residual_calibration_covariates(frame)

    np.testing.assert_allclose(covariates[:2], [[0.0, 1.0], [2.0, 0.0]])
    assert np.isnan(covariates[2, 1]) and np.isnan(covariates[3, 0])


def test_residual_age_effect_flags_an_age_association_the_model_missed():
    rng = np.random.default_rng(4)
    n = 1_500
    age = rng.uniform(20, 70, n)
    z = rng.normal(0, 1.2, n)
    outcome = rng.binomial(1, 1 / (1 + np.exp(-(z + 0.5 * (age - 40) / 10))))
    predictions = pd.DataFrame(
        {
            "participant_id": [f"p{i:04d}" for i in range(n)],
            "diagnostic_comparison": "ibd_vs_hc",
            "held_out_cohort": "IT",
            "source_cohort": "IT",
            "split": "test_out",
            "outcome": outcome,
            "age": age,
            "age_group": np.where(age < 40, "<40", ">40"),
            "sex": rng.choice(["F", "M"], n),
            "pipeline": "LR+CLR",
            "predictor_set": "gp",
            "weight_strategy": "none",
            "training_objective": "erm",
            "selection_strategy": "frozen",
            "threshold_strategy": "fixed_0.5",
            "threshold": 0.5,
            "deployment_mode": "ready_made",
            "predicted_probability": 1 / (1 + np.exp(-z)),
            "n_component_predictions": 10,
        }
    )

    result = evaluate_subgroup_uncertainty(
        predictions,
        metrics=["ResidualAgeEffect", "ResidualFemaleEffect"],
        subgroup_dimensions=["sex"],
        n_bootstrap=100,
        random_state=3,
    ).set_index(["subgroup_dimension", "subgroup", "metric"])

    age_effect = result.loc[("overall", "All", "ResidualAgeEffect")]
    assert age_effect["estimate"] == pytest.approx(0.5, abs=0.15)
    assert age_effect["ci_low"] > 0
    female_effect = result.loc[("overall", "All", "ResidualFemaleEffect")]
    assert female_effect["ci_low"] < 0 < female_effect["ci_high"]
    # Within one sex the female indicator is constant, so its effect is not identifiable.
    assert np.isnan(result.loc[("sex", "F", "ResidualFemaleEffect"), "estimate"])
    assert np.isfinite(result.loc[("sex", "F", "ResidualAgeEffect"), "estimate"])


def test_paired_comparison_of_adjusted_auroc_uses_each_participant_stratum():
    predictions = _stratum_confounded_predictions(seed=1)

    result = evaluate_configuration_comparisons(
        predictions,
        comparison_column="predictor_set",
        reference_value="demographic",
        metrics=["AUROC", "AdjustedAUROC"],
        n_bootstrap=100,
        random_state=3,
    ).set_index("metric")

    adjusted = result.loc["AdjustedAUROC"]
    assert adjusted["reference_estimate"] == pytest.approx(0.5)
    assert adjusted["estimate_candidate_minus_reference"] == pytest.approx(
        adjusted["candidate_estimate"] - 0.5
    )
    assert adjusted["ci_low"] > 0
    # Crude AUROC credits the reference with the age-band signal; adjustment does not.
    assert (
        result.loc["AUROC", "estimate_candidate_minus_reference"]
        < adjusted["estimate_candidate_minus_reference"]
    )


def test_comparison_does_not_pair_different_threshold_strategies(predictions):
    combined = pd.concat(
        [
            predictions.assign(threshold_strategy="screening", threshold=0.25),
            predictions.assign(predictor_set="demographic"),
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError, match=r"Reference predictor_set=.demographic. is absent"
    ):
        evaluate_configuration_comparisons(
            combined,
            comparison_column="predictor_set",
            reference_value="demographic",
            metrics=["Sensitivity"],
            n_bootstrap=20,
        )


def _two_configuration_predictions(seed=0, n=240):
    """Unweighted and weighted predictions for one cohort, sex-shifted scores."""
    rng = np.random.default_rng(seed)
    outcome = rng.integers(0, 2, n)
    sex = rng.choice(["F", "M"], n)
    age = rng.uniform(20, 70, n)
    base = pd.DataFrame(
        {
            "participant_id": [f"p{i}" for i in range(n)],
            "diagnostic_comparison": "ibd_vs_sc",
            "held_out_cohort": "UK",
            "source_cohort": "UK",
            "split": "test_out",
            "outcome": outcome,
            "age": age,
            "age_group": np.where(age < 40, "<40", ">40"),
            "sex": sex,
            "pipeline": "LR+CLR",
            "predictor_set": "gp_demographic",
            "training_objective": "erm",
            "selection_strategy": "frozen",
            "threshold_strategy": "sensitivity_0.90_development",
            "deployment_mode": "ready_made",
            "n_component_predictions": 25,
        }
    )
    logit = 1.5 * (outcome - 0.5) + rng.normal(0, 1, n)
    female = sex == "F"
    reference = base.assign(
        weight_strategy="none",
        threshold=0.45,
        predicted_probability=1 / (1 + np.exp(-(logit - 0.8 * female))),
    )
    candidate = base.assign(
        weight_strategy="disease_age_sex_equalized",
        threshold=0.40,
        predicted_probability=1 / (1 + np.exp(-(logit - 0.3 * female))),
    )
    return pd.concat([reference, candidate], ignore_index=True)


def _gap_changes(predictions, **kwargs):
    settings = {
        "comparison_column": "weight_strategy",
        "reference_value": "none",
        "contrasts": [("sex", "F", "M"), ("age", "<40", ">40")],
        "metrics": ("FNR", "FPR", "AUROC"),
        "n_bootstrap": 300,
    }
    settings.update(kwargs)
    return subgroup_assessment.evaluate_subgroup_gap_changes(predictions, **settings)


class TestEvaluateSubgroupGapChanges:
    def test_interval_comes_from_explicitly_resampled_shared_participants(self):
        predictions = _two_configuration_predictions()
        n_bootstrap = 200
        row = _gap_changes(
            predictions,
            metrics=("FNR",),
            contrasts=[("sex", "F", "M")],
            n_bootstrap=n_bootstrap,
            interval_method="percentile",
        ).iloc[0]

        reference = predictions.query("weight_strategy == 'none'")
        plan = create_participant_bootstrap_plan(
            reference["participant_id"],
            participant_bootstrap_strata(reference),
            n_bootstrap=n_bootstrap,
            random_state=42,
        )
        sides = {
            arm: plan.align(predictions.query("weight_strategy == @arm"))
            for arm in ("none", "disease_age_sex_equalized")
        }

        def fnr_gap(frame, threshold):
            cases = frame["outcome"].to_numpy() == 1
            missed = frame["predicted_probability"].to_numpy() <= threshold
            female = frame["sex"].to_numpy() == "F"
            return missed[cases & female].mean() - missed[cases & ~female].mean()

        replicates = np.array(
            [
                fnr_gap(sides["disease_age_sex_equalized"].iloc[draw], 0.40)
                - fnr_gap(sides["none"].iloc[draw], 0.45)
                for draw in plan.indices
            ]
        )
        assert row["bootstrap_standard_error"] == pytest.approx(replicates.std(ddof=1))
        assert row["n_valid_bootstrap"] == n_bootstrap

    def test_swapping_candidate_and_reference_negates_every_change(self):
        predictions = _two_configuration_predictions()
        forward = _gap_changes(predictions, interval_method="percentile")
        backward = _gap_changes(
            predictions,
            reference_value="disease_age_sex_equalized",
            interval_method="percentile",
        )
        keys = ["subgroup_dimension", "metric"]
        merged = forward.merge(backward, on=keys, suffixes=("", "_swapped"))

        for column in ("estimate_gap_change", "first_change", "second_change"):
            np.testing.assert_allclose(merged[column], -merged[f"{column}_swapped"])
        np.testing.assert_allclose(merged["ci_low"], -merged["ci_high_swapped"])

    def test_identical_predictions_give_zero_change(self):
        predictions = _two_configuration_predictions()
        candidate = predictions["weight_strategy"].ne("none")
        reference_rows = predictions.loc[~candidate]
        predictions.loc[candidate, "predicted_probability"] = reference_rows[
            "predicted_probability"
        ].to_numpy()
        predictions.loc[candidate, "threshold"] = 0.45

        result = _gap_changes(predictions, metrics=("FNR", "AUROC"))

        np.testing.assert_allclose(result["estimate_gap_change"], 0.0)
        np.testing.assert_allclose(result["first_change"], 0.0)

    def test_uses_only_participants_present_in_both_configurations(self):
        predictions = _two_configuration_predictions()
        dropped = predictions.index[
            predictions["weight_strategy"].ne("none")
            & predictions["participant_id"].isin(["p0", "p1", "p2"])
        ]
        result = _gap_changes(predictions.drop(index=dropped), metrics=("FNR",))

        assert set(result["n_participants_paired"]) == {237}

    def test_unknown_group_raises(self):
        with pytest.raises(KeyError, match="absent"):
            _gap_changes(
                _two_configuration_predictions(), contrasts=[("sex", "F", "X")]
            )

    def test_missing_reference_can_be_skipped_explicitly(self):
        predictions = _two_configuration_predictions()
        extra = predictions.query("weight_strategy == 'none'").assign(
            pipeline="XB+CLR", weight_strategy="disease_age_sex_equalized"
        )
        predictions = pd.concat([predictions, extra], ignore_index=True)

        with pytest.raises(ValueError, match="Reference"):
            _gap_changes(predictions)
        with pytest.raises(ValueError, match="Reference"):
            evaluate_configuration_comparisons(
                predictions,
                comparison_column="weight_strategy",
                reference_value="none",
                metrics=("FNR",),
                n_bootstrap=20,
            )
        gaps = _gap_changes(predictions, skip_missing_reference=True)
        comparisons = evaluate_configuration_comparisons(
            predictions,
            comparison_column="weight_strategy",
            reference_value="none",
            metrics=("FNR",),
            n_bootstrap=20,
            skip_missing_reference=True,
        )
        assert set(gaps["pipeline"]) == set(comparisons["pipeline"]) == {"LR+CLR"}

    def test_missing_reference_raises(self):
        with pytest.raises(ValueError, match="Reference"):
            _gap_changes(
                _two_configuration_predictions(),
                reference_value="disease_age_sex_sqrt",
                candidate_values=["disease_age_sex_equalized"],
            )


def _score(frame, metrics):
    """Independent point estimates at the frame's own threshold."""
    return score_binary_metrics(
        frame["outcome"].to_numpy(),
        frame["predicted_probability"].to_numpy(),
        list(metrics),
        threshold=float(frame["threshold"].iloc[0]),
    )


def test_comparison_scores_each_configuration_at_its_own_threshold(predictions):
    """Differential check against separately scored configurations."""
    candidate = predictions.assign(threshold=0.25, threshold_strategy="screening")
    reference = predictions.assign(
        predictor_set="demographic",
        threshold=0.65,
        threshold_strategy="screening",
        predicted_probability=predictions["predicted_probability"][::-1].to_numpy(),
    )
    combined = pd.concat([candidate, reference], ignore_index=True)

    result = evaluate_configuration_comparisons(
        combined,
        comparison_column="predictor_set",
        reference_value="demographic",
        metrics=["Sensitivity", "FPR"],
        n_bootstrap=50,
        random_state=0,
    ).set_index("metric")
    separate = {
        "candidate": _score(candidate, ["Sensitivity", "FPR"]),
        "reference": _score(reference, ["Sensitivity", "FPR"]),
    }

    for metric in ("Sensitivity", "FPR"):
        assert result.loc[metric, "candidate_estimate"] == pytest.approx(
            separate["candidate"][metric]
        )
        assert result.loc[metric, "reference_estimate"] == pytest.approx(
            separate["reference"][metric]
        )
    assert result["operating_point"].eq("configuration_specific").all()
    assert result["threshold_candidate"].eq(0.25).all()
    assert result["threshold_reference"].eq(0.65).all()


def test_gap_change_point_estimates_match_separately_scored_groups():
    predictions = _two_configuration_predictions()
    result = _gap_changes(predictions)

    for row in result.itertuples():
        for side, arm in (("reference", "none"), ("candidate", row.candidate_value)):
            frame = predictions.loc[predictions["weight_strategy"].eq(arm)]
            column = "sex" if row.first_group in ("F", "M") else "age_group"
            first = _score(frame.loc[frame[column].eq(row.first_group)], [row.metric])[
                row.metric
            ]
            second = _score(
                frame.loc[frame[column].eq(row.second_group)], [row.metric]
            )[row.metric]
            assert getattr(row, f"first_{side}") == pytest.approx(first)
            assert getattr(row, f"second_{side}") == pytest.approx(second)
            assert getattr(row, f"gap_{side}") == pytest.approx(first - second)
        assert row.estimate_gap_change == pytest.approx(
            row.first_change - row.second_change
        )
        assert row.abs_gap_change == pytest.approx(
            abs(row.gap_candidate) - abs(row.gap_reference)
        )
    assert set(result["threshold_candidate"]) == {0.40}
    assert set(result["threshold_reference"]) == {0.45}
