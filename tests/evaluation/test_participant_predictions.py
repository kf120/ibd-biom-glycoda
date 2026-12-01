"""Tests for participant-level LOCO prediction assessment."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.data.diagnostic_comparisons import (
    BALANCED_OPERATING_POINT,
    SCREENING_OPERATING_POINT,
)
from ibd_biom_glycoda.evaluation.metrics import compute_scoring_metrics
from ibd_biom_glycoda.evaluation.participant_predictions import (
    ParticipantBootstrapPlan,
    aggregate_participant_predictions,
    apply_development_thresholds,
    build_loco_prediction_components,
    create_participant_bootstrap_plan,
    participant_bootstrap_strata,
    score_binary_metric,
    score_binary_metrics,
    select_balanced_threshold,
    select_screening_threshold,
)
from ibd_biom_glycoda.evaluation.subgroup_assessment import (
    evaluate_generalization_gaps,
)


def test_joint_binary_scorer_matches_separate_metric_kernels_at_threshold_ties():
    outcomes = np.array([0, 1, 0, 1, 0, 1])
    probabilities = np.array([0.1, 0.5, 0.5, 0.9, 0.7, 0.2])
    metrics = (
        "AUROC",
        "AUPRC",
        "LogLoss",
        "Brier",
        "CalibrationIntercept",
        "CalibrationSlope",
        "MCC",
        "BAcc",
        "Sensitivity",
        "Specificity",
        "FPR",
        "FNR",
        "Precision",
        "NPV",
        "MCR",
    )

    joint = score_binary_metrics(outcomes, probabilities, metrics, threshold=0.5)
    separate = {
        metric: float(
            compute_scoring_metrics(
                outcomes,
                probabilities,
                metrics=(metric,),
                threshold=0.5,
            )[metric]
        )
        for metric in metrics
    }

    assert joint == pytest.approx(separate)


def test_joint_binary_scorer_preserves_metric_specific_one_class_rules():
    result = score_binary_metrics(
        np.array([0, 0]),
        np.array([0.1, 0.8]),
        ("AUROC", "Sensitivity", "Specificity", "LogLoss", "Brier"),
    )

    assert np.isnan(result["AUROC"])
    assert np.isnan(result["Sensitivity"])
    assert result["Specificity"] == pytest.approx(0.5)
    assert result["LogLoss"] == pytest.approx(-np.log([0.9, 0.2]).mean())
    assert result["Brier"] == pytest.approx((0.1**2 + 0.8**2) / 2)


def _seed_result(seed: int, offset: float = 0.0) -> dict:
    probabilities = np.array([0.2, 0.8, 0.3, 0.7]) + offset
    test_in_probabilities = np.array([0.1, 0.9, 0.2, 0.8]) + offset
    return {
        "participant_id_test_in": np.array(["i1", "i2", "i3", "i4"]),
        "test_in_true": np.array([0, 1, 0, 1]),
        "age_test_in": np.array([30, 31, 50, 51]),
        "age_group_test_in": np.array(["<40", "<40", ">40", ">40"]),
        "sex_test_in": np.array(["F", "M", "F", "M"]),
        "test_in_fold_id": np.array([1, 1, 2, 2]),
        "test_in_pred": np.column_stack(
            [1 - test_in_probabilities, test_in_probabilities]
        ),
        "V_test_in": np.eye(2)[[0, 0, 1, 1]],
        "cohort_locations": ["IT", "US"],
        "participant_id_test_out": np.array(["p1", "p2", "p1", "p2"]),
        "test_out_true": np.array([0, 1, 0, 1]),
        "age_test_out": np.array([32, 51, 32, 51]),
        "age_group_test_out": np.array(["<40", ">40", "<40", ">40"]),
        "sex_test_out": np.array(["F", "M", "F", "M"]),
        "test_out_fold_id": np.array([1, 1, 2, 2]),
        "test_out_pred": np.column_stack([1 - probabilities, probabilities]),
        "seed": seed,
    }


@pytest.fixture
def components() -> pd.DataFrame:
    raw = {"UK": {"LR+CLR": [_seed_result(1), _seed_result(2, offset=0.05)]}}
    return build_loco_prediction_components(
        raw,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
    )


def test_build_components_preserves_identity_and_provenance(components):
    assert len(components) == 8
    assert set(components["participant_id"]) == {"p1", "p2"}
    assert set(components["seed"]) == {1, 2}
    assert set(components["fold_id"]) == {1, 2}
    assert components["diagnostic_comparison"].eq("ibd_vs_sc").all()
    assert components["held_out_cohort"].eq("UK").all()
    assert components["split"].eq("test_out").all()


def test_build_and_aggregate_both_generalization_splits():
    raw = {"UK": {"LR+CLR": [_seed_result(1), _seed_result(2, offset=0.05)]}}
    components = build_loco_prediction_components(
        raw,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        splits=("test_in", "test_out"),
    )

    predictions = aggregate_participant_predictions(components)
    test_in = predictions.loc[predictions["split"].eq("test_in")]
    test_out = predictions.loc[predictions["split"].eq("test_out")]

    assert len(test_in) == 4
    assert test_in["n_component_predictions"].eq(2).all()
    assert len(test_out) == 2
    assert test_out["n_component_predictions"].eq(4).all()


def test_source_cohort_is_held_out_cohort_or_decoded_training_cohort():
    raw = {"UK": {"LR+CLR": [_seed_result(1)]}}
    components = build_loco_prediction_components(
        raw,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        splits=("test_in", "test_out"),
    )

    source = components.drop_duplicates("participant_id").set_index("participant_id")[
        "source_cohort"
    ]
    assert source.to_dict() == {
        "i1": "IT",
        "i2": "IT",
        "i3": "US",
        "i4": "US",
        "p1": "UK",
        "p2": "UK",
    }


@pytest.mark.parametrize(
    ("encoded", "locations", "error", "match"),
    [
        (np.eye(2)[[0, 0, 1, 1]], ["IT", "UK"], ValueError, "Held-out cohort"),
        (np.zeros((4, 2)), ["IT", "US"], ValueError, "one-hot"),
        (np.eye(3)[[0, 0, 1, 1]], ["IT", "US"], ValueError, "one column per cohort"),
        (None, ["IT", "US"], KeyError, "V_test_in"),
    ],
)
def test_source_cohort_decoding_rejects_inconsistent_encodings(
    encoded, locations, error, match
):
    seed_result = _seed_result(1) | {"cohort_locations": locations}
    if encoded is None:
        del seed_result["V_test_in"]
    else:
        seed_result["V_test_in"] = encoded

    with pytest.raises(error, match=match):
        build_loco_prediction_components(
            {"UK": {"LR+CLR": [seed_result]}},
            diagnostic_comparison="ibd_vs_sc",
            predictor_set="gp_demographic",
            weight_strategy="none",
            splits=("test_in",),
        )


def test_stratified_plan_fixes_stratum_sizes_but_not_subgroup_sizes():
    strata = [("UK", 0)] * 30 + [("UK", 1)] * 10 + [("US", 0)] * 5 + [("US", 1)] * 15
    younger = np.arange(len(strata)) % 3 == 0
    plan = create_participant_bootstrap_plan(
        [f"p{i:02d}" for i in range(len(strata))],
        strata,
        n_bootstrap=500,
        random_state=4,
    )

    for label in set(strata):
        members = np.array([stratum == label for stratum in plan.strata])
        assert (plan.counts[:, members].sum(axis=1) == members.sum()).all()
    subgroup_sizes = plan.counts[:, younger].sum(axis=1)
    assert subgroup_sizes.std() > 0


def test_one_stratum_reproduces_the_ordinary_participant_bootstrap():
    ids = [f"p{i}" for i in range(12)]
    plan = create_participant_bootstrap_plan(
        ids, ["all"] * len(ids), n_bootstrap=40, random_state=8
    )

    expected = np.random.default_rng(8).integers(0, len(ids), size=(40, len(ids)))
    np.testing.assert_array_equal(plan.indices, expected)


def test_plan_rejects_draws_across_strata():
    with pytest.raises(ValueError, match="within its participant's stratum"):
        ParticipantBootstrapPlan(
            participant_ids=("a", "b"),
            strata=(0, 1),
            indices=np.array([[1, 1]]),
            random_state=0,
        )


def test_jackknife_padding_places_non_members_at_the_estimate():
    plan = create_participant_bootstrap_plan(
        ["a", "b", "c", "d"], [0, 0, 1, 1], n_bootstrap=2
    )
    selected = np.array([True, False, True, False])

    padded = plan.pad_jackknife(np.array([0.1, 0.3]), 0.2, selected)

    np.testing.assert_allclose(padded, [0.1, 0.2, 0.3, 0.2])
    samples = plan.split_by_stratum(padded)
    np.testing.assert_allclose(samples[0], [0.1, 0.2])
    np.testing.assert_allclose(samples[1], [0.3, 0.2])


def test_ensemble_metric_is_not_an_average_of_component_metrics():
    components = pd.DataFrame(
        {
            "participant_id": ["p1", "p2", "p1", "p2"],
            "outcome": [0, 1, 0, 1],
            "predicted_probability": [0.1, 0.9, 0.4, 0.6],
            "fold_id": [1, 1, 2, 2],
        }
    )
    ensemble_probabilities = (
        components.groupby(["participant_id", "outcome"], sort=False)[
            "predicted_probability"
        ]
        .mean()
        .reset_index()
    )
    ensemble = score_binary_metric(
        ensemble_probabilities["outcome"].to_numpy(),
        ensemble_probabilities["predicted_probability"].to_numpy(),
        "LogLoss",
    )
    component_mean = np.mean(
        [
            score_binary_metric(
                fold["outcome"].to_numpy(),
                fold["predicted_probability"].to_numpy(),
                "LogLoss",
            )
            for _, fold in components.groupby("fold_id")
        ]
    )

    assert ensemble != pytest.approx(component_mean)


def test_generalization_gap_uses_ensemble_metrics_and_participant_bootstrap():
    raw = {"UK": {"LR+CLR": [_seed_result(1), _seed_result(2, offset=0.05)]}}
    components = build_loco_prediction_components(
        raw,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        splits=("test_in", "test_out"),
    )

    first = evaluate_generalization_gaps(
        components,
        metrics=("AUROC", "LogLoss"),
        subgroup_dimensions=(),
        n_bootstrap=100,
        random_state=11,
    )
    second = evaluate_generalization_gaps(
        components.sample(frac=1, random_state=3),
        metrics=("AUROC", "LogLoss"),
        subgroup_dimensions=(),
        n_bootstrap=100,
        random_state=11,
    )

    pd.testing.assert_frame_equal(first, second)
    auroc = first.loc[first["metric"].eq("AUROC")].iloc[0]
    log_loss = first.loc[first["metric"].eq("LogLoss")].iloc[0]
    assert auroc["generalization_gap"] == pytest.approx(
        auroc["reference_estimate"] - auroc["comparison_estimate"]
    )
    assert log_loss["generalization_gap"] == pytest.approx(
        log_loss["comparison_estimate"] - log_loss["reference_estimate"]
    )
    assert (
        first["bootstrap_method"]
        .eq("independent_cohort_outcome_stratified_participant")
        .all()
    )
    assert first["n_valid_bootstrap"].between(1, 100).all()


@pytest.fixture
def generalization_components() -> pd.DataFrame:
    raw = {"UK": {"LR+CLR": [_seed_result(1), _seed_result(2, offset=0.05)]}}
    return build_loco_prediction_components(
        raw,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        splits=("test_in", "test_out"),
    )


def test_generalization_gap_compares_equally_sized_seed_ensembles(
    generalization_components,
):
    gaps = evaluate_generalization_gaps(
        generalization_components,
        metrics=("LogLoss",),
        subgroup_dimensions=(),
        n_bootstrap=20,
    )
    row = gaps.iloc[0]

    held_out = generalization_components.loc[
        generalization_components["split"].eq("test_out")
    ]
    fold_ensembles = held_out.groupby(["fold_id", "participant_id", "outcome"])[
        "predicted_probability"
    ].mean()
    per_fold_log_loss = [
        score_binary_metric(
            fold.index.get_level_values("outcome").to_numpy(),
            fold.to_numpy(),
            "LogLoss",
        )
        for _, fold in fold_ensembles.groupby(level="fold_id")
    ]
    full_ensemble = held_out.groupby(["participant_id", "outcome"])[
        "predicted_probability"
    ].mean()
    full_ensemble_log_loss = score_binary_metric(
        full_ensemble.index.get_level_values("outcome").to_numpy(),
        full_ensemble.to_numpy(),
        "LogLoss",
    )

    assert row["comparison_estimate"] == pytest.approx(np.mean(per_fold_log_loss))
    assert row["comparison_estimate"] != pytest.approx(full_ensemble_log_loss)
    assert row["n_seeds_per_ensemble"] == 2
    assert row["reference_ensemble_members"] == 1
    assert row["comparison_ensemble_members"] == 2


def test_generalization_gap_rejects_splits_ensembled_over_different_seeds(
    generalization_components,
):
    unmatched = generalization_components.loc[
        ~(
            generalization_components["split"].eq("test_in")
            & generalization_components["seed"].eq(2)
        )
    ]

    with pytest.raises(ValueError, match="same seeds"):
        evaluate_generalization_gaps(
            unmatched, metrics=("AUROC",), subgroup_dimensions=(), n_bootstrap=5
        )


def test_aggregate_predictions_is_identity_preserving_and_order_invariant(components):
    expected = aggregate_participant_predictions(components).sort_values(
        "participant_id"
    )
    shuffled = components.sample(frac=1, random_state=17)
    observed = aggregate_participant_predictions(shuffled).sort_values("participant_id")

    pd.testing.assert_frame_equal(
        observed.reset_index(drop=True), expected.reset_index(drop=True)
    )
    np.testing.assert_allclose(expected["predicted_probability"], [0.275, 0.775])
    assert expected["n_component_predictions"].eq(4).all()


def test_aggregate_predictions_rejects_conflicting_outcomes(components):
    conflicting = components.copy()
    conflicting.loc[0, "outcome"] = 1

    with pytest.raises(ValueError, match="must be constant"):
        aggregate_participant_predictions(conflicting)


@pytest.mark.parametrize(
    "metric",
    [
        "AUROC",
        "AUPRC",
        "MCC",
        "BAcc",
        "CalibrationIntercept",
        "CalibrationSlope",
        "Sensitivity",
        "FNR",
    ],
)
def test_metrics_requiring_cases_or_both_classes_are_nan_when_undefined(metric):
    result = score_binary_metric(
        np.array([0, 0]), np.array([0.1, 0.2]), metric, threshold=0.5
    )

    assert np.isnan(result)


@pytest.mark.parametrize("metric", ["Brier", "LogLoss", "Specificity", "FPR", "MCR"])
def test_defined_metrics_remain_available_in_one_class_samples(metric):
    result = score_binary_metric(
        np.array([0, 0]), np.array([0.1, 0.2]), metric, threshold=0.5
    )

    assert np.isfinite(result)


def test_predictive_values_are_nan_when_prediction_denominator_is_empty():
    outcomes = np.array([0, 1])

    assert np.isnan(score_binary_metric(outcomes, np.array([0.1, 0.2]), "Precision"))
    assert np.isnan(score_binary_metric(outcomes, np.array([0.8, 0.9]), "NPV"))


# ---------------------------------------------------------------------------
# Development-selected screening thresholds
# ---------------------------------------------------------------------------

COHORTS = ("NL", "UK", "US")


def test_screening_threshold_known_answer():
    outcomes = np.array([1] * 10 + [0] * 5)
    probabilities = np.r_[np.linspace(0.1, 1.0, 10), [0.05, 0.15, 0.5, 0.6, 0.95]]

    threshold = select_screening_threshold(outcomes, probabilities, 0.90)

    # One case may be missed, so the boundary is the second-lowest case (0.2);
    # the highest score below it is the control at 0.15.
    assert threshold == pytest.approx(0.15)
    assert (probabilities[outcomes == 1] > threshold).mean() == pytest.approx(0.9)


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("target", [0.80, 0.90, 0.95, 1.0])
def test_screening_threshold_is_the_highest_that_reaches_the_target(seed, target):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 60))
    outcomes = rng.integers(0, 2, size=n)
    outcomes[0] = 1
    # Coarse rounding forces ties, including ties between cases and controls;
    # scores of exactly 0 are covered by their own test.
    probabilities = np.clip(
        np.round(rng.beta(2, 2, size=n), int(rng.integers(1, 3))), 0.01, 1
    )

    threshold = select_screening_threshold(outcomes, probabilities, target)

    cases = probabilities[outcomes == 1]
    assert (cases > threshold).mean() >= target - 1e-12
    assert threshold == 0.0 or threshold in probabilities
    higher = np.unique(probabilities[probabilities > threshold])
    if higher.size:
        assert (cases > higher[0]).mean() < target


def test_screening_threshold_keeps_every_case_tied_at_the_boundary():
    outcomes = np.array([1, 1, 1, 1, 0, 0])
    probabilities = np.array([0.3, 0.3, 0.3, 0.9, 0.1, 0.3])

    threshold = select_screening_threshold(outcomes, probabilities, 0.75)

    assert threshold == pytest.approx(0.1)
    assert (probabilities[outcomes == 1] > threshold).all()


@pytest.mark.parametrize(
    "outcomes, probabilities, target, match",
    [
        ([0, 0], [0.1, 0.2], 0.9, "at least one development case"),
        ([0, 1], [0.1, 0.2], 0.0, "target_sensitivity"),
        ([0, 2], [0.1, 0.2], 0.9, "encoded as 0 and 1"),
        ([0, 1, 1], [0.1, 0.2], 0.9, "differ in length"),
        ([0, 1, 1], [0.1, 0.0, 0.4], 1.0, "scored exactly 0"),
    ],
)
def test_screening_threshold_rejects_invalid_inputs(
    outcomes, probabilities, target, match
):
    with pytest.raises(ValueError, match=match):
        select_screening_threshold(np.array(outcomes), np.array(probabilities), target)


def _screening_seed_result(seed: int, held_out: str, rng: np.random.Generator) -> dict:
    development = [cohort for cohort in COHORTS if cohort != held_out]
    n_in, n_out = 40, 20
    # Outcomes are participant properties, fixed across seeds; scores vary.
    outcome_rng = np.random.default_rng(COHORTS.index(held_out))
    in_outcomes = outcome_rng.integers(0, 2, size=n_in)
    out_outcomes = outcome_rng.integers(0, 2, size=n_out)
    in_probabilities = np.clip(0.3 * in_outcomes + rng.uniform(0.1, 0.6, n_in), 0, 1)
    out_probabilities = np.clip(0.3 * out_outcomes + rng.uniform(0.1, 0.6, n_out), 0, 1)
    source = np.array(development)[np.arange(n_in) % 2]
    return {
        "participant_id_test_in": np.array([f"{held_out}-dev{i}" for i in range(n_in)]),
        "test_in_true": in_outcomes,
        "age_test_in": np.full(n_in, 45),
        "age_group_test_in": np.full(n_in, ">40"),
        "sex_test_in": np.array(["F", "M"] * (n_in // 2)),
        "test_in_fold_id": np.arange(n_in) % 2 + 1,
        "test_in_pred": np.column_stack([1 - in_probabilities, in_probabilities]),
        "V_test_in": np.array([[float(c == s) for c in COHORTS] for s in source]),
        "cohort_locations": list(COHORTS),
        "participant_id_test_out": np.array([f"{held_out}{i}" for i in range(n_out)]),
        "test_out_true": out_outcomes,
        "age_test_out": np.full(n_out, 45),
        "age_group_test_out": np.full(n_out, ">40"),
        "sex_test_out": np.array(["F", "M"] * (n_out // 2)),
        "test_out_fold_id": np.ones(n_out, dtype=int),
        "test_out_pred": np.column_stack([1 - out_probabilities, out_probabilities]),
        "seed": seed,
    }


@pytest.fixture
def screening_components() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    raw = {
        cohort: {
            "LR+CLR": [_screening_seed_result(seed, cohort, rng) for seed in (1, 2)]
        }
        for cohort in ("UK", "US")
    }
    return build_loco_prediction_components(
        raw,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        splits=("test_in", "test_out"),
    )


def test_screening_thresholds_come_from_development_predictions_only(
    screening_components,
):
    assigned, thresholds = apply_development_thresholds(
        screening_components, SCREENING_OPERATING_POINT
    )

    for _, row in thresholds.iterrows():
        development = aggregate_participant_predictions(
            screening_components.loc[
                screening_components["held_out_cohort"].eq(row["held_out_cohort"])
                & screening_components["split"].eq("test_in")
            ]
        )
        expected = select_screening_threshold(
            development["outcome"].to_numpy(),
            development["predicted_probability"].to_numpy(),
            0.90,
        )
        assert row["threshold"] == expected
        assert row["development_sensitivity"] >= 0.90
    assert assigned["threshold_strategy"].eq(SCREENING_OPERATING_POINT.strategy).all()
    assert set(thresholds["held_out_cohort"]) == {"UK", "US"}


def test_held_out_outcomes_and_predictions_cannot_move_the_threshold(
    screening_components,
):
    """Metamorphic leakage check: rewriting test_out leaves every threshold unchanged."""
    _, original = apply_development_thresholds(
        screening_components, SCREENING_OPERATING_POINT
    )
    rewritten = screening_components.copy()
    held_out = rewritten["split"].eq("test_out")
    rewritten.loc[held_out, "predicted_probability"] = (
        1 - rewritten.loc[held_out, "predicted_probability"]
    )
    # Flip outcomes participant-consistently so the component invariants still hold.
    rewritten.loc[held_out, "outcome"] = 1 - rewritten.loc[held_out, "outcome"]

    _, after = apply_development_thresholds(rewritten, SCREENING_OPERATING_POINT)

    pd.testing.assert_frame_equal(original, after)


def test_each_configuration_uses_one_threshold_across_splits(screening_components):
    assigned, _ = apply_development_thresholds(
        screening_components, SCREENING_OPERATING_POINT
    )

    per_configuration = assigned.groupby("held_out_cohort")["threshold"].nunique()
    assert per_configuration.eq(1).all()
    assert len(assigned) == len(screening_components)


def test_screening_thresholds_require_development_predictions(screening_components):
    with pytest.raises(ValueError, match="test_in"):
        apply_development_thresholds(
            screening_components.loc[screening_components["split"].eq("test_out")],
            SCREENING_OPERATING_POINT,
        )


def _youden(outcomes, probabilities, threshold):
    predicted = probabilities > threshold
    return predicted[outcomes == 1].mean() + (~predicted[outcomes == 0]).mean() - 1


def test_balanced_threshold_known_answer():
    outcomes = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.6, 0.7, 0.8])

    threshold = select_balanced_threshold(outcomes, probabilities)

    # p > 0.3 (sensitivity 1, specificity 3/4) and p > 0.4 (sensitivity 3/4,
    # specificity 1) tie at J = 0.75; the lower threshold wins the tie.
    assert threshold == pytest.approx(0.3)
    assert _youden(outcomes, probabilities, threshold) == pytest.approx(0.75)


@pytest.mark.parametrize("seed", range(40))
def test_balanced_threshold_matches_a_brute_force_search(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 60))
    outcomes = rng.integers(0, 2, size=n)
    outcomes[:2] = [0, 1]
    probabilities = np.round(rng.beta(2, 2, size=n), int(rng.integers(1, 4)))

    threshold = select_balanced_threshold(outcomes, probabilities)

    grid = np.linspace(0, 1, 2001)
    best = max(_youden(outcomes, probabilities, value) for value in grid)
    assert _youden(outcomes, probabilities, threshold) == pytest.approx(best)
    observed = np.unique(np.r_[0.0, probabilities])
    maximizers = [
        value
        for value in observed
        if np.isclose(_youden(outcomes, probabilities, value), best)
    ]
    assert threshold == min(maximizers)


@pytest.mark.parametrize("seed", range(20))
def test_balanced_accuracy_reached_does_not_depend_on_which_class_is_positive(seed):
    rng = np.random.default_rng(seed)
    outcomes = rng.integers(0, 2, size=50)
    outcomes[:2] = [0, 1]
    probabilities = rng.uniform(0.01, 0.99, size=50)  # untied scores

    original = select_balanced_threshold(outcomes, probabilities)
    flipped = select_balanced_threshold(1 - outcomes, 1 - probabilities)

    assert _youden(outcomes, probabilities, original) == pytest.approx(
        _youden(1 - outcomes, 1 - probabilities, flipped)
    )


def test_balanced_threshold_requires_both_classes():
    with pytest.raises(ValueError, match="development control"):
        select_balanced_threshold(np.array([1, 1]), np.array([0.2, 0.8]))


def test_development_thresholds_follow_the_balanced_rule(screening_components):
    assigned, thresholds = apply_development_thresholds(
        screening_components, BALANCED_OPERATING_POINT
    )

    assert thresholds["threshold_rule"].eq("balanced").all()
    assert thresholds["target_sensitivity"].isna().all()
    assert assigned["threshold_strategy"].eq("balanced_accuracy_development").all()
    for _, row in thresholds.iterrows():
        development = aggregate_participant_predictions(
            screening_components.loc[
                screening_components["held_out_cohort"].eq(row["held_out_cohort"])
                & screening_components["split"].eq("test_in")
            ]
        )
        assert row["threshold"] == select_balanced_threshold(
            development["outcome"].to_numpy(),
            development["predicted_probability"].to_numpy(),
        )


class TestGroupSpecificThresholds:
    """Per-group screening thresholds selected from development predictions."""

    def test_each_group_gets_its_own_development_threshold(self, screening_components):
        assigned, thresholds = apply_development_thresholds(
            screening_components, SCREENING_OPERATING_POINT, group_column="sex"
        )

        assert len(thresholds) == 4  # two held-out cohorts x two sexes
        for _, row in thresholds.iterrows():
            development = aggregate_participant_predictions(
                screening_components.loc[
                    screening_components["held_out_cohort"].eq(row["held_out_cohort"])
                    & screening_components["split"].eq("test_in")
                    & screening_components["sex"].eq(row["sex"])
                ]
            )
            expected = select_screening_threshold(
                development["outcome"].to_numpy(),
                development["predicted_probability"].to_numpy(),
                0.90,
            )
            assert row["threshold"] == expected
            assert row["development_sensitivity"] >= 0.90

        by_row = assigned.merge(
            thresholds[["held_out_cohort", "sex", "threshold"]],
            on=["held_out_cohort", "sex"],
            suffixes=("", "_expected"),
        )
        np.testing.assert_array_equal(by_row["threshold"], by_row["threshold_expected"])
        assert (
            assigned["threshold_strategy"]
            .eq(f"{SCREENING_OPERATING_POINT.strategy}_by_sex")
            .all()
        )
        assert len(assigned) == len(screening_components)

    def test_differs_from_the_group_blind_rule(self, screening_components):
        _, blind = apply_development_thresholds(
            screening_components, SCREENING_OPERATING_POINT
        )
        _, grouped = apply_development_thresholds(
            screening_components, SCREENING_OPERATING_POINT, group_column="sex"
        )

        assert not set(grouped["threshold"]).issubset(set(blind["threshold"]))

    def test_held_out_data_cannot_move_a_group_threshold(self, screening_components):
        _, original = apply_development_thresholds(
            screening_components, SCREENING_OPERATING_POINT, group_column="sex"
        )
        rewritten = screening_components.copy()
        held_out = rewritten["split"].eq("test_out")
        rewritten.loc[held_out, "predicted_probability"] = (
            1 - rewritten.loc[held_out, "predicted_probability"]
        )
        rewritten.loc[held_out, "outcome"] = 1 - rewritten.loc[held_out, "outcome"]

        _, after = apply_development_thresholds(
            rewritten, SCREENING_OPERATING_POINT, group_column="sex"
        )

        pd.testing.assert_frame_equal(original, after)

    def test_a_held_out_group_absent_from_development_raises(
        self, screening_components
    ):
        components = screening_components.copy()
        only_men_in_development = components["split"].eq("test_in") & components[
            "sex"
        ].eq("F")
        components = components.loc[~only_men_in_development]

        with pytest.raises(ValueError, match="no development predictions"):
            apply_development_thresholds(
                components, SCREENING_OPERATING_POINT, group_column="sex"
            )

    def test_rejects_missing_group_labels(self, screening_components):
        components = screening_components.copy()
        first = components["participant_id"].eq(components["participant_id"].iloc[0])
        components.loc[first, "sex"] = None

        with pytest.raises(ValueError, match="missing"):
            apply_development_thresholds(
                components, SCREENING_OPERATING_POINT, group_column="sex"
            )


def _plan_for(predictions, **kwargs):
    return create_participant_bootstrap_plan(
        predictions["participant_id"],
        participant_bootstrap_strata(predictions),
        **kwargs,
    )


def test_plan_rejects_predictions_with_different_strata(components):
    predictions = aggregate_participant_predictions(components)
    plan = _plan_for(predictions, n_bootstrap=10)

    with pytest.raises(ValueError, match="strata do not match"):
        plan.align(predictions.assign(source_cohort="US"))


def test_bootstrap_plan_aligns_by_participant_identity_not_row_order(components):
    predictions = aggregate_participant_predictions(components)
    plan = _plan_for(predictions, n_bootstrap=50, random_state=12)

    original = plan.align(predictions)
    reordered = plan.align(predictions.iloc[::-1])

    pd.testing.assert_frame_equal(original, reordered)
    assert original["participant_id"].tolist() == list(plan.participant_ids)
    assert plan.n_bootstrap == 50
    assert plan.random_state == 12
    assert len(plan.fingerprint) == 64
    assert not plan.indices.flags.writeable


def test_bootstrap_plan_rejects_a_different_participant_population(components):
    predictions = aggregate_participant_predictions(components)
    plan = _plan_for(predictions, n_bootstrap=10)
    different = predictions.copy()
    different.loc[different.index[0], "participant_id"] = "different"

    with pytest.raises(ValueError, match="do not match the bootstrap plan"):
        plan.align(different)
