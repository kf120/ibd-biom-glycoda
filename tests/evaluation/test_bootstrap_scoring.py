"""Tests for frequency-weighted scoring of bootstrap replicates."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ibd_biom_glycoda.evaluation.bootstrap_scoring import (
    ADJUSTED_AUROC_COVERAGE_METRIC,
    ADJUSTED_AUROC_METRIC,
    COVARIATE_ADJUSTED_METRICS,
    COVARIATE_AUROC_GAP_METRIC,
    REPLICATE_METRIC_NAMES,
    REPLICATE_ONLY_METRICS,
    RESIDUAL_COVARIATE_METRICS,
    bootstrap_counts,
    score_bootstrap_sample,
    score_weighted_binary_metrics,
    summarize_bootstrap_replicates,
)
from ibd_biom_glycoda.evaluation.metrics import (
    _prediction_logit,
    compute_calibration_slope,
)
from ibd_biom_glycoda.evaluation.participant_predictions import score_binary_metrics

# Covariate metrics need covariate inputs and are tested separately below.
METRICS = tuple(
    sorted(
        REPLICATE_METRIC_NAMES
        - set(COVARIATE_ADJUSTED_METRICS)
        - set(RESIDUAL_COVARIATE_METRICS)
    )
)


def _reference_scores(outcomes, probabilities, metrics, threshold=0.5):
    """Score one resampled dataset with the independent scikit-learn scorer."""
    registered = [metric for metric in metrics if metric not in REPLICATE_ONLY_METRICS]
    scores = score_binary_metrics(outcomes, probabilities, registered, threshold)
    for metric, outcome in (("MeanScoreCases", 1), ("MeanScoreControls", 0)):
        selected = probabilities[outcomes == outcome]
        scores[metric] = selected.mean() if selected.size else np.nan
    scores.update(_reference_likelihood_ratios(outcomes, probabilities, threshold))
    return scores


def _reference_likelihood_ratios(outcomes, probabilities, threshold):
    cases = outcomes == 1
    if cases.all() or not cases.any():
        return {"PositiveLikelihoodRatio": np.nan, "NegativeLikelihoodRatio": np.nan}
    predicted = probabilities > threshold
    sensitivity = np.float64(predicted[cases].mean())
    specificity = np.float64(1 - predicted[~cases].mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "PositiveLikelihoodRatio": sensitivity / (1 - specificity),
            "NegativeLikelihoodRatio": (1 - sensitivity) / specificity,
        }


def _scenario(n, *, decimals=None, seed=0):
    rng = np.random.default_rng(seed)
    outcomes = rng.integers(0, 2, n)
    logits = 2.0 * (outcomes - 0.5) + rng.normal(0.0, 1.5, n)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    if decimals is not None:
        probabilities = np.round(probabilities, decimals)
    indices = rng.integers(0, n, size=(60, n))
    return outcomes, probabilities, indices


def _assert_matches_resampled_scoring(
    outcomes, probabilities, indices, mask, threshold
):
    weights = bootstrap_counts(indices, outcomes.size)[:, mask]
    vectorized = score_weighted_binary_metrics(
        outcomes[mask], probabilities[mask], weights, METRICS, threshold
    )
    for replicate, drawn in enumerate(indices):
        in_group = mask[drawn]
        expected = _reference_scores(
            outcomes[drawn][in_group],
            probabilities[drawn][in_group],
            METRICS,
            threshold,
        )
        for metric in METRICS:
            np.testing.assert_allclose(
                vectorized[metric][replicate],
                expected[metric],
                rtol=1e-7,
                atol=1e-9,
                equal_nan=True,
                err_msg=f"{metric}, replicate {replicate}",
            )


@pytest.mark.parametrize(
    ("n", "decimals", "subgroup_fraction"),
    [
        (200, None, 1.0),
        (200, 1, 1.0),
        (200, None, 0.3),
        (12, 1, 0.5),
    ],
    ids=["continuous", "heavy-ties", "subgroup", "tiny-subgroup"],
)
def test_matches_scoring_each_resampled_dataset(n, decimals, subgroup_fraction):
    outcomes, probabilities, indices = _scenario(n, decimals=decimals, seed=n)
    mask = np.random.default_rng(1).random(n) < subgroup_fraction

    _assert_matches_resampled_scoring(outcomes, probabilities, indices, mask, 0.5)


def test_predictions_exactly_at_the_threshold_classify_as_controls():
    outcomes = np.array([0, 1, 0, 1, 1, 0])
    probabilities = np.array([0.5, 0.5, 0.2, 0.9, 0.5, 0.7])
    indices = np.random.default_rng(3).integers(0, 6, size=(40, 6))

    _assert_matches_resampled_scoring(
        outcomes, probabilities, indices, np.ones(6, dtype=bool), 0.5
    )


def test_likelihood_ratios_follow_sensitivity_and_specificity():
    # Cases: 3 of 4 above 0.5; controls: 1 of 4 above 0.5.
    outcomes = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    probabilities = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.4, 0.3, 0.1])
    metrics = ("PositiveLikelihoodRatio", "NegativeLikelihoodRatio")

    result = score_weighted_binary_metrics(
        outcomes, probabilities, np.ones((1, 8)), metrics
    )

    assert result["PositiveLikelihoodRatio"][0] == pytest.approx(0.75 / 0.25)
    assert result["NegativeLikelihoodRatio"][0] == pytest.approx(0.25 / 0.75)


def test_likelihood_ratios_with_a_zero_denominator_or_one_class():
    metrics = ("PositiveLikelihoodRatio", "NegativeLikelihoodRatio")
    separated = score_weighted_binary_metrics(
        np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1]), np.ones((1, 4)), metrics
    )
    cases_only = score_weighted_binary_metrics(
        np.array([1, 1]), np.array([0.9, 0.2]), np.ones((1, 2)), metrics
    )

    assert np.isposinf(separated["PositiveLikelihoodRatio"][0])
    assert separated["NegativeLikelihoodRatio"][0] == 0.0
    assert all(np.isnan(values[0]) for values in cases_only.values())


def test_calibration_slope_is_the_exact_maximum_likelihood_estimate():
    statsmodels = pytest.importorskip("statsmodels.api")
    outcomes, probabilities, indices = _scenario(150, seed=4)
    weights = bootstrap_counts(indices[:10], outcomes.size)
    slopes = score_weighted_binary_metrics(
        outcomes, probabilities, weights, ("CalibrationSlope",)
    )["CalibrationSlope"]

    for slope, drawn in zip(slopes, indices[:10], strict=True):
        design = statsmodels.add_constant(_prediction_logit(probabilities[drawn]))
        exact = statsmodels.GLM(
            outcomes[drawn], design, family=statsmodels.families.Binomial()
        ).fit(tol=1e-12)
        assert slope == pytest.approx(exact.params[1], abs=1e-8)
    assert compute_calibration_slope(outcomes, probabilities) == pytest.approx(
        statsmodels.GLM(
            outcomes,
            statsmodels.add_constant(_prediction_logit(probabilities)),
            family=statsmodels.families.Binomial(),
        )
        .fit(tol=1e-12)
        .params[1],
        abs=1e-8,
    )


def test_integer_weights_equal_duplicated_participants():
    outcomes, probabilities, _ = _scenario(30, seed=7)
    multiplicity = np.random.default_rng(8).integers(0, 4, 30)
    duplicated = np.repeat(np.arange(30), multiplicity)

    weighted = score_weighted_binary_metrics(
        outcomes, probabilities, multiplicity[None, :], METRICS
    )
    expected = _reference_scores(
        outcomes[duplicated], probabilities[duplicated], METRICS
    )
    for metric in METRICS:
        np.testing.assert_allclose(
            weighted[metric][0], expected[metric], rtol=1e-7, atol=1e-9, equal_nan=True
        )


def test_counts_record_each_draw_and_preserve_sample_size():
    indices = np.array([[0, 0, 2], [1, 2, 2]])

    counts = bootstrap_counts(indices, 3)

    np.testing.assert_array_equal(counts, [[2, 0, 1], [0, 1, 2]])


def test_an_empty_group_is_not_estimable():
    result = score_weighted_binary_metrics(
        np.array([], dtype=int), np.array([]), np.zeros((3, 0)), ("AUROC", "Brier")
    )

    assert all(
        np.isnan(values).all() and values.shape == (3,) for values in result.values()
    )


@pytest.mark.parametrize(
    ("outcomes", "probabilities", "weights", "metrics", "error"),
    [
        ([0, 2], [0.1, 0.9], [[1, 1]], ("AUROC",), ValueError),
        ([0, 1], [0.1, 1.2], [[1, 1]], ("AUROC",), ValueError),
        ([0, 1], [0.1, 0.9], [[1, -1]], ("AUROC",), ValueError),
        ([0, 1], [0.1, 0.9], [1, 1], ("AUROC",), ValueError),
        ([0, 1], [0.1, 0.9], [[1, 1]], ("NotAMetric",), KeyError),
        ([0, 1], [0.1, 0.9], [[1, 1]], "AUROC", TypeError),
    ],
)
def test_rejects_invalid_inputs(outcomes, probabilities, weights, metrics, error):
    with pytest.raises(error):
        score_weighted_binary_metrics(
            np.array(outcomes), np.array(probabilities), np.array(weights), metrics
        )


def _mean_bootstrap(sample, n_bootstrap=2_000, seed=0):
    indices = np.random.default_rng(seed).integers(
        0, sample.size, (n_bootstrap, sample.size)
    )
    jackknife = (sample.sum() - sample) / (sample.size - 1)
    return sample[indices].mean(axis=1), sample.mean(), jackknife


def test_bca_interval_matches_scipy_on_the_same_replicates():
    import dataclasses

    from scipy import stats

    sample = np.random.default_rng(1).exponential(size=25)
    replicates, estimate, jackknife = _mean_bootstrap(sample)
    template = stats.bootstrap(
        (sample,), np.mean, n_resamples=2, method="percentile", random_state=0
    )
    reference = stats.bootstrap(
        (sample,),
        np.mean,
        n_resamples=0,
        bootstrap_result=dataclasses.replace(
            template, bootstrap_distribution=replicates
        ),
        method="BCa",
    ).confidence_interval

    result = summarize_bootstrap_replicates(replicates, estimate, jackknife=[jackknife])

    assert result["interval_method"] == "bca"
    assert (result["ci_low"], result["ci_high"]) == pytest.approx(
        (reference.low, reference.high), rel=1e-12
    )


def test_stratified_bca_matches_scipy_with_one_jackknife_sample_per_stratum():
    """Pooled mean of two independently resampled strata, as for cases and controls."""
    import dataclasses

    from scipy import stats

    rng = np.random.default_rng(6)
    strata = (rng.exponential(size=12), rng.exponential(scale=3.0, size=7))
    pooled = np.concatenate(strata)
    draws = [
        stratum[rng.integers(0, stratum.size, (2_000, stratum.size))]
        for stratum in strata
    ]
    replicates = np.concatenate(draws, axis=1).mean(axis=1)
    leave_one_out = (pooled.sum() - pooled) / (pooled.size - 1)
    jackknife = [leave_one_out[: strata[0].size], leave_one_out[strata[0].size :]]

    def pooled_mean(first, second):
        return np.concatenate([first, second]).mean()

    template = stats.bootstrap(
        strata,
        pooled_mean,
        vectorized=False,
        n_resamples=2,
        method="percentile",
        random_state=0,
    )
    reference = stats.bootstrap(
        strata,
        pooled_mean,
        vectorized=False,
        n_resamples=0,
        bootstrap_result=dataclasses.replace(
            template, bootstrap_distribution=replicates
        ),
        method="BCa",
    ).confidence_interval

    result = summarize_bootstrap_replicates(
        replicates, pooled.mean(), jackknife=jackknife
    )

    assert result["interval_method"] == "bca"
    assert (result["ci_low"], result["ci_high"]) == pytest.approx(
        (reference.low, reference.high), rel=1e-12
    )


def test_bca_skips_single_participant_strata():
    """A stratum of one is resampled as itself and has no influence."""
    replicates, estimate, jackknife = _mean_bootstrap(
        np.random.default_rng(7).exponential(size=20)
    )

    alone = summarize_bootstrap_replicates(replicates, estimate, jackknife=[jackknife])
    with_singleton = summarize_bootstrap_replicates(
        replicates, estimate, jackknife=[jackknife, np.array([estimate])]
    )

    assert with_singleton["interval_method"] == "bca"
    assert (with_singleton["ci_low"], with_singleton["ci_high"]) == (
        alone["ci_low"],
        alone["ci_high"],
    )


def test_bca_reduces_to_percentile_without_bias_or_skewness():
    """Symmetric replicates (no bias) and jackknife (no acceleration)."""
    offsets = np.linspace(0.01, 1.0, 500)
    replicates = np.r_[2.0 - offsets, 2.0 + offsets]
    jackknife = np.r_[2.0 - offsets[:20], 2.0 + offsets[:20]]

    bca = summarize_bootstrap_replicates(replicates, 2.0, jackknife=[jackknife])
    percentile = summarize_bootstrap_replicates(
        replicates, 2.0, interval_method="percentile"
    )

    assert bca["interval_method"] == "bca"
    assert (bca["ci_low"], bca["ci_high"]) == pytest.approx(
        (percentile["ci_low"], percentile["ci_high"]), rel=1e-12
    )


def test_bca_improves_coverage_of_a_skewed_statistic():
    """Known-answer coverage check: the mean of 20 exponential draws."""
    rng = np.random.default_rng(3)
    hits = {"bca": 0, "percentile": 0}
    for _ in range(400):
        sample = rng.exponential(size=20)
        replicates, estimate, jackknife = _mean_bootstrap(
            sample, n_bootstrap=1_000, seed=int(rng.integers(1 << 31))
        )
        for method in hits:
            result = summarize_bootstrap_replicates(
                replicates, estimate, jackknife=[jackknife], interval_method=method
            )
            hits[method] += result["ci_low"] <= 1.0 <= result["ci_high"]

    assert hits["bca"] > hits["percentile"]
    assert hits["bca"] / 400 > 0.91


def test_bca_falls_back_to_percentile_without_a_usable_jackknife():
    replicates, estimate, jackknife = _mean_bootstrap(
        np.random.default_rng(4).normal(size=15)
    )
    jackknife[0] = np.nan

    result = summarize_bootstrap_replicates(replicates, estimate, jackknife=[jackknife])

    assert result["interval_method"] == "percentile"
    assert (result["ci_low"], result["ci_high"]) == pytest.approx(
        tuple(np.quantile(replicates, [0.025, 0.975]))
    )


@pytest.mark.parametrize(
    ("n_missing", "status", "has_interval"),
    [
        (0, "OK", True),
        (50, "FEW VALID REPLICATES", True),
        (150, "NOT ESTIMABLE", False),
    ],
)
def test_interval_status_follows_the_valid_replicate_fraction(
    n_missing, status, has_interval
):
    replicates = np.random.default_rng(5).normal(size=1_000)
    replicates[:n_missing] = np.nan

    result = summarize_bootstrap_replicates(
        replicates, 0.0, interval_method="percentile"
    )

    assert result["interval_status"] == status
    assert result["valid_bootstrap_fraction"] == pytest.approx(1 - n_missing / 1_000)
    assert bool(np.isfinite(result["ci_low"])) is has_interval
    assert bool(np.isfinite(result["bootstrap_standard_error"])) is has_interval


def test_infinite_replicates_count_as_valid_and_widen_the_interval():
    replicates = np.r_[np.linspace(0.8, 1.2, 950), np.full(50, np.inf)]

    result = summarize_bootstrap_replicates(
        replicates, 1.0, interval_method="percentile"
    )

    assert result["interval_status"] == "OK"
    assert result["ci_high"] == np.inf
    assert np.isfinite(result["ci_low"])
    assert result["bootstrap_standard_error"] == np.inf


def test_separated_resamples_have_infinite_slopes_in_the_direction_of_separation():
    outcomes = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.3, 0.7, 0.9])
    weights = np.array(
        [
            [1, 1, 1, 1, 1, 1],  # overlapping classes: finite slope
            [1, 1, 0, 0, 1, 1],  # cases above controls
            [0, 0, 1, 1, 0, 0],  # cases below controls
            [1, 1, 1, 0, 0, 0],  # one class: undefined
        ]
    )

    slopes = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        weights,
        ("CalibrationSlope",),
        separated_slopes_as_infinite=True,
    )["CalibrationSlope"]

    assert np.isfinite(slopes[0])
    assert slopes[1] == np.inf
    assert slopes[2] == -np.inf
    assert np.isnan(slopes[3])


def _reference_adjusted_auroc(outcomes, probabilities, strata):
    """Case-weighted mean of within-stratum AUROC over strata with both classes."""
    total, cases = 0.0, 0
    for code in np.unique(strata[strata >= 0]):
        members = strata == code
        y = outcomes[members]
        if 0 < y.sum() < y.size:
            total += y.sum() * roc_auc_score(y, probabilities[members])
            cases += y.sum()
    return total / cases if cases else np.nan


def _stratified_scenario(n=150, n_strata=4, seed=21):
    rng = np.random.default_rng(seed)
    strata = rng.integers(0, n_strata, n)
    outcomes = rng.binomial(1, 0.2 + 0.15 * strata)
    probabilities = np.round(rng.uniform(0, 1, n) * 0.5 + 0.1 * strata, 2)
    return outcomes, probabilities, strata


def test_adjusted_auroc_is_the_case_weighted_mean_of_within_stratum_aurocs():
    outcomes, probabilities, strata = _stratified_scenario()

    adjusted = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        np.ones((1, outcomes.size)),
        [ADJUSTED_AUROC_METRIC],
        covariate_strata=strata,
    )[ADJUSTED_AUROC_METRIC][0]

    assert adjusted == pytest.approx(
        _reference_adjusted_auroc(outcomes, probabilities, strata), rel=1e-12
    )


def test_adjusted_auroc_replicates_match_scoring_each_resampled_dataset():
    outcomes, probabilities, strata = _stratified_scenario(n=90, seed=3)
    indices = np.random.default_rng(8).integers(0, outcomes.size, (25, outcomes.size))

    replicates = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        bootstrap_counts(indices, outcomes.size),
        [ADJUSTED_AUROC_METRIC],
        covariate_strata=strata,
    )[ADJUSTED_AUROC_METRIC]

    expected = [
        _reference_adjusted_auroc(outcomes[draw], probabilities[draw], strata[draw])
        for draw in indices
    ]
    np.testing.assert_allclose(replicates, expected, rtol=1e-12)


def test_adjustment_removes_discrimination_that_comes_only_from_the_covariate():
    # Risk and prediction both depend on the stratum alone, so the crude AUROC
    # is high while cases and controls of the same stratum are indistinguishable.
    rng = np.random.default_rng(5)
    strata = rng.integers(0, 4, 4_000)
    outcomes = rng.binomial(1, 0.1 + 0.25 * strata)
    probabilities = 0.1 + 0.25 * strata.astype(float)

    scores = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        np.ones((1, outcomes.size)),
        ["AUROC", ADJUSTED_AUROC_METRIC, COVARIATE_AUROC_GAP_METRIC],
        covariate_strata=strata,
    )

    assert scores["AUROC"][0] > 0.7
    assert scores[ADJUSTED_AUROC_METRIC][0] == pytest.approx(0.5)
    assert scores[COVARIATE_AUROC_GAP_METRIC][0] == pytest.approx(
        scores["AUROC"][0] - 0.5
    )


def test_one_stratum_reproduces_the_crude_auroc():
    outcomes, probabilities, _ = _stratified_scenario(seed=9)

    scores = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        np.ones((1, outcomes.size)),
        ["AUROC", ADJUSTED_AUROC_METRIC, ADJUSTED_AUROC_COVERAGE_METRIC],
        covariate_strata=np.zeros(outcomes.size, dtype=int),
    )

    assert scores[ADJUSTED_AUROC_METRIC][0] == pytest.approx(
        scores["AUROC"][0], rel=1e-12
    )
    assert scores[ADJUSTED_AUROC_COVERAGE_METRIC][0] == 1.0


def test_unmatched_and_unknown_cases_leave_the_adjusted_auroc_but_lower_coverage():
    # Stratum 0 has cases and controls; stratum 1 has cases only; -1 is unknown.
    outcomes = np.array([1, 1, 0, 0, 1, 1, 1])
    probabilities = np.array([0.9, 0.4, 0.5, 0.1, 0.2, 0.3, 0.05])
    strata = np.array([0, 0, 0, 0, 1, 1, -1])

    scores = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        np.ones((1, outcomes.size)),
        [ADJUSTED_AUROC_METRIC, ADJUSTED_AUROC_COVERAGE_METRIC],
        covariate_strata=strata,
    )

    assert scores[ADJUSTED_AUROC_METRIC][0] == pytest.approx(
        roc_auc_score([1, 1, 0, 0], [0.9, 0.4, 0.5, 0.1])
    )
    assert scores[ADJUSTED_AUROC_COVERAGE_METRIC][0] == pytest.approx(2 / 5)


def test_adjusted_auroc_is_not_estimable_without_a_matched_pair():
    scores = score_weighted_binary_metrics(
        np.array([1, 0]),
        np.array([0.7, 0.3]),
        np.ones((1, 2)),
        [ADJUSTED_AUROC_METRIC, ADJUSTED_AUROC_COVERAGE_METRIC],
        covariate_strata=np.array([0, 1]),
    )

    assert np.isnan(scores[ADJUSTED_AUROC_METRIC][0])
    assert scores[ADJUSTED_AUROC_COVERAGE_METRIC][0] == 0.0


def test_covariate_gap_jackknife_pairs_both_terms():
    outcomes, probabilities, strata = _stratified_scenario(n=60, seed=2)
    counts = bootstrap_counts(
        np.random.default_rng(1).integers(0, 60, (30, 60)), outcomes.size
    )

    scores = score_bootstrap_sample(
        outcomes,
        probabilities,
        counts,
        ["AUROC", ADJUSTED_AUROC_METRIC, COVARIATE_AUROC_GAP_METRIC],
        covariate_strata=strata,
    )

    for values in (scores.replicates, scores.jackknife):
        np.testing.assert_allclose(
            values[COVARIATE_AUROC_GAP_METRIC],
            values["AUROC"] - values[ADJUSTED_AUROC_METRIC],
        )


def _residual_scenario(age_effect, female_effect, n=3_000, seed=12):
    """Predictions sigmoid(z); outcomes add age and sex effects the model lacks."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.2, n)
    age_decades = rng.uniform(-2.0, 3.0, n)
    female = rng.integers(0, 2, n).astype(float)
    probabilities = 1.0 / (1.0 + np.exp(-z))
    true_logit = z + age_effect * age_decades + female_effect * female
    outcomes = rng.binomial(1, 1.0 / (1.0 + np.exp(-true_logit)))
    return outcomes, probabilities, np.column_stack([age_decades, female])


def _statsmodels_residual_effects(outcomes, probabilities, covariates):
    import statsmodels.api as sm

    design = np.column_stack(
        [np.ones(outcomes.size), _prediction_logit(probabilities), covariates]
    )
    return sm.Logit(outcomes, design).fit(disp=0, tol=1e-12, maxiter=200).params[2:]


def _residual_effects(outcomes, probabilities, covariates, weights=None):
    weights = np.ones((1, outcomes.size)) if weights is None else weights
    scores = score_weighted_binary_metrics(
        outcomes,
        probabilities,
        weights,
        list(RESIDUAL_COVARIATE_METRICS),
        residual_covariates=covariates,
    )
    return np.column_stack([scores[metric] for metric in RESIDUAL_COVARIATE_METRICS])


def test_residual_effects_match_an_independent_logistic_fit():
    outcomes, probabilities, covariates = _residual_scenario(0.4, -0.5, n=600)

    np.testing.assert_allclose(
        _residual_effects(outcomes, probabilities, covariates)[0],
        _statsmodels_residual_effects(outcomes, probabilities, covariates),
        rtol=1e-6,
    )


def test_residual_effects_recover_omitted_age_and_sex_effects():
    outcomes, probabilities, covariates = _residual_scenario(0.4, -0.5, n=20_000)

    age, female = _residual_effects(outcomes, probabilities, covariates)[0]

    assert age == pytest.approx(0.4, abs=0.05)
    assert female == pytest.approx(-0.5, abs=0.08)


def test_residual_effects_are_near_zero_when_predictions_carry_the_covariates():
    outcomes, probabilities, covariates = _residual_scenario(0.0, 0.0, n=20_000)

    effects = _residual_effects(outcomes, probabilities, covariates)[0]

    assert np.all(np.abs(effects) < 0.06)


def test_residual_effect_replicates_match_fitting_each_resampled_dataset():
    outcomes, probabilities, covariates = _residual_scenario(0.3, 0.3, n=300, seed=4)
    indices = np.random.default_rng(2).integers(0, outcomes.size, (6, outcomes.size))

    replicates = _residual_effects(
        outcomes, probabilities, covariates, bootstrap_counts(indices, outcomes.size)
    )

    for row, draw in zip(replicates, indices, strict=True):
        np.testing.assert_allclose(
            row,
            _statsmodels_residual_effects(
                outcomes[draw], probabilities[draw], covariates[draw]
            ),
            rtol=1e-6,
        )


def test_residual_effects_are_not_estimable_when_predictions_are_built_from_the_covariates():
    rng = np.random.default_rng(0)
    covariates = np.column_stack([rng.uniform(-2, 3, 400), rng.integers(0, 2, 400)])
    logit = -0.3 + 0.5 * covariates[:, 0] + 0.2 * covariates[:, 1]
    probabilities = 1.0 / (1.0 + np.exp(-logit))
    outcomes = rng.binomial(1, probabilities)

    assert np.isnan(_residual_effects(outcomes, probabilities, covariates)).all()


def test_rows_with_missing_covariates_leave_only_the_residual_effects():
    outcomes, probabilities, covariates = _residual_scenario(0.3, -0.3, n=500, seed=7)
    missing = covariates.copy()
    missing[:40, 0] = np.nan

    np.testing.assert_allclose(
        _residual_effects(outcomes, probabilities, missing)[0],
        _statsmodels_residual_effects(
            outcomes[40:], probabilities[40:], covariates[40:]
        ),
        rtol=1e-6,
    )


def test_residual_effects_reject_missing_or_malformed_covariates():
    for covariates, match in (
        (None, "require residual_covariates"),
        (np.zeros((4, 3)), "shape"),
    ):
        with pytest.raises(ValueError, match=match):
            score_weighted_binary_metrics(
                np.array([1, 0, 1, 0]),
                np.array([0.8, 0.2, 0.6, 0.4]),
                np.ones((1, 4)),
                [RESIDUAL_COVARIATE_METRICS[0]],
                residual_covariates=covariates,
            )


@pytest.mark.parametrize(
    ("strata", "match"),
    [
        (None, "require covariate_strata"),
        (np.zeros(4), "integer codes"),
        (np.zeros(3, dtype=int), "integer codes"),
    ],
)
def test_covariate_adjusted_metrics_reject_missing_or_malformed_strata(strata, match):
    with pytest.raises(ValueError, match=match):
        score_weighted_binary_metrics(
            np.array([1, 0, 1, 0]),
            np.array([0.8, 0.2, 0.6, 0.4]),
            np.ones((1, 4)),
            [ADJUSTED_AUROC_METRIC],
            covariate_strata=strata,
        )
