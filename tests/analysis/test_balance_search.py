"""Claim-driven verification of the unguided balance search.

FIT: the Newton logistic fit agrees with statsmodels.
BAL: the search's fast balance values equal the library balance used to predict.
ALIGN: inputs are matched by participant identifier, not by row position.
SCALE: closure or rescaling of a profile cannot change the result.
REC: a planted balance is recovered with the right orientation.
NULL: a pure-noise outcome yields no balance.
CV: the selected size follows the one-standard-error rule.
LEAK: the held-out cohort cannot influence any development fit.
HALF: complementary halves are disjoint, cover the data, and keep strata balanced.
BOOK: each half-sample record comes from a search on exactly that half.
STAB: a planted balance is selected stably and forms the consensus; noise forms none.
GROUP: group selection counts half-samples, and singleton groups equal peak selection.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from ibd_biom_glycoda.analysis.balance_search import (
    _as_balance,
    _balance_values,
    _complementary_halves,
    _fit_logistic,
    annotation_contrast,
    fit_balance_model,
    group_selection,
    loco_balance_search,
    search_balances,
    stability_search,
)
from ibd_biom_glycoda.data.glycan_traits import OXFORD_NAMES, PEAK_COLUMNS

PLANTED_NUMERATOR = ("p0", "p1")
PLANTED_DENOMINATOR = ("p2", "p3")
GLYCAN_COLUMNS = list(PEAK_COLUMNS.values())


def _data(n: int = 500, d: int = 8, signal: float = 2.0, seed: int = 0, columns=None):
    """Compositions whose outcome depends on the balance of the first two parts against the next two."""
    rng = np.random.default_rng(seed)
    index = pd.Index([f"id{i}" for i in range(n)], name="participant")
    columns = [f"p{i}" for i in range(d)] if columns is None else list(columns)
    logs = rng.normal(size=(n, len(columns)))
    raw = np.exp(logs)
    compositions = pd.DataFrame(
        100 * raw / raw.sum(axis=1, keepdims=True), index=index, columns=columns
    )
    covariates = pd.DataFrame(
        {"Age": rng.normal(50, 15, n), "Male": rng.integers(0, 2, n).astype(float)},
        index=index,
    )
    balance = logs[:, :2].mean(axis=1) - logs[:, 2:4].mean(axis=1)
    logit = signal * balance + 0.02 * (covariates["Age"].to_numpy() - 50)
    outcome = pd.Series(
        (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int), index=index
    )
    return compositions, outcome, covariates


def _signature(search) -> list[tuple[frozenset, frozenset]]:
    return [
        (frozenset(b.numerator_peaks), frozenset(b.denominator_peaks))
        for b in search.balances
    ]


def test_newton_fit_matches_statsmodels() -> None:
    rng = np.random.default_rng(1)
    design = np.column_stack([np.ones(300), rng.normal(size=(300, 3))])
    y = (
        rng.uniform(size=300) < 1 / (1 + np.exp(-design @ [0.3, 1.0, -0.5, 0.0]))
    ).astype(float)
    reference = sm.Logit(y, design).fit(disp=False).params
    np.testing.assert_allclose(
        _fit_logistic(design, y), reference, rtol=1e-6, atol=1e-8
    )


def test_a_duplicated_column_leaves_the_fit_unchanged() -> None:
    rng = np.random.default_rng(6)
    design = np.column_stack([np.ones(300), rng.normal(size=(300, 2))])
    y = (rng.uniform(size=300) < 1 / (1 + np.exp(-design @ [0.2, 1.0, -0.5]))).astype(
        float
    )
    duplicated = np.column_stack([design, design[:, 1]])
    beta = _fit_logistic(design, y)
    beta_duplicated = _fit_logistic(duplicated, y)
    np.testing.assert_allclose(duplicated @ beta_duplicated, design @ beta, atol=1e-8)
    assert beta_duplicated[1] == pytest.approx(beta_duplicated[3])


def test_fast_balance_values_equal_the_library_balance() -> None:
    compositions, _, _ = _data()
    logs = np.log(compositions.to_numpy())
    balance = _as_balance("b", ["p0", "p5"], ["p2", "p3", "p7"])
    np.testing.assert_allclose(
        _balance_values(logs, (0, 5), (2, 3, 7)),
        balance.balance(compositions).to_numpy(),
    )


def test_planted_balance_is_recovered_with_positive_orientation() -> None:
    compositions, outcome, covariates = _data()
    search = search_balances(compositions, outcome, covariates, seed=0)
    numerator, denominator = _signature(search)[0]
    assert numerator and numerator <= set(PLANTED_NUMERATOR)
    assert denominator and denominator <= set(PLANTED_DENOMINATOR)
    assert search.model.coefficients["learned_1"] > 0


def test_swapping_outcome_classes_swaps_the_balance_sides() -> None:
    compositions, outcome, covariates = _data()
    original = _signature(search_balances(compositions, outcome, covariates, seed=0))[0]
    flipped = _signature(
        search_balances(compositions, 1 - outcome, covariates, seed=0)
    )[0]
    assert flipped == (original[1], original[0])


def test_noise_outcome_selects_no_balance() -> None:
    compositions, _, covariates = _data(signal=0.0)
    outcome = pd.Series(
        np.random.default_rng(5).integers(0, 2, len(compositions)),
        index=compositions.index,
    )
    search = search_balances(compositions, outcome, covariates, seed=0)
    assert search.balances == ()
    assert list(search.model.coefficients.index) == ["intercept", "Age", "Male"]


def test_rescaling_each_profile_changes_nothing() -> None:
    compositions, outcome, covariates = _data()
    factors = np.random.default_rng(2).uniform(0.1, 10, size=(len(compositions), 1))
    original = search_balances(compositions, outcome, covariates, seed=0)
    rescaled = search_balances(compositions * factors, outcome, covariates, seed=0)
    assert _signature(rescaled) == _signature(original)
    pd.testing.assert_series_equal(
        rescaled.model.coefficients, original.model.coefficients, rtol=1e-8
    )


def test_inputs_are_aligned_by_identifier_not_position() -> None:
    compositions, outcome, covariates = _data()
    order = np.random.default_rng(3).permutation(len(compositions))
    original = search_balances(compositions, outcome, covariates, seed=0)
    shuffled = search_balances(
        compositions, outcome.iloc[order], covariates.iloc[order], seed=0
    )
    assert _signature(shuffled) == _signature(original)
    pd.testing.assert_series_equal(
        shuffled.model.coefficients, original.model.coefficients
    )
    with pytest.raises(ValueError, match="participants"):
        search_balances(
            compositions,
            outcome.set_axis([f"x{i}" for i in range(len(outcome))]),
            covariates,
        )


def test_selected_size_is_the_sparsest_within_one_standard_error() -> None:
    compositions, outcome, covariates = _data()
    curves = search_balances(compositions, outcome, covariates, seed=0).cv_curves
    for _, curve in curves.groupby("rank"):
        best = curve.loc[curve["mean_log_loss"].idxmin()]
        eligible = curve.loc[
            curve["mean_log_loss"] <= best["mean_log_loss"] + best["se"], "size"
        ]
        assert curve.loc[curve["selected"], "size"].item() == eligible.min()


def test_invalid_compositions_and_sizes_raise() -> None:
    compositions, outcome, covariates = _data()
    with pytest.raises(ValueError, match="strictly positive"):
        search_balances(compositions.assign(p0=0.0), outcome, covariates)
    with pytest.raises(ValueError, match="max_parts"):
        search_balances(compositions, outcome, covariates, max_parts=1)


def test_held_out_cohort_cannot_change_development_fits() -> None:
    compositions, outcome, covariates = _data(n=600, columns=GLYCAN_COLUMNS)
    cohorts = pd.Series(np.repeat(["A", "B", "C"], 200), index=compositions.index)
    kwargs = {
        "held_out_cohorts": ["C"],
        "reference_models": {"Age+Sex": ()},
        "n_pairs": 2,
        "max_balances": 1,
        "seed": 0,
    }
    original = loco_balance_search(compositions, outcome, covariates, cohorts, **kwargs)

    held_out = cohorts.eq("C").to_numpy()
    rng = np.random.default_rng(4)
    altered_compositions = compositions.copy()
    altered_compositions.loc[held_out] = rng.uniform(
        1, 2, size=(held_out.sum(), compositions.shape[1])
    )
    altered_outcome = outcome.copy()
    altered_outcome.loc[held_out] = 1 - altered_outcome.loc[held_out]
    altered = loco_balance_search(
        altered_compositions, altered_outcome, covariates, cohorts, **kwargs
    )

    for frame in ("balances", "cv_curves", "selection", "agreement", "consensus"):
        pd.testing.assert_frame_equal(getattr(altered, frame), getattr(original, frame))
    assert set(original.predictions["participant_id"]) == set(
        compositions.index[held_out]
    )
    assert (
        {"learned", "Age+Sex"}
        <= set(original.predictions["model"])
        <= {"learned", "consensus", "Age+Sex"}
    )


def test_reference_model_matches_a_direct_fit_on_development_data() -> None:
    compositions, outcome, covariates = _data(n=600, columns=GLYCAN_COLUMNS)
    cohorts = pd.Series(np.repeat(["A", "B", "C"], 200), index=compositions.index)
    planted = _as_balance("planted", GLYCAN_COLUMNS[:2], GLYCAN_COLUMNS[2:4])
    result = loco_balance_search(
        compositions,
        outcome,
        covariates,
        cohorts,
        ["A"],
        {"planted": (planted,)},
        n_pairs=1,
        max_balances=1,
    )
    development = cohorts.ne("A")
    direct = fit_balance_model(
        compositions[development],
        outcome[development],
        covariates[development],
        (planted,),
    )
    expected = direct.predict_proba(
        compositions[~development], covariates[~development]
    )
    got = result.predictions.query("model == 'planted'").set_index("participant_id")[
        "predicted_probability"
    ]
    pd.testing.assert_series_equal(
        got.reindex(expected.index), expected, check_names=False
    )


def test_annotation_contrast_of_a_pure_fucosylation_pair() -> None:
    by_name = {
        oxford: PEAK_COLUMNS[peak] for peak, oxford in OXFORD_NAMES.items() if oxford
    }
    contrast = annotation_contrast(_as_balance("b", [by_name["A2"]], [by_name["FA2"]]))
    assert contrast["core_fucose"] == -1
    assert (
        contrast["galactoses"] == contrast["sialic_acids"] == contrast["bisecting"] == 0
    )
    assert contrast["numerator_noncomplex"] == contrast["denominator_noncomplex"] == 0


def test_complementary_halves_partition_each_stratum() -> None:
    index = pd.Index([f"id{i}" for i in range(101)])
    strata = pd.Series(np.repeat(["a", "b", "c"], [50, 30, 21]), index=index)
    first, second = _complementary_halves(index, strata, seed=3)
    assert first.intersection(second).empty
    assert first.union(second).sort_values().equals(index.sort_values())
    counts = pd.DataFrame(
        {"first": strata[first].value_counts(), "second": strata[second].value_counts()}
    )
    assert (counts["first"] - counts["second"]).abs().max() <= 1


def test_each_half_sample_record_matches_a_search_on_that_half() -> None:
    compositions, outcome, covariates = _data(n=300, columns=GLYCAN_COLUMNS)
    result = stability_search(
        compositions, outcome, covariates, n_pairs=2, max_balances=1, seed=7
    )
    strata = outcome.astype(str)
    for pair in (1, 2):
        halves = _complementary_halves(compositions.index, strata, seed=7 + pair)
        for half, rows in enumerate(halves, start=1):  # noqa: B007 (read by query)
            direct = search_balances(
                compositions.loc[rows],
                outcome.loc[rows],
                covariates.loc[rows],
                strata.loc[rows],
                max_balances=1,
                seed=7,
            )
            recorded = result.balances.query("pair == @pair and half == @half")
            assert recorded["label"].tolist() == [b.label for b in direct.balances]
    assert result.balances.query("resample == 0")["label"].tolist() == [
        b.label for b in result.full.balances
    ]


def test_planted_balance_is_selected_stably_and_forms_the_consensus() -> None:
    compositions, outcome, covariates = _data(n=600, columns=GLYCAN_COLUMNS)
    result = stability_search(
        compositions, outcome, covariates, n_pairs=5, max_balances=1, seed=0
    )
    selection = result.selection.set_index("peak")
    assert selection.to_numpy().min() >= 0
    assert (selection.sum(axis=1) <= 1).all()
    assert result.consensus is not None
    assert set(result.consensus.numerator_peaks) <= set(GLYCAN_COLUMNS[:2])
    assert set(result.consensus.denominator_peaks) <= set(GLYCAN_COLUMNS[2:4])
    assert result.agreement["between_halves"].median() > 0.8


def test_noise_outcome_forms_no_consensus() -> None:
    compositions, _, covariates = _data(signal=0.0, columns=GLYCAN_COLUMNS)
    outcome = pd.Series(
        np.random.default_rng(5).integers(0, 2, len(compositions)),
        index=compositions.index,
    )
    result = stability_search(
        compositions, outcome, covariates, n_pairs=3, max_balances=1, seed=0
    )
    assert result.consensus is None
    assert result.selection[["p_numerator", "p_denominator"]].to_numpy().max() < 0.7


def test_invalid_stability_settings_raise() -> None:
    compositions, outcome, covariates = _data(n=100)
    with pytest.raises(ValueError, match="threshold"):
        stability_search(compositions, outcome, covariates, threshold=0.5)
    with pytest.raises(ValueError, match="n_pairs"):
        stability_search(compositions, outcome, covariates, n_pairs=0)


def test_group_selection_counts_half_samples_not_peaks() -> None:
    rows = [
        # pair, half, peak, side: two G-peaks in one denominator count once.
        (1, 1, "a", "numerator"),
        (1, 1, "g1", "denominator"),
        (1, 1, "g2", "denominator"),
        (1, 2, "a", "numerator"),
        (1, 2, "m", "denominator"),
        (2, 1, "a", "numerator"),
        (2, 1, "g2", "denominator"),
        # pair 2, half 2 selected no balance; the full search is ignored.
        (0, 0, "m", "numerator"),
        (0, 0, "a", "denominator"),
    ]
    peaks = pd.DataFrame(
        [
            {
                "resample": 0 if pair == 0 else 2 * pair - 2 + half,
                "pair": pair,
                "half": half,
                "rank": 1,
                "peak": peak,
                "side": side,
            }
            for pair, half, peak, side in rows
        ]
    )
    shares = group_selection(
        peaks, {"A": ["a"], "G": ["g1", "g2"], "M": ["m"], "none": ["z"]}, 4
    ).set_index("group")
    assert shares.loc["A"].tolist() == [0.75, 0.0]
    assert shares.loc["G"].tolist() == [0.0, 0.5]
    assert shares.loc["M"].tolist() == [0.0, 0.25]
    assert shares.loc["none"].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="half-samples"):
        group_selection(peaks, {"A": ["a"]}, 2)


def test_singleton_groups_reproduce_peak_selection() -> None:
    compositions, outcome, covariates = _data(n=300, columns=GLYCAN_COLUMNS)
    result = stability_search(
        compositions, outcome, covariates, n_pairs=3, max_balances=1, seed=0
    )
    shares = group_selection(result.peaks, {peak: [peak] for peak in GLYCAN_COLUMNS}, 6)
    expected = result.selection.rename(columns={"peak": "group"})
    pd.testing.assert_frame_equal(
        shares.set_index("group").loc[GLYCAN_COLUMNS].reset_index(), expected
    )
