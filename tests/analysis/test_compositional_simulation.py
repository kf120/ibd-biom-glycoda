"""Claim-driven verification of the attribution and detection simulation studies."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import helmert

from ibd_biom_glycoda.analysis.compositional_simulation import (
    DETECTION_METHODS,
    _bh_reject,
    _detection_p_values,
    balance_matrix,
    direction_orthogonal_to_balances,
    draw_two_groups,
    estimate_n80,
    hotelling_two_sample_p,
    localized_log_shift,
    perturb_compositions,
    run_attribution_study,
    run_detection_study,
    simes_p,
    unit_direction,
    welch_tests,
)
from ibd_biom_glycoda.data.glycan_traits import (
    AGALACTOSYLATED_PEAKS,
    PEAK_COLUMNS,
    TRAIT_BALANCES,
    trait_balance_frame,
)

COLUMNS = list(PEAK_COLUMNS.values())


def _reference(n: int = 300, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    center = rng.normal(0.0, 1.0, size=len(COLUMNS))
    logs = (
        center
        + rng.normal(0.0, 0.3, size=(n, len(COLUMNS)))
        + rng.normal(0.0, 0.3, size=(n, 1)) * np.linspace(-1, 1, len(COLUMNS))
    )
    raw = np.exp(logs)
    return pd.DataFrame(100 * raw / raw.sum(axis=1, keepdims=True), columns=COLUMNS)


# --- Generator ---------------------------------------------------------------


def test_raising_one_group_equals_lowering_all_others() -> None:
    """Relative data cannot say which glycans changed in absolute amount."""
    reference = _reference(20)
    others = [c for c in COLUMNS if c not in AGALACTOSYLATED_PEAKS]
    up = perturb_compositions(
        reference, localized_log_shift(COLUMNS, AGALACTOSYLATED_PEAKS, np.log(1.5))
    )
    down = perturb_compositions(
        reference, localized_log_shift(COLUMNS, others, -np.log(1.5))
    )
    pd.testing.assert_frame_equal(up, down)


def test_localized_shift_preserves_closure_and_ratios_among_unchanged_peaks() -> None:
    reference = _reference(20)
    shifted = perturb_compositions(
        reference, localized_log_shift(COLUMNS, AGALACTOSYLATED_PEAKS, 0.7)
    )
    np.testing.assert_allclose(shifted.sum(axis=1), reference.sum(axis=1))
    others = [c for c in COLUMNS if c not in AGALACTOSYLATED_PEAKS]
    np.testing.assert_allclose(
        shifted[others].div(shifted[others[0]], axis=0),
        reference[others].div(reference[others[0]], axis=0),
    )


def test_balance_change_under_a_shift_is_the_exact_inner_product() -> None:
    reference = _reference(30)
    shift = localized_log_shift(COLUMNS, AGALACTOSYLATED_PEAKS, 0.4)
    change = trait_balance_frame(
        perturb_compositions(reference, shift)
    ) - trait_balance_frame(reference)
    expected = shift.to_numpy() @ balance_matrix(COLUMNS)
    np.testing.assert_allclose(
        change.to_numpy(), np.tile(expected, (len(reference), 1)), atol=1e-10
    )


def test_draws_are_reproducible_and_null_draws_are_unshifted() -> None:
    reference = _reference()
    zero = pd.Series(0.0, index=COLUMNS)
    first = draw_two_groups(reference, 10, zero, np.random.default_rng(1))
    second = draw_two_groups(reference, 10, zero, np.random.default_rng(1))
    np.testing.assert_array_equal(first[0], second[0])
    assert set(map(tuple, np.round(first[0], 10))) <= set(
        map(tuple, np.round(reference.to_numpy(), 10))
    )


def test_orthogonal_direction_leaves_every_balance_unchanged() -> None:
    direction = direction_orthogonal_to_balances(COLUMNS, np.random.default_rng(0))
    assert np.isclose(np.linalg.norm(direction), 1.0)
    assert abs(direction.sum()) < 1e-12
    np.testing.assert_allclose(
        direction.to_numpy() @ balance_matrix(COLUMNS), 0.0, atol=1e-12
    )


def test_unit_direction_rejects_constant_shift() -> None:
    with pytest.raises(ValueError):
        unit_direction(pd.Series(1.0, index=COLUMNS))


# --- Tests -------------------------------------------------------------------


def test_welch_matches_scipy() -> None:
    rng = np.random.default_rng(3)
    values = np.vstack([rng.normal(0, 1, (25, 3)), rng.normal(0.5, 2, (40, 3))])
    groups = np.repeat([0, 1], [25, 40])
    result = welch_tests(values, groups)
    expected = stats.ttest_ind(
        values[groups == 1], values[groups == 0], equal_var=False
    )
    np.testing.assert_allclose(result["p"], expected.pvalue, rtol=1e-10)


def test_simes_rejects_exactly_when_bh_makes_a_discovery() -> None:
    rng = np.random.default_rng(8)
    for _ in range(2000):
        p = rng.uniform(size=12) ** rng.uniform(0.3, 3.0)
        assert (simes_p(p) <= 0.05) == _bh_reject(p, 0.05).any()


def test_hotelling_matches_t_test_squared_in_one_dimension() -> None:
    rng = np.random.default_rng(9)
    values = rng.normal(size=(50, 1)) + np.repeat([0.0, 0.4], 25)[:, None]
    groups = np.repeat([0, 1], 25)
    expected = stats.ttest_ind(values[groups == 1, 0], values[groups == 0, 0]).pvalue
    assert hotelling_two_sample_p(values, groups) == pytest.approx(expected, rel=1e-10)


def test_full_logratio_test_does_not_depend_on_the_ilr_basis() -> None:
    reference = _reference()
    values, groups = draw_two_groups(
        reference,
        40,
        localized_log_shift(COLUMNS, AGALACTOSYLATED_PEAKS, 0.1),
        np.random.default_rng(2),
    )
    clr = np.log(values) - np.log(values).mean(axis=1, keepdims=True)
    helmert_basis = helmert(len(COLUMNS), full=False).T
    rotation, _ = np.linalg.qr(
        np.random.default_rng(5).normal(size=(len(COLUMNS) - 1,) * 2)
    )
    first = hotelling_two_sample_p(clr @ helmert_basis, groups)
    second = hotelling_two_sample_p(clr @ helmert_basis @ rotation, groups)
    assert first == pytest.approx(second, rel=1e-8)


# --- Studies -----------------------------------------------------------------


def test_every_global_test_holds_size_under_the_null() -> None:
    reference = _reference()
    power = run_detection_study(
        reference,
        {"null": None},
        magnitude=1.0,
        sizes=[30],
        n_replicates=600,
        random_state=12,
    )
    # Nominal 0.05; Simes is conservative under dependence, never anti-conservative.
    assert power["rejection_rate"].max() <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 600)


def test_balances_are_blind_to_a_direction_orthogonal_to_them() -> None:
    reference = _reference()
    blind = direction_orthogonal_to_balances(COLUMNS, np.random.default_rng(0))
    power = run_detection_study(
        reference,
        {"blind": blind},
        magnitude=0.6,
        sizes=[60],
        n_replicates=200,
        random_state=3,
    ).set_index("method")["rejection_rate"]
    assert power["balance_hotelling"] <= 0.1
    assert power["full_logratio_hotelling"] >= 0.8


def test_attribution_flags_unchanged_peaks_while_balances_stay_calibrated() -> None:
    reference = _reference()
    scenario = {
        "g0_up": localized_log_shift(COLUMNS, AGALACTOSYLATED_PEAKS, np.log(1.5))
    }
    result = run_attribution_study(
        reference, scenario, n_per_group=150, n_replicates=200, random_state=1
    )
    unchanged = result.peaks.loc[
        ~result.peaks["absolute_change"]
        & result.peaks["representation"].eq("percentage")
    ]
    # Closure forces every unchanged percentage down; many are flagged as decreased.
    assert unchanged["decrease_rate"].max() > 0.5
    assert unchanged["increase_rate"].max() == 0.0
    balances = result.balances.set_index("balance")
    assert balances.loc["agalactosylated_vs_galactosylated", "rejection_rate"] > 0.95
    # Balances whose true shift is zero are rejected at about the nominal rate,
    # and every balance interval covers its true shift at about 95%.
    null_balances = balances.loc[balances["true_shift"].abs() < 1e-12]
    assert len(null_balances) >= 4
    assert null_balances["rejection_rate"].max() <= 0.05 + 3 * np.sqrt(
        0.05 * 0.95 / 200
    )
    assert (
        balances["coverage"].between(0.95 - 3 * np.sqrt(0.05 * 0.95 / 200), 1.0).all()
    )


def test_n80_interpolates_in_log_size_and_reports_unreached_targets() -> None:
    power = pd.DataFrame(
        {
            "direction": ["d"] * 6,
            "method": ["a"] * 3 + ["b"] * 3,
            "n_per_group": [20, 40, 80] * 2,
            "rejection_rate": [0.2, 0.6, 1.0, 0.1, 0.2, 0.3],
        }
    )
    n80 = estimate_n80(power).set_index("method")
    assert n80.loc["a", "n80_per_group"] == pytest.approx(
        np.exp(np.log(40) + 0.5 * np.log(2))
    )
    assert np.isnan(n80.loc["b", "n80_per_group"])
    assert not n80["at_smallest_size"].any()
    saturated = power.assign(rejection_rate=0.9)
    assert estimate_n80(saturated)["at_smallest_size"].all()


def test_detection_methods_are_all_reported() -> None:
    reference = _reference()
    values, groups = draw_two_groups(
        reference, 20, pd.Series(0.0, index=COLUMNS), np.random.default_rng(0)
    )
    p = _detection_p_values(
        values, groups, balance_matrix(COLUMNS), helmert(len(COLUMNS), full=False).T
    )
    assert set(p) == set(DETECTION_METHODS)
    assert len(TRAIT_BALANCES) == balance_matrix(COLUMNS).shape[1]
