"""Claim-driven verification of the glycan annotation and trait balances."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.analysis.association import compute_logratio_balance
from ibd_biom_glycoda.data.glycan_traits import (
    AGALACTOSYLATED_PEAKS,
    GALACTOSYLATED_PEAKS,
    NEUTRAL_G1_PEAKS,
    NEUTRAL_G2_PEAKS,
    PEAK_ANNOTATIONS,
    PEAK_COLUMNS,
    SIALYLATED_PEAKS,
    TRAIT_BALANCES,
    TraitBalance,
    amalgamated_balance_frame,
    heterogeneity_contrast_frame,
    node_balance_frame,
    parse_oxford_name,
    percentage_trait_frame,
    summed_logratio_frame,
    trait_balance_frame,
    trait_balance_inner_products,
    weighted_balance_frame,
)

COLUMNS = list(PEAK_COLUMNS.values())
BY_COLUMN = {annotation.column: annotation for annotation in PEAK_ANNOTATIONS}
BALANCES = {balance.name: balance for balance in TRAIT_BALANCES}
# The one pair whose directions are not orthogonal: matched fucose and bisection
# nodes share glycans (e.g. A2, FA2, A2B). Declared, not hidden.
NON_ORTHOGONAL_PAIR = {"afucosylated_vs_fucosylated", "bisected_vs_nonbisected"}


def _compositions(n: int = 40, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = np.exp(rng.normal(0.0, 1.0, size=(n, len(COLUMNS))))
    return pd.DataFrame(100 * raw / raw.sum(axis=1, keepdims=True), columns=COLUMNS)


# --- Annotation --------------------------------------------------------------

# (kind, antennae, galactoses, sialic_acids, core_fucose, bisecting), written
# out by hand from Table S1 independently of the parser.
EXPECTED_ATTRIBUTES = {
    "GP1": ("complex", 1, 0, 0, True, False),
    "GP2": ("complex", 2, 0, 0, False, False),
    "GP3": ("complex", 2, 0, 0, False, True),
    "GP4": ("complex", 2, 0, 0, True, False),
    "GP5": ("high_mannose", None, None, None, None, None),
    "GP6": ("complex", 2, 0, 0, True, True),
    "GP7": ("complex", 2, 1, 0, False, False),
    "GP8": ("complex", 2, 1, 0, True, False),
    "GP9": ("complex", 2, 1, 0, True, False),
    "GP10": ("complex", 2, 1, 0, True, True),
    "GP11": ("complex", 2, 1, 0, True, True),
    "GP12": ("complex", 2, 2, 0, False, False),
    "GP13": ("complex", 2, 2, 0, False, True),
    "GP14": ("complex", 2, 2, 0, True, False),
    "GP15": ("complex", 2, 2, 0, True, True),
    "GP16": ("complex", 2, 1, 1, True, False),
    "GP17": ("complex", 2, 2, 1, False, False),
    "GP18": ("complex", 2, 2, 1, True, False),
    "GP19": ("complex", 2, 2, 1, True, True),
    "GP20": ("unannotated", None, None, None, None, None),
    "GP21": ("complex", 2, 2, 2, False, False),
    "GP22": ("complex", 2, 2, 2, False, True),
    "GP23": ("complex", 2, 2, 2, True, False),
    "GP24": ("complex", 2, 2, 2, True, True),
}


def test_parsed_attributes_match_hand_annotation() -> None:
    parsed = {
        s.peak: (
            s.kind,
            s.antennae,
            s.galactoses,
            s.sialic_acids,
            s.core_fucose,
            s.bisecting,
        )
        for s in PEAK_ANNOTATIONS
    }
    assert parsed == EXPECTED_ATTRIBUTES


def test_column_names_match_the_legacy_dataset_mapping() -> None:
    legacy = {
        "GP1": "FA1",
        "GP2": "A2",
        "GP3": "A2B",
        "GP4": "FA2",
        "GP5": "M5",
        "GP6": "FA2B",
        "GP7": "A2G1",
        "GP8": "FA2_6_G1",
        "GP9": "FA2_3_G1",
        "GP10": "FA2_6_BG1",
        "GP11": "FA2_3_BG1",
        "GP12": "A2G2",
        "GP13": "A2BG2",
        "GP14": "FA2G2",
        "GP15": "FA2BG2",
        "GP16": "FA2G1S1",
        "GP17": "A2G2S1",
        "GP18": "FA2G2S1",
        "GP19": "FA2BG2S1",
        "GP20": "_",
        "GP21": "A2G2S2",
        "GP22": "A2BG2S2",
        "GP23": "FA2G2S2",
        "GP24": "FA2BG2S2",
    }
    assert dict(PEAK_COLUMNS) == {gp: f"{gp}_{name}" for gp, name in legacy.items()}


def test_derived_peak_groups_match_the_prespecified_literals() -> None:
    assert AGALACTOSYLATED_PEAKS == (
        "GP1_FA1",
        "GP2_A2",
        "GP3_A2B",
        "GP4_FA2",
        "GP6_FA2B",
    )
    assert GALACTOSYLATED_PEAKS == (
        "GP7_A2G1",
        "GP8_FA2_6_G1",
        "GP9_FA2_3_G1",
        "GP10_FA2_6_BG1",
        "GP11_FA2_3_BG1",
        "GP12_A2G2",
        "GP13_A2BG2",
        "GP14_FA2G2",
        "GP15_FA2BG2",
        "GP16_FA2G1S1",
        "GP17_A2G2S1",
        "GP18_FA2G2S1",
        "GP19_FA2BG2S1",
        "GP21_A2G2S2",
        "GP22_A2BG2S2",
        "GP23_FA2G2S2",
        "GP24_FA2BG2S2",
    )
    assert NEUTRAL_G1_PEAKS == (
        "GP7_A2G1",
        "GP8_FA2_6_G1",
        "GP9_FA2_3_G1",
        "GP10_FA2_6_BG1",
        "GP11_FA2_3_BG1",
    )
    assert NEUTRAL_G2_PEAKS == ("GP12_A2G2", "GP13_A2BG2", "GP14_FA2G2", "GP15_FA2BG2")
    assert SIALYLATED_PEAKS == (
        "GP16_FA2G1S1",
        "GP17_A2G2S1",
        "GP18_FA2G2S1",
        "GP19_FA2BG2S1",
        "GP21_A2G2S2",
        "GP22_A2BG2S2",
        "GP23_FA2G2S2",
        "GP24_FA2BG2S2",
    )


def test_downstream_modules_use_the_canonical_groups() -> None:
    from ibd_biom_glycoda.analysis import pipelines
    from ibd_biom_glycoda.evaluation import error_analysis

    assert pipelines.AGALACTOSYLATED_PEAKS is AGALACTOSYLATED_PEAKS
    assert pipelines.GALACTOSYLATED_PEAKS is GALACTOSYLATED_PEAKS
    assert error_analysis.NEUTRAL_G1_PEAKS is NEUTRAL_G1_PEAKS
    assert error_analysis.NEUTRAL_G2_PEAKS is NEUTRAL_G2_PEAKS
    assert error_analysis.SIALYLATED_PEAKS is SIALYLATED_PEAKS


@pytest.mark.parametrize("name", ["FA2G1S2", "XA2", "FA2[4]G1", "A3G3", "M5G1", "FM5"])
def test_unsupported_or_impossible_oxford_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        parse_oxford_name("GPx", name)


# --- Balance geometry --------------------------------------------------------


@pytest.mark.parametrize("balance", TRAIT_BALANCES, ids=lambda b: b.name)
def test_every_balance_is_a_unit_zero_sum_direction(balance: TraitBalance) -> None:
    vector = balance.vector(COLUMNS)
    assert np.isclose(np.linalg.norm(vector), 1.0)
    assert np.isclose(vector.sum(), 0.0, atol=1e-12)


@pytest.mark.parametrize("balance", TRAIT_BALANCES, ids=lambda b: b.name)
def test_no_balance_uses_gp20_or_separates_arm_isomers(
    balance: TraitBalance,
) -> None:
    vector = pd.Series(balance.vector(COLUMNS), index=COLUMNS)
    assert vector["GP20__"] == 0.0
    assert vector["GP8_FA2_6_G1"] == vector["GP9_FA2_3_G1"]
    assert vector["GP10_FA2_6_BG1"] == vector["GP11_FA2_3_BG1"]


def test_directions_are_orthogonal_except_the_declared_pair() -> None:
    products = trait_balance_inner_products()
    for first in products.index:
        for second in products.columns:
            value = products.loc[first, second]
            if first == second:
                assert np.isclose(value, 1.0)
            elif {first, second} == NON_ORTHOGONAL_PAIR:
                assert abs(value) > 1e-3
            else:
                assert np.isclose(value, 0.0, atol=1e-12), (first, second)


@pytest.mark.parametrize(
    ("name", "attribute"),
    [
        ("afucosylated_vs_fucosylated", "core_fucose"),
        ("bisected_vs_nonbisected", "bisecting"),
    ],
)
def test_matched_nodes_contrast_glycans_differing_only_in_their_trait(
    name: str, attribute: str
) -> None:
    other = (
        "antennae",
        "galactoses",
        "sialic_acids",
        {"core_fucose": "bisecting", "bisecting": "core_fucose"}[attribute],
    )
    for numerator, denominator in BALANCES[name].nodes:
        members = [BY_COLUMN[peak] for peak in (*numerator, *denominator)]
        assert len({tuple(getattr(s, a) for a in other) for s in members}) == 1
        assert len({getattr(BY_COLUMN[p], attribute) for p in numerator}) == 1
        assert len({getattr(BY_COLUMN[p], attribute) for p in denominator}) == 1
        assert getattr(BY_COLUMN[numerator[0]], attribute) != getattr(
            BY_COLUMN[denominator[0]], attribute
        )
    # Numerator orientation: afucosylated and bisected glycans respectively.
    expected_numerator_value = {"core_fucose": False, "bisecting": True}[attribute]
    assert all(
        getattr(BY_COLUMN[p], attribute) == expected_numerator_value
        for numerator, _ in BALANCES[name].nodes
        for p in numerator
    )


def test_balance_construction_rejects_overlapping_nodes() -> None:
    with pytest.raises(ValueError, match="sharing peaks"):
        TraitBalance("bad", "f", "bad", "", ((("a",), ("b",)), (("b",), ("c",))))


# --- Balance values ----------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [b.name for b in TRAIT_BALANCES if len(b.nodes) == 1],
)
def test_single_node_balances_match_the_association_balance(name: str) -> None:
    compositions = _compositions()
    ((numerator, denominator),) = BALANCES[name].nodes
    expected = compute_logratio_balance(compositions, numerator, denominator)
    pd.testing.assert_series_equal(
        BALANCES[name].values(compositions), expected, check_names=False
    )


def test_matched_balance_is_scaled_sum_of_its_node_balances() -> None:
    compositions = _compositions()
    balance = BALANCES["bisected_vs_nonbisected"]
    nodes = [compute_logratio_balance(compositions, n, d) for n, d in balance.nodes]
    expected = sum(nodes) / np.sqrt(len(nodes))
    np.testing.assert_allclose(balance.values(compositions), expected, atol=1e-12)


def test_balances_are_invariant_to_row_scale() -> None:
    compositions = _compositions()
    factors = np.random.default_rng(3).uniform(0.1, 50.0, size=(len(compositions), 1))
    pd.testing.assert_frame_equal(
        trait_balance_frame(compositions),
        trait_balance_frame(compositions * factors),
    )


def test_balances_do_not_depend_on_gp20() -> None:
    compositions = _compositions()
    without = compositions.drop(columns="GP20__")
    without = 100 * without.div(without.sum(axis=1), axis=0)
    pd.testing.assert_frame_equal(
        trait_balance_frame(compositions), trait_balance_frame(without)
    )


@pytest.mark.parametrize("moved", TRAIT_BALANCES, ids=lambda b: b.name)
def test_perturbation_moves_balances_by_their_inner_products(
    moved: TraitBalance,
) -> None:
    compositions = _compositions()
    delta = 0.7
    shifted = compositions * np.exp(delta * moved.vector(COLUMNS))
    change = trait_balance_frame(shifted, log_base=np.e) - trait_balance_frame(
        compositions, log_base=np.e
    )
    expected = delta * trait_balance_inner_products().loc[moved.name]
    for name, value in expected.items():
        np.testing.assert_allclose(change[name], value, atol=1e-10)


def test_values_reject_non_positive_and_missing_peaks() -> None:
    compositions = _compositions()
    balance = BALANCES["agalactosylated_vs_galactosylated"]
    with pytest.raises(KeyError):
        balance.values(compositions.drop(columns="GP4_FA2"))
    zeroed = compositions.copy()
    zeroed.loc[0, "GP4_FA2"] = 0.0
    with pytest.raises(ValueError):
        balance.values(zeroed)
    # A zero in a peak the balance does not use is irrelevant to it.
    zeroed_gp20 = compositions.copy()
    zeroed_gp20.loc[0, "GP20__"] = 0.0
    balance.values(zeroed_gp20)


# --- Conventional percentage traits ------------------------------------------


def test_percentage_trait_is_the_numerator_share_of_the_balance_peaks() -> None:
    compositions = _compositions()
    balance = BALANCES["agalactosylated_vs_galactosylated"]
    expected = (
        100
        * compositions[list(AGALACTOSYLATED_PEAKS)].sum(axis=1)
        / compositions[[*AGALACTOSYLATED_PEAKS, *GALACTOSYLATED_PEAKS]].sum(axis=1)
    )
    pd.testing.assert_series_equal(
        balance.percentage(compositions), expected, check_names=False
    )


def test_matched_percentage_pools_numerators_over_nodes() -> None:
    compositions = _compositions()
    balance = BALANCES["bisected_vs_nonbisected"]
    bisected = [p for n, _ in balance.nodes for p in n]
    nonbisected = [p for _, d in balance.nodes for p in d]
    expected = (
        100
        * compositions[bisected].sum(axis=1)
        / compositions[bisected + nonbisected].sum(axis=1)
    )
    np.testing.assert_allclose(balance.percentage(compositions), expected)


def test_percentage_traits_are_bounded_scale_free_and_ignore_gp20() -> None:
    compositions = _compositions()
    traits = percentage_trait_frame(compositions)
    assert list(traits.columns) == [f"{b.name}_pct" for b in TRAIT_BALANCES]
    assert ((traits > 0) & (traits < 100)).all().all()
    scaled = compositions * np.random.default_rng(1).uniform(
        0.5, 9.0, size=(len(compositions), 1)
    )
    pd.testing.assert_frame_equal(traits, percentage_trait_frame(scaled))
    without = compositions.drop(columns="GP20__")
    pd.testing.assert_frame_equal(traits, percentage_trait_frame(without))


def test_percentage_and_balance_move_in_the_same_direction() -> None:
    compositions = _compositions()
    for balance in TRAIT_BALANCES:
        shifted = compositions * np.exp(0.3 * balance.vector(COLUMNS))
        assert (balance.percentage(shifted) > balance.percentage(compositions)).all(), (
            balance.name
        )


def test_a_galactosylation_shift_moves_pooled_percentages_but_not_matched_balances() -> (
    None
):
    """Pooled shares mix strata; matched balances compare within them."""
    compositions = _compositions()
    g0 = [p for p in COLUMNS if p in AGALACTOSYLATED_PEAKS]
    shifted = compositions * np.exp(0.5 * np.isin(COLUMNS, g0))
    for name in ("afucosylated_vs_fucosylated", "bisected_vs_nonbisected"):
        balance = BALANCES[name]
        np.testing.assert_allclose(
            balance.values(shifted), balance.values(compositions), atol=1e-12
        )
        assert (
            np.abs(
                balance.percentage(shifted) - balance.percentage(compositions)
            ).mean()
            > 0.1
        )


def test_balances_reproduce_the_error_analysis_directions() -> None:
    """The first three balances are the three directions the error-analysis notebooks used before."""
    from ibd_biom_glycoda.evaluation.error_analysis import GLYCAN_DIRECTIONS

    compositions = _compositions()
    for direction in GLYCAN_DIRECTIONS:
        balance = BALANCES[direction.name]
        np.testing.assert_allclose(
            balance.unit_vector(COLUMNS), direction.unit_vector(COLUMNS), atol=1e-12
        )
        pd.testing.assert_series_equal(
            balance.balance(compositions), direction.balance(compositions)
        )
        assert set(balance.numerator_peaks) == set(direction.numerator)
        assert set(balance.denominator_peaks) == set(direction.denominator)


# --- Node coordinates and heterogeneity contrasts ----------------------------


@pytest.mark.parametrize(
    "name", ["afucosylated_vs_fucosylated", "bisected_vs_nonbisected"]
)
def test_pooled_balance_is_the_scaled_sum_of_node_coordinates(name: str) -> None:
    compositions = _compositions()
    balance = BALANCES[name]
    nodes = node_balance_frame(compositions, balance)
    assert nodes.shape[1] == len(balance.nodes)
    np.testing.assert_allclose(
        nodes.sum(axis=1) / np.sqrt(nodes.shape[1]), balance.values(compositions)
    )


@pytest.mark.parametrize(
    "name", ["afucosylated_vs_fucosylated", "bisected_vs_nonbisected"]
)
def test_contrasts_complete_the_pooled_balance_to_the_node_space(name: str) -> None:
    compositions = _compositions()
    balance = BALANCES[name]
    nodes = node_balance_frame(compositions, balance).to_numpy()
    contrasts = heterogeneity_contrast_frame(compositions, balance).to_numpy()
    pooled = balance.values(compositions).to_numpy()[:, None]
    assert contrasts.shape[1] == len(balance.nodes) - 1
    # Pooled and contrasts are an orthonormal re-expression of the node coordinates.
    combined = np.hstack([pooled, contrasts])
    np.testing.assert_allclose((combined**2).sum(axis=1), (nodes**2).sum(axis=1))
    # Shifting every node by the same amount moves only the pooled balance.
    shifted = compositions * np.exp(0.4 * balance.vector(COLUMNS))
    np.testing.assert_allclose(
        heterogeneity_contrast_frame(shifted, balance).to_numpy(), contrasts, atol=1e-10
    )


def test_single_node_balances_have_no_contrasts() -> None:
    with pytest.raises(ValueError):
        heterogeneity_contrast_frame(
            _compositions(), BALANCES["agalactosylated_vs_galactosylated"]
        )


# --- Rare-peak robust variants -----------------------------------------------


def test_equal_weights_reproduce_the_geometric_mean_balances() -> None:
    compositions = _compositions()
    weighted = weighted_balance_frame(compositions, {column: 1.0 for column in COLUMNS})
    pd.testing.assert_frame_equal(
        weighted, trait_balance_frame(compositions), atol=1e-12
    )


def test_amalgamation_leaves_single_peak_nodes_unchanged_and_sums_groups() -> None:
    compositions = _compositions()
    pair = TraitBalance("pair", "test", "pair", "pair", ((("GP2_A2",), ("GP4_FA2",)),))
    pd.testing.assert_series_equal(
        amalgamated_balance_frame(compositions, [pair])["pair"],
        pair.values(compositions),
        atol=1e-12,
    )
    balance = BALANCES["agalactosylated_vs_galactosylated"]
    ((numerator, denominator),) = balance.nodes
    r, s = len(numerator), len(denominator)
    expected = np.sqrt(r * s / (r + s)) * (
        np.log2(
            compositions[list(numerator)].sum(axis=1)
            / compositions[list(denominator)].sum(axis=1)
        )
        - np.log2(r / s)
    )
    np.testing.assert_allclose(
        amalgamated_balance_frame(compositions, [balance])[balance.name], expected
    )


def test_variants_are_unaffected_by_closure() -> None:
    compositions = _compositions()
    factors = np.random.default_rng(3).uniform(0.1, 50.0, size=(len(compositions), 1))
    weights = compositions.mean().to_dict()
    pd.testing.assert_frame_equal(
        weighted_balance_frame(compositions, weights),
        weighted_balance_frame(compositions * factors, weights),
    )
    pd.testing.assert_frame_equal(
        amalgamated_balance_frame(compositions),
        amalgamated_balance_frame(compositions * factors),
    )


def test_a_rare_peak_moves_the_weighted_and_amalgamated_balances_far_less() -> None:
    compositions = _compositions()
    compositions["GP4_FA2"] *= (
        200  # make FA2 the dominant agalactosylated peak, as in IgG
    )
    compositions = 100 * compositions.div(compositions.sum(axis=1), axis=0)
    moved = compositions.copy()
    moved["GP1_FA1"] *= 10  # a tenfold change in a rare agalactosylated peak
    moved = 100 * moved.div(moved.sum(axis=1), axis=0)
    name = "agalactosylated_vs_galactosylated"
    weights = compositions.mean().to_dict()

    def shift(frame_function):
        return float(
            (frame_function(moved)[name] - frame_function(compositions)[name])
            .abs()
            .median()
        )

    geometric = shift(trait_balance_frame)
    assert shift(lambda frame: weighted_balance_frame(frame, weights)) < 0.2 * geometric
    assert shift(amalgamated_balance_frame) < 0.2 * geometric


def test_weights_must_cover_every_peak_and_be_positive() -> None:
    compositions = _compositions()
    with pytest.raises(KeyError):
        weighted_balance_frame(compositions, {"GP1_FA1": 1.0})
    with pytest.raises(ValueError):
        weighted_balance_frame(
            compositions, {**{column: 1.0 for column in COLUMNS}, "GP1_FA1": 0.0}
        )


def test_summed_logratio_is_the_logit_of_the_percentage_trait() -> None:
    compositions = _compositions()
    percentages = percentage_trait_frame(compositions).to_numpy()
    expected = np.log2(percentages / (100 - percentages))
    np.testing.assert_allclose(
        summed_logratio_frame(compositions).to_numpy(), expected, atol=1e-12
    )
    assert list(summed_logratio_frame(compositions).columns) == [
        f"{b.name}_slr" for b in TRAIT_BALANCES
    ]


def test_summed_logratio_ignores_closure_and_other_peaks() -> None:
    compositions = _compositions()
    factors = np.random.default_rng(5).uniform(0.1, 50.0, size=(len(compositions), 1))
    pd.testing.assert_frame_equal(
        summed_logratio_frame(compositions),
        summed_logratio_frame(compositions * factors),
    )
    without = compositions.drop(columns="GP20__")
    pd.testing.assert_frame_equal(
        summed_logratio_frame(compositions), summed_logratio_frame(without)
    )


# --- Formulas printed in Table S2(C) ------------------------------------------


def _log2_geometric_mean(frame: pd.DataFrame, group) -> np.ndarray:
    return np.log2(frame[list(group)].to_numpy(dtype=float)).mean(axis=1)


@pytest.mark.parametrize("balance", TRAIT_BALANCES, ids=lambda b: b.name)
def test_table_s2c_formulas_reproduce_every_trait(balance: TraitBalance) -> None:
    # Balance: (1/sqrt(k)) * sum over the k groups or matched pairs of
    # sqrt(r*s/(r+s)) * log2[g(+)/g(-)]; k = 1 for a single pair of groups.
    # Amalgamated log-ratio: log2[sum(+)/sum(-)], pooling the pairs' peaks.
    compositions = _compositions()
    k = len(balance.nodes)
    expected = sum(
        np.sqrt(len(num) * len(den) / (len(num) + len(den)))
        * (
            _log2_geometric_mean(compositions, num)
            - _log2_geometric_mean(compositions, den)
        )
        for num, den in balance.nodes
    ) / np.sqrt(k)
    np.testing.assert_allclose(balance.values(compositions), expected, atol=1e-12)
    amalgamated = np.log2(
        compositions[list(balance.numerator_peaks)].sum(axis=1)
        / compositions[list(balance.denominator_peaks)].sum(axis=1)
    )
    np.testing.assert_allclose(
        summed_logratio_frame(compositions, [balance]).iloc[:, 0],
        amalgamated,
        atol=1e-12,
    )
