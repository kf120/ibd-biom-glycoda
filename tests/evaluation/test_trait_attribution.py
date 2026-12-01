"""Claim-driven verification of the trait attribution of logistic glycan scores."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.analysis.pipelines import make_preprocessors
from ibd_biom_glycoda.data.glycan_traits import TRAIT_BALANCES
from ibd_biom_glycoda.data.transformations import CLRProcessor
from ibd_biom_glycoda.evaluation.trait_attribution import (
    UNASSIGNED,
    WITHIN_TRAIT,
    attribute_to_traits,
    component_clr_coefficients,
    group_score_differences,
    residual_directions,
    unassigned_sources,
)
from tests.evaluation.test_error_analysis import (
    GP_COLUMNS,
    _compositions,
    _synthetic_loco,
)

BALANCES = {balance.name: balance for balance in TRAIT_BALANCES}
GALACTOSYLATION = BALANCES["agalactosylated_vs_galactosylated"]


@pytest.fixture(scope="module")
def synthetic():
    return _synthetic_loco()


def test_probe_recovers_the_analytic_zero_sum_coefficients(synthetic) -> None:
    results, compositions, _ = synthetic
    coefficients = component_clr_coefficients(
        results, pipeline="LR+Log", compositions=compositions
    )
    assert len(coefficients) == 4  # two held-out cohorts x two folds
    seed_result = results["raw"]["UK"]["LR+Log"][0]
    model, processor = seed_result["model"][0], seed_result["processor"][0]
    # Log features: score = sum_j (beta_j / scale_j) log x_j. Closure removes the
    # constant part, so the identified vector is the centered one.
    w = model.coef_[0][: len(GP_COLUMNS)] / processor.named_steps["scaler"].scale_
    row = coefficients.loc[
        coefficients["held_out_cohort"].eq("UK") & coefficients["fold_id"].eq(1)
    ].iloc[0]
    np.testing.assert_allclose(
        row[GP_COLUMNS].to_numpy(dtype=float), w - w.mean(), atol=1e-8
    )
    assert coefficients["max_nonlinearity"].max() < 1e-8


def test_probe_is_linear_through_the_scale_uncertain_clr_pipeline() -> None:
    def clr_pipeline():
        return make_preprocessors({"CLR": CLRProcessor(gamma=0.1, seed=0)}, ["CLR"])[
            "CLR"
        ]

    results, compositions, _ = _synthetic_loco(processor_factory=clr_pipeline)
    coefficients = component_clr_coefficients(
        results, pipeline="LR+Log", compositions=compositions
    )
    assert coefficients["max_nonlinearity"].max() < 1e-8
    np.testing.assert_allclose(coefficients[GP_COLUMNS].sum(axis=1), 0.0, atol=1e-10)


def _coefficient_frame(w: np.ndarray, cohort: str = "UK") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "held_out_cohort": cohort,
                "pipeline": "p",
                "predictor_set": "gp",
                "weight_strategy": "none",
                "seed": 0,
                "fold_id": 1,
                "max_nonlinearity": 0.0,
                **dict(zip(GP_COLUMNS, w, strict=True)),
            }
        ]
    )


@pytest.fixture(scope="module")
def population():
    rng = np.random.default_rng(3)
    compositions = pd.concat(
        [_compositions(60, rng, cohort) for cohort in ("UK", "US")]
    )
    cohorts = pd.Series(np.repeat(["UK", "US"], 60), index=compositions.index)
    return compositions, cohorts


def test_a_pure_trait_score_is_attributed_entirely_to_that_trait(population) -> None:
    compositions, cohorts = population
    w = 2.0 * GALACTOSYLATION.vector(GP_COLUMNS)
    result = attribute_to_traits(_coefficient_frame(w), compositions, cohorts)
    gamma = result.effects.set_index("balance")["gamma"]
    assert gamma[GALACTOSYLATION.name] == pytest.approx(2.0 * np.log(2.0))
    assert gamma.drop(GALACTOSYLATION.name).abs().max() < 1e-10
    shares = result.shares.set_index("family")["share"]
    assert shares["galactosylation"] == pytest.approx(1.0)
    assert abs(shares[UNASSIGNED]) < 1e-10


def test_a_score_outside_the_traits_is_entirely_unassigned(population) -> None:
    compositions, cohorts = population
    span = np.column_stack(
        [np.ones(len(GP_COLUMNS))] + [b.vector(GP_COLUMNS) for b in TRAIT_BALANCES]
    )
    q, _ = np.linalg.qr(span)
    draw = np.random.default_rng(1).normal(size=len(GP_COLUMNS))
    w = draw - q @ (q.T @ draw)
    result = attribute_to_traits(_coefficient_frame(w), compositions, cohorts)
    assert result.effects["gamma"].abs().max() < 1e-10
    assert result.shares.set_index("family").loc[UNASSIGNED, "share"] == pytest.approx(
        1.0
    )


def test_shares_sum_to_one_and_effects_use_development_sds(population) -> None:
    compositions, cohorts = population
    w = np.random.default_rng(2).normal(size=len(GP_COLUMNS))
    w -= w.mean()
    result = attribute_to_traits(
        _coefficient_frame(w, cohort="UK"), compositions, cohorts
    )
    assert result.shares["share"].sum() == pytest.approx(1.0)
    development = compositions.loc[cohorts.ne("UK")]
    sd = GALACTOSYLATION.values(development).std(ddof=1)
    row = result.effects.set_index("balance").loc[GALACTOSYLATION.name]
    assert row["gamma_per_sd"] == pytest.approx(row["gamma"] * sd)


def test_unassigned_sources_add_up_to_the_unassigned_share(population) -> None:
    compositions, cohorts = population
    w = np.random.default_rng(5).normal(size=len(GP_COLUMNS))
    w -= w.mean()
    frame = _coefficient_frame(w)
    unassigned = (
        attribute_to_traits(frame, compositions, cohorts)
        .shares.set_index("family")
        .loc[UNASSIGNED, "share"]
    )
    sources = unassigned_sources(frame, compositions, cohorts)
    assert set(sources["source"]) == {*residual_directions(GP_COLUMNS), WITHIN_TRAIT}
    assert sources["share"].sum() == pytest.approx(unassigned)


def test_a_gp20_only_score_is_attributed_to_the_unannotated_source(population) -> None:
    compositions, cohorts = population
    (w,) = residual_directions(GP_COLUMNS)["unannotated"]
    shares = unassigned_sources(_coefficient_frame(w), compositions, cohorts).set_index(
        "source"
    )["share"]
    assert shares["unannotated"] == pytest.approx(1.0)
    assert shares.drop("unannotated").abs().max() < 1e-10


def test_group_differences_add_up_to_the_score_difference(population) -> None:
    compositions, cohorts = population
    w = np.random.default_rng(6).normal(size=len(GP_COLUMNS))
    w -= w.mean()
    groups = pd.Series(
        np.tile(["F", "M"], len(compositions) // 2), index=compositions.index
    )
    include = pd.Series(np.arange(len(compositions)) % 3 != 0, index=compositions.index)
    table = group_score_differences(
        _coefficient_frame(w),
        compositions,
        cohorts,
        groups,
        first="F",
        second="M",
        include=include,
    )
    in_uk = cohorts.eq("UK") & include
    scores = np.log(compositions) @ w
    expected = (
        scores[in_uk & groups.eq("F")].mean() - scores[in_uk & groups.eq("M")].mean()
    )
    assert table["difference"].sum() == pytest.approx(expected)
    assert set(table["family"]) == {b.family for b in TRAIT_BALANCES} | {UNASSIGNED}


def test_a_pure_trait_difference_lands_in_that_family(population) -> None:
    compositions, cohorts = population
    groups = pd.Series(
        np.tile(["F", "M"], len(compositions) // 2), index=compositions.index
    )
    table = group_score_differences(
        _coefficient_frame(GALACTOSYLATION.vector(GP_COLUMNS)),
        compositions,
        cohorts,
        groups,
        first="F",
        second="M",
    ).set_index("family")["difference"]
    assert table.drop("galactosylation").abs().max() < 1e-10
