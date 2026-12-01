"""Claim-driven verification of the Aitchison-geometry error diagnostics."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.data.glycan_traits import TRAIT_BALANCES
from ibd_biom_glycoda.data.transformations import centered_logratios
from ibd_biom_glycoda.evaluation.error_geometry import (
    displacement_from_controls,
    geometry_coordinates,
    neighbor_case_fraction,
)
from tests.evaluation.test_error_analysis import GP_COLUMNS, _compositions

GALACTOSYLATION = TRAIT_BALANCES[0]


@pytest.fixture(scope="module")
def population():
    rng = np.random.default_rng(11)
    compositions = pd.concat(
        [_compositions(40, rng, cohort) for cohort in ("UK", "US", "NL")]
    )
    cohorts = pd.Series(np.repeat(["UK", "US", "NL"], 40), index=compositions.index)
    outcomes = pd.Series(np.tile([0, 1], 60), index=compositions.index)
    return compositions, cohorts, outcomes


def test_clr_coordinates_give_aitchison_distances(population) -> None:
    compositions, _, _ = population
    coordinates = geometry_coordinates(compositions).to_numpy()
    nearest = np.array(
        [np.sort(np.linalg.norm(coordinates - row, axis=1))[1] for row in coordinates]
    )
    # Aitchison distance: Euclidean distance between CLR profiles.
    clr = centered_logratios(compositions).to_numpy()
    distances = np.linalg.norm(clr[:, None] - clr[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    np.testing.assert_allclose(nearest, distances.min(axis=1))


def test_trait_subspace_distances_never_exceed_full_distances(population) -> None:
    compositions, _, _ = population
    full = geometry_coordinates(compositions).to_numpy()
    traits = geometry_coordinates(compositions, space="traits").to_numpy()
    assert traits.shape[1] == len(TRAIT_BALANCES)
    full_d = np.linalg.norm(full[:, None] - full[None], axis=2)
    trait_d = np.linalg.norm(traits[:, None] - traits[None], axis=2)
    assert (trait_d <= full_d + 1e-10).all()


def test_displacement_splits_exactly_and_aligns_with_the_model(population) -> None:
    compositions, cohorts, outcomes = population
    w = GALACTOSYLATION.vector(GP_COLUMNS)
    table = displacement_from_controls(
        compositions, outcomes, cohorts, {c: w for c in ("UK", "US", "NL")}
    )
    np.testing.assert_allclose(
        table["along"] ** 2 + table["orthogonal"] ** 2, table["distance"] ** 2
    )
    # Shifting one participant along w raises "along" by the step, leaving "orthogonal" unchanged.
    moved = compositions.copy()
    target = compositions.index[1]  # a case in UK
    moved.loc[target] = compositions.loc[target] * np.exp(0.7 * w)
    shifted = displacement_from_controls(
        moved, outcomes, cohorts, {c: w for c in ("UK", "US", "NL")}
    )
    assert shifted.loc[target, "along"] == pytest.approx(
        table.loc[target, "along"] + 0.7
    )
    assert shifted.loc[target, "orthogonal"] == pytest.approx(
        table.loc[target, "orthogonal"]
    )


def test_controls_are_compared_with_a_centroid_that_excludes_them(population) -> None:
    compositions, cohorts, outcomes = population
    w = GALACTOSYLATION.vector(GP_COLUMNS)
    table = displacement_from_controls(
        compositions, outcomes, cohorts, {c: w for c in ("UK", "US", "NL")}
    )
    uk = compositions.loc[cohorts.eq("UK")]
    clr = geometry_coordinates(uk).to_numpy()
    controls = outcomes.loc[uk.index].eq(0).to_numpy()
    first = np.nonzero(controls)[0][0]
    others = controls.copy()
    others[first] = False
    expected = np.linalg.norm(clr[first] - clr[others].mean(axis=0))
    assert table.loc[uk.index[first], "distance"] == pytest.approx(expected)
    quantiles = table.loc[
        table["outcome"].eq(0) & table["cohort"].eq("UK"), "control_quantile"
    ]
    assert quantiles.max() == pytest.approx(1.0)


def test_neighbors_come_only_from_other_cohorts(population) -> None:
    compositions, cohorts, outcomes = population
    base = neighbor_case_fraction(compositions, outcomes, cohorts, k=5)
    # Relabeling every UK participant cannot change any UK participant's neighbors.
    relabeled = outcomes.where(cohorts.ne("UK"), 1 - outcomes)
    changed = neighbor_case_fraction(compositions, relabeled, cohorts, k=5)
    pd.testing.assert_series_equal(
        base.loc[cohorts.eq("UK"), "neighbor_case_fraction"],
        changed.loc[cohorts.eq("UK"), "neighbor_case_fraction"],
    )
    assert base["development_case_fraction"].eq(0.5).all()


def test_a_profile_inside_a_case_cluster_has_case_neighbors() -> None:
    rng = np.random.default_rng(2)
    cases = _compositions(30, rng, "dev_case") * np.exp(
        3.0 * GALACTOSYLATION.vector(GP_COLUMNS)
    )
    controls = _compositions(30, rng, "dev_control")
    probe = cases.iloc[[0]].rename(index=lambda _: "probe") * 1.001
    compositions = pd.concat([cases, controls, probe])
    cohorts = pd.Series(["dev"] * 60 + ["held_out"], index=compositions.index)
    outcomes = pd.Series([1] * 30 + [0] * 30 + [0], index=compositions.index)
    table = neighbor_case_fraction(
        compositions, outcomes, cohorts, k=10, held_out_cohorts=["held_out"]
    )
    assert table.loc["probe", "neighbor_case_fraction"] == 1.0


def test_invalid_arguments_are_rejected(population) -> None:
    compositions, cohorts, outcomes = population
    with pytest.raises(ValueError):
        geometry_coordinates(compositions, space="bray_curtis")
    with pytest.raises(ValueError):
        neighbor_case_fraction(compositions, outcomes, cohorts, k=0)
    with pytest.raises(KeyError):
        displacement_from_controls(
            compositions, outcomes, cohorts, {"UK": GALACTOSYLATION.vector(GP_COLUMNS)}
        )
