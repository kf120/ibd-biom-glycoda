"""Independent references and invariants for global-composition sensitivity."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.linalg import helmert

from ibd_biom_glycoda.analysis.similarity import (
    adjusted_dispersion_test,
    prepare_similarity_representations,
    run_global_composition_sensitivity,
    wild_bootstrap_location_test,
)


@pytest.fixture
def profiles() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(18)
    disease = np.tile(np.repeat(["control", "case"], [45, 15]), 2)
    metadata = pd.DataFrame(
        {
            "disease": disease,
            "cohort": np.repeat(["A", "B"], 60),
            "age": rng.normal(size=120),
            "sex": rng.choice(["F", "M"], size=120),
        },
        index=[f"s{i}" for i in range(120)],
    )
    scale = np.where(disease == "case", 2.0, 1.0)
    response = rng.normal(size=(120, 3)) * scale[:, None]
    response += metadata["age"].to_numpy()[:, None] * np.array([2, -1, 0.5])
    response += (disease == "case")[:, None] * np.array([0.8, 0.3, -0.6])
    return pd.DataFrame(response, index=metadata.index), metadata


def test_location_matches_explicit_null_bootstrap(profiles):
    coordinates, metadata = profiles
    reduced = sm.add_constant(
        pd.get_dummies(metadata[["age", "cohort"]], dtype=float, drop_first=True)
    )
    full = reduced.assign(case=(metadata["disease"] == "case").astype(float))
    y = coordinates.to_numpy()
    fit = sm.OLS(y, full).fit()
    null_fit = sm.OLS(y, reduced).fit()
    expected_statistic = (
        np.square(np.asarray(null_fit.resid)).sum()
        - np.square(np.asarray(fit.resid)).sum()
    )
    leverage = np.diag(full @ np.linalg.solve(full.T @ full, full.T))
    residuals = np.asarray(fit.resid) / np.sqrt(1 - leverage)[:, None]
    rng = np.random.default_rng(4)
    exceedances = 0
    for _ in range(39):
        simulated = (
            null_fit.fittedvalues + rng.choice([-1.0, 1.0], (120, 1)) * residuals
        )
        full_fit = sm.OLS(simulated, full).fit()
        reduced_fit = sm.OLS(simulated, reduced).fit()
        statistic = (
            np.square(np.asarray(reduced_fit.resid)).sum()
            - np.square(np.asarray(full_fit.resid)).sum()
        )
        exceedances += statistic >= expected_statistic - 1e-12

    result = wild_bootstrap_location_test(
        coordinates,
        metadata,
        term="disease",
        covariates=["age", "cohort"],
        n_bootstrap=39,
        random_state=4,
    )

    np.testing.assert_allclose(result["statistic"], expected_statistic)
    assert result["p_value"] == (exceedances + 1) / 40


def _reference_spread(y: np.ndarray, metadata: pd.DataFrame):
    cells = metadata["cohort"] + ":" + metadata["disease"]
    mean_design = pd.get_dummies(cells, dtype=float)
    mean_design["age"] = metadata["age"].to_numpy()
    mean_design["male"] = (metadata["sex"] == "M").astype(float).to_numpy()
    mean_fit = sm.OLS(y, mean_design).fit()
    leverage = np.diag(
        mean_design @ np.linalg.solve(mean_design.T @ mean_design, mean_design.T)
    )
    spread = np.square(mean_fit.resid).sum(axis=1) / (1 - leverage)
    design = sm.add_constant(
        pd.get_dummies(metadata[["age", "sex", "cohort"]], dtype=float, drop_first=True)
    )
    # Alphabetical category coding in production makes case the reference.
    design["control"] = (metadata["disease"] == "control").astype(float)
    fit = sm.OLS(spread, design).fit(cov_type="HC3")
    return fit.params.iloc[-1], fit.cov_params().iloc[-1, -1], spread


def test_dispersion_matches_refitted_studentized_pairs_reference(profiles):
    coordinates, metadata = profiles
    theta, variance, _ = _reference_spread(coordinates.to_numpy(), metadata)
    cells = metadata.groupby(["cohort", "disease"], observed=True, sort=True).indices
    rng = np.random.default_rng(7)
    exceedances = 0
    for _ in range(19):
        indices = np.concatenate(
            [rng.choice(cell, len(cell)) for cell in cells.values()]
        )
        boot_theta, boot_variance, _ = _reference_spread(
            coordinates.to_numpy()[indices],
            metadata.iloc[indices].reset_index(drop=True),
        )
        exceedances += (
            boot_theta - theta
        ) ** 2 / boot_variance >= theta**2 / variance - 1e-12

    result = adjusted_dispersion_test(
        coordinates,
        metadata,
        group="disease",
        covariates=["age", "sex", "cohort"],
        cohort="cohort",
        n_bootstrap=19,
        random_state=7,
    )

    np.testing.assert_allclose(result.inference["statistic"], theta**2 / variance)
    assert result.inference["p_value"] == (exceedances + 1) / 20
    assert result.inference["valid_bootstrap"] == 19
    assert result.groups["n"].sum() == len(coordinates)


def test_location_and_dispersion_preserve_geometry_and_identity(profiles):
    coordinates, metadata = profiles
    rotation = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))[0]
    transformed = coordinates @ rotation + 10
    shuffled_metadata = metadata.sample(frac=1, random_state=9)
    for function, options in (
        (wild_bootstrap_location_test, {"term": "disease"}),
        (adjusted_dispersion_test, {"group": "disease", "cohort": "cohort"}),
    ):
        common = {
            "covariates": ["age", "sex", "cohort"],
            "n_bootstrap": 29,
            "random_state": 8,
        }
        original = function(coordinates, metadata, **options, **common)
        changed = function(transformed, shuffled_metadata, **options, **common)
        if function is adjusted_dispersion_test:
            original, changed = original.inference, changed.inference
        np.testing.assert_allclose(
            original["statistic"], changed["statistic"], atol=1e-9
        )
        assert original["p_value"] == changed["p_value"]


def test_global_wrapper_preserves_full_composition(profiles):
    coordinates, metadata = profiles
    clr = coordinates.to_numpy() @ helmert(4)
    peaks = np.exp(clr)
    peaks = 100 * peaks / peaks.sum(axis=1, keepdims=True)
    features = ["GP1", "GP2", "GP3", "GP4"]
    frame = metadata.join(pd.DataFrame(peaks, columns=features, index=metadata.index))
    representations = prepare_similarity_representations(
        frame, features, residualization_covariates=["age", "sex"]
    )
    result = run_global_composition_sensitivity(
        representations,
        features,
        diagnostic_comparison="cases vs controls",
        term="disease",
        covariates=["age", "sex", "cohort"],
        cohort="cohort",
        n_bootstrap=19,
    )
    assert result.inference["n"] == 120
    assert result.inference["Coordinate system"] == "Full Helmert ILR (3 coordinates)"
    assert result.inference["Status"] == "OK"
    assert result.inference["Bootstrap draws"] == 19


@pytest.mark.parametrize(
    "function", [wild_bootstrap_location_test, adjusted_dispersion_test]
)
def test_sensitivity_rejects_duplicate_participants_and_confounded_design(
    profiles, function
):
    coordinates, metadata = profiles
    options = (
        {"term": "disease"}
        if function is wild_bootstrap_location_test
        else {"group": "disease", "cohort": "cohort"}
    )
    with pytest.raises(ValueError, match="unique"):
        function(
            coordinates.set_axis(["duplicate"] * 120),
            metadata,
            covariates=[],
            **options,
        )
    metadata["duplicate_age"] = metadata["age"]
    with pytest.raises(ValueError, match="rank deficient"):
        function(coordinates, metadata, covariates=["age", "duplicate_age"], **options)


def test_dispersion_rejects_sparse_cells(profiles):
    coordinates, metadata = profiles
    keep = np.r_[0:2, 45:120]
    with pytest.raises(ValueError, match="at least 3"):
        adjusted_dispersion_test(
            coordinates.iloc[keep],
            metadata.iloc[keep],
            group="disease",
            covariates=["age", "sex"],
            cohort="cohort",
            n_bootstrap=9,
        )


def test_full_clr_and_ilr_location_tests_agree(profiles):
    coordinates, metadata = profiles
    options = dict(term="disease", covariates=["age", "sex", "cohort"], n_bootstrap=39)
    ilr = wild_bootstrap_location_test(coordinates, metadata, **options)
    clr = wild_bootstrap_location_test(coordinates @ helmert(4), metadata, **options)
    np.testing.assert_allclose(ilr["statistic"], clr["statistic"])
    assert ilr["p_value"] == clr["p_value"]


def test_incomplete_dispersion_bootstrap_does_not_report_a_p_value(profiles):
    coordinates, metadata = profiles
    keep = np.r_[0:3, 45:48, 60:63, 105:108]
    result = adjusted_dispersion_test(
        coordinates.iloc[keep],
        metadata.iloc[keep],
        group="disease",
        covariates=["age", "sex"],
        cohort="cohort",
        n_bootstrap=99,
    )
    assert result.inference["valid_bootstrap"] < 99
    assert result.inference["status"] == "INCOMPLETE_BOOTSTRAP"
    assert np.isnan(result.inference["p_value"])
