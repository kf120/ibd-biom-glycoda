"""Claim-driven verification of the log-ratio geometry diagnostics."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ortho_group

from ibd_biom_glycoda.analysis.logratio_geometry import (
    explained_logratio_variance,
    logratio_geometry_table,
    procrustes_correlation,
)
from ibd_biom_glycoda.data.transformations import centered_logratios


def _compositions(n: int = 120, d: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = np.exp(rng.normal(size=(n, d)) * np.linspace(0.2, 1.5, d))
    return pd.DataFrame(
        raw / raw.sum(axis=1, keepdims=True), columns=[f"p{i}" for i in range(d)]
    )


def test_a_rotated_rescaled_copy_has_procrustes_correlation_one() -> None:
    clr = centered_logratios(_compositions(), double_centered=True).to_numpy()
    rotated = 3.0 * clr @ ortho_group.rvs(clr.shape[1], random_state=1)
    assert procrustes_correlation(clr, rotated) == pytest.approx(1.0, abs=1e-9)
    noise = np.random.default_rng(2).normal(size=clr.shape)
    assert procrustes_correlation(clr, noise) < 0.5


def test_fewer_coordinates_keep_less_of_the_geometry() -> None:
    compositions = _compositions()
    clr = centered_logratios(compositions, double_centered=True)
    u, s, _ = np.linalg.svd(clr.to_numpy(), full_matrices=False)
    scores = pd.DataFrame(u * s, index=compositions.index)
    table = logratio_geometry_table(
        compositions,
        {"two components": scores.iloc[:, :2], "all components": scores, "clr": clr},
    )
    assert table.loc["all components", "procrustes_correlation"] == pytest.approx(
        1.0, abs=1e-9
    )
    assert table.loc["clr", "explained_logratio_variance"] == pytest.approx(1.0)
    assert table.loc["two components", "explained_logratio_variance"] == pytest.approx(
        (s[:2] ** 2).sum() / (s**2).sum()
    )
    assert table.loc["two components", "procrustes_correlation"] < 1.0


def test_inputs_are_validated() -> None:
    compositions = _compositions()
    with pytest.raises(ValueError):
        centered_logratios(compositions.assign(p0=0.0))
    with pytest.raises(ValueError):
        procrustes_correlation(np.zeros((5, 2)), np.zeros((4, 2)))
    with pytest.raises(ValueError):
        logratio_geometry_table(compositions, {"misaligned": compositions.iloc[::-1]})


def test_any_complete_logratio_set_explains_all_logratio_variance() -> None:
    compositions = _compositions()
    logs = np.log(compositions.to_numpy())
    for reference in range(compositions.shape[1]):
        # Additive log-ratios against one reference part: a complete basis.
        alr = np.delete(logs - logs[:, [reference]], reference, axis=1)
        assert explained_logratio_variance(compositions, alr) == pytest.approx(1.0)
    assert explained_logratio_variance(compositions, alr[:, :2]) < 1.0
