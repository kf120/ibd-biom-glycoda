"""Aitchison-geometry diagnostics for misclassified participants.

A linear model on log-ratios separates cases from controls along one
direction of composition space (its composition response ``w``). A missed
case can fail in two different ways:

- **Control-like:** its glycome hardly differs from controls' at all. No
  glycan model can catch it.
- **Differently diseased:** its glycome is clearly displaced from controls',
  but in a direction the model does not weigh. A model seeing other
  directions could catch it.

Two diagnostics separate these, both in Aitchison geometry (Euclidean
distance between CLR profiles), the geometry the models themselves use:

- the displacement of each participant from its cohort's control centroid,
  split into the part along the model's direction and the part orthogonal to
  it;
- the case share among its nearest development-cohort neighbors, a
  model-free check of whether the profile sits among cases or controls.

Distances weight every log-ratio equally, so noisy low-abundance parts can
dominate them; ``space="traits"`` repeats each diagnostic in the subspace of
the seven trait balances as a sensitivity check.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ibd_biom_glycoda.data.glycan_traits import (
    TRAIT_BALANCES,
    TraitBalance,
)

__all__ = [
    "GEOMETRY_SPACES",
    "displacement_from_controls",
    "geometry_coordinates",
    "neighbor_case_fraction",
]

GEOMETRY_SPACES = ("clr", "traits")


def _basis(
    columns: Sequence[str], space: str, balances: Sequence[TraitBalance]
) -> np.ndarray:
    """Orthonormal columns spanning the chosen subspace of CLR space."""
    columns = list(columns)
    if space == "clr":
        return np.eye(len(columns)) - 1.0 / len(
            columns
        )  # CLR projector; distances unchanged
    if space == "traits":
        basis, _ = np.linalg.qr(
            np.column_stack([balance.vector(columns) for balance in balances])
        )
        return basis
    raise ValueError(f"space must be one of {GEOMETRY_SPACES}.")


def geometry_coordinates(
    compositions: pd.DataFrame,
    *,
    space: str = "clr",
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.DataFrame:
    """Coordinates whose Euclidean distances are Aitchison distances in ``space``.

    ``"clr"`` gives CLR profiles (the full Aitchison distance); ``"traits"``
    gives orthonormal coordinates of the trait-balance subspace (natural log).

    Raises
    ------
    ValueError
        If ``space`` is unknown or a composition is not strictly positive.
    """
    values = compositions.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Compositions must be finite and strictly positive.")
    coordinates = np.log(values) @ _basis(compositions.columns, space, balances)
    return pd.DataFrame(coordinates, index=compositions.index)


def displacement_from_controls(
    compositions: pd.DataFrame,
    outcomes: pd.Series,
    cohorts: pd.Series,
    directions: Mapping[Any, np.ndarray],
    *,
    space: str = "clr",
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.DataFrame:
    """Each participant's displacement from its cohort's control centroid.

    ``directions`` maps a cohort to the model's composition response ``w``
    (one value per peak, for example the mean over that cohort's held-out
    fits). The displacement ``d`` is split into ``along = d . u`` with ``u``
    the unit direction of ``w`` in ``space`` (positive means toward cases),
    and ``orthogonal = sqrt(|d|^2 - along^2)``. ``control_quantile`` is the
    fraction of the cohort's controls lying at most as far from the centroid;
    a control is left out of its own centroid.

    Returns
    -------
    pandas.DataFrame
        Indexed by participant: ``cohort``, ``outcome``, ``distance``,
        ``along``, ``orthogonal``, ``control_quantile``.

    Raises
    ------
    KeyError
        If a cohort has no direction.
    ValueError
        If a cohort has fewer than two controls.
    """
    columns = list(compositions.columns)
    basis = _basis(columns, space, balances)
    coordinates = geometry_coordinates(
        compositions, space=space, balances=balances
    ).to_numpy()
    outcome = outcomes.reindex(compositions.index).to_numpy(dtype=int)
    cohort = cohorts.reindex(compositions.index).to_numpy()
    rows = []
    for label in pd.unique(cohort):
        if label not in directions:
            raise KeyError(f"No model direction for cohort {label!r}.")
        unit = np.asarray(directions[label], dtype=float) @ basis
        unit = unit / np.linalg.norm(unit)
        in_cohort = cohort == label
        controls = in_cohort & (outcome == 0)
        n_controls = int(controls.sum())
        if n_controls < 2:
            raise ValueError(f"Cohort {label!r} has fewer than two controls.")
        centroid = coordinates[controls].mean(axis=0)
        displacement = coordinates - centroid
        # Leave each control out of its own centroid: c_(-i) = (n c - x_i) / (n - 1).
        displacement[controls] = (
            (coordinates[controls] - centroid) * n_controls / (n_controls - 1)
        )
        distance = np.linalg.norm(displacement, axis=1)
        along = displacement @ unit
        control_distances = np.sort(distance[controls])
        for position in np.nonzero(in_cohort)[0]:
            rows.append(
                {
                    "participant_id": compositions.index[position],
                    "cohort": label,
                    "outcome": int(outcome[position]),
                    "distance": float(distance[position]),
                    "along": float(along[position]),
                    "orthogonal": float(
                        np.sqrt(
                            max(distance[position] ** 2 - along[position] ** 2, 0.0)
                        )
                    ),
                    "control_quantile": float(
                        np.searchsorted(
                            control_distances, distance[position], side="right"
                        )
                        / n_controls
                    ),
                }
            )
    return pd.DataFrame(rows).set_index("participant_id")


def neighbor_case_fraction(
    compositions: pd.DataFrame,
    outcomes: pd.Series,
    cohorts: pd.Series,
    *,
    k: int = 15,
    space: str = "clr",
    held_out_cohorts: Sequence[Any] | None = None,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.DataFrame:
    """Case share among each participant's ``k`` nearest development-cohort neighbors.

    Neighbors come only from the other cohorts, as in cohort-held-out
    validation, so a participant's own cohort and label never inform it.
    ``development_case_fraction`` is the case share of those cohorts, the
    value expected from neighbors chosen at random. ``held_out_cohorts``
    limits which cohorts are evaluated (all by default).

    Returns
    -------
    pandas.DataFrame
        Indexed by participant: ``cohort``, ``outcome``,
        ``neighbor_case_fraction``, ``development_case_fraction``.

    Raises
    ------
    ValueError
        If ``k`` is not positive or exceeds a development set.
    """
    if k < 1:
        raise ValueError("k must be positive.")
    coordinates = geometry_coordinates(
        compositions, space=space, balances=balances
    ).to_numpy()
    outcome = outcomes.reindex(compositions.index).to_numpy(dtype=int)
    cohort = cohorts.reindex(compositions.index).to_numpy()
    rows = []
    for label in pd.unique(cohort) if held_out_cohorts is None else held_out_cohorts:
        held_out = cohort == label
        development = ~held_out
        if development.sum() < k:
            raise ValueError(
                f"Fewer than k={k} development participants for cohort {label!r}."
            )
        reference = coordinates[development]
        squared = (
            (coordinates[held_out] ** 2).sum(axis=1)[:, None]
            + (reference**2).sum(axis=1)[None, :]
            - 2.0 * coordinates[held_out] @ reference.T
        )
        nearest = np.argpartition(squared, k - 1, axis=1)[:, :k]
        fraction = outcome[development][nearest].mean(axis=1)
        for position, value in zip(np.nonzero(held_out)[0], fraction, strict=True):
            rows.append(
                {
                    "participant_id": compositions.index[position],
                    "cohort": label,
                    "outcome": int(outcome[position]),
                    "neighbor_case_fraction": float(value),
                    "development_case_fraction": float(outcome[development].mean()),
                }
            )
    return pd.DataFrame(rows).set_index("participant_id")
