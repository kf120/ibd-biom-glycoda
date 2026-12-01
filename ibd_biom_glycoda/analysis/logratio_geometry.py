"""How much of the full log-ratio geometry does a set of coordinates keep?

Following Greenacre et al. (2023, Statistical Science 38:386-410), the
reference is the logratio geometry of the participants: their configuration in
the space of all pairwise log-ratios, equivalently of the centered log-ratios
(CLR), centered also over participants. A smaller or different set of coordinates (a few trait balances, summed
log-ratios, additive log-ratios) is compared with it in two ways:

- **Procrustes correlation:** after centering both configurations, scaling each
  to unit total sum of squares, and rotating the candidate optimally onto the
  reference, ``sqrt(1 - residual sum of squares)``. It is 1 when the candidate
  reproduces the reference geometry up to rotation and scale (isometry).
- **Explained log-ratio variance:** the share of the total CLR variance
  explained by a linear regression of the CLRs on the candidate coordinates
  (a redundancy analysis).

These describe geometry; for prediction or inference, a transformation that is
far from isometric can still serve, and Greenacre et al. do not require
isometry there.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.spatial import procrustes

from ibd_biom_glycoda.data.transformations import centered_logratios

__all__ = [
    "explained_logratio_variance",
    "logratio_geometry_table",
    "procrustes_correlation",
]


def procrustes_correlation(reference, candidate) -> float:
    """Procrustes correlation of ``candidate`` with ``reference`` (rows are the same participants).

    A candidate with fewer columns is padded with zero columns, so it is
    compared within the reference's space.

    Raises
    ------
    ValueError
        If the row counts differ or the candidate has more columns.
    """
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if reference.shape[0] != candidate.shape[0]:
        raise ValueError("Both configurations need the same participants.")
    if candidate.shape[1] > reference.shape[1]:
        raise ValueError("The candidate has more coordinates than the reference.")
    padded = np.zeros_like(reference)
    padded[:, : candidate.shape[1]] = candidate
    _, _, disparity = procrustes(reference, padded)
    return float(np.sqrt(max(0.0, 1.0 - disparity)))


def explained_logratio_variance(compositions: pd.DataFrame, coordinates) -> float:
    """Share of the total CLR variance explained by a linear fit on ``coordinates``."""
    clr = centered_logratios(compositions, double_centered=True).to_numpy()
    design = np.asarray(coordinates, dtype=float)
    design = design - design.mean(axis=0)
    coefficients, *_ = np.linalg.lstsq(design, clr, rcond=None)
    return float(((design @ coefficients) ** 2).sum() / (clr**2).sum())


def logratio_geometry_table(
    compositions: pd.DataFrame, representations: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """Procrustes correlation and explained log-ratio variance of each representation.

    Returns
    -------
    pandas.DataFrame
        One row per representation: ``coordinates`` (column count),
        ``procrustes_correlation``, and ``explained_logratio_variance``.
    """
    reference = centered_logratios(compositions, double_centered=True).to_numpy()
    rows = []
    for name, coordinates in representations.items():
        if not coordinates.index.equals(compositions.index):
            raise ValueError(
                f"Representation {name!r} is not indexed like the compositions."
            )
        rows.append(
            {
                "representation": name,
                "coordinates": coordinates.shape[1],
                "procrustes_correlation": procrustes_correlation(
                    reference, coordinates.to_numpy(dtype=float)
                ),
                "explained_logratio_variance": explained_logratio_variance(
                    compositions, coordinates
                ),
            }
        )
    return pd.DataFrame(rows).set_index("representation")
