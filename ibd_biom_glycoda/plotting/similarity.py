"""Reusable plotting components for global glycome similarity analyses."""

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ibd_biom_glycoda.plotting.publication import FIGURE_WIDTH, add_panel_labels

__all__ = ["plot_cohort_ordination_grid"]


def _plot_ordination_panel(
    axis: Axes,
    coordinates: pd.DataFrame,
    *,
    cluster_col: str,
    cluster_order: Sequence[str],
    colors: Mapping[str, Any],
    title: str,
) -> None:
    """Plot one cohort's ordination coordinates."""
    variance_1 = coordinates["Explained_Var1"].iloc[0]
    variance_2 = coordinates["Explained_Var2"].iloc[0]
    clusters = [
        cluster
        for cluster in cluster_order
        if cluster in coordinates[cluster_col].values
    ]
    for cluster in clusters:
        cluster_data = coordinates[coordinates[cluster_col] == cluster]
        axis.scatter(
            cluster_data["Dim1"],
            cluster_data["Dim2"],
            color=colors[cluster],
            label=cluster,
            s=7,
            alpha=0.7,
            linewidth=0,
        )

    if np.isfinite([variance_1, variance_2]).all():
        axis.set_xlabel(f"Axis 1 ({variance_1 * 100:.1f}%)")
        axis.set_ylabel(f"Axis 2 ({variance_2 * 100:.1f}%)")
    else:
        axis.set_xlabel("Axis 1")
        axis.set_ylabel("Axis 2")
    axis.set_title(title)
    axis.axhline(0, color="0.6", linestyle="--", linewidth=0.5, zorder=0)
    axis.axvline(0, color="0.6", linestyle="--", linewidth=0.5, zorder=0)


def plot_cohort_ordination_grid(
    coordinates: Mapping[str, pd.DataFrame],
    *,
    cluster_col: str,
    cluster_order: Sequence[str],
    colors: Mapping[str, Any],
    cohort_order: Sequence[str],
    legend_title: str,
    figsize: tuple[float, float] = (FIGURE_WIDTH["one_and_half"], 4.2),
) -> Figure:
    """Plot cohort-specific ordinations in a consistent four-panel layout.

    Parameters
    ----------
    coordinates : mapping
        Ordination coordinates per cohort (``Dim1``, ``Dim2``,
        ``Explained_Var1``, ``Explained_Var2``, and ``cluster_col``), for
        example the first element of each cohort's
        :func:`generate_beta_diversity_pca_results` entry, or one cohort's rows
        of a saved coordinate table.
    cluster_col : str
        Ordination column defining point labels and colors.
    cluster_order : sequence of str
        Display order for the cluster levels.
    colors : mapping
        Mapping from cluster labels to Matplotlib-compatible colors.
    cohort_order : sequence of str
        Display order for cohorts. Every named cohort must be present.
    legend_title : str
        Title shown above the shared legend.
    figsize : tuple of float, default=(1.5-column width, 4.2)
        Figure dimensions in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Completed ordination grid. Saving remains the caller's responsibility.
    """
    cohorts = list(cohort_order)
    missing = [cohort for cohort in cohorts if cohort not in coordinates]
    if missing:
        raise KeyError(f"ordination coordinates are missing cohorts: {missing}")
    if len(cohorts) != 4:
        raise ValueError("the similarity ordination grid requires exactly four cohorts")

    figure, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    axes = axes.ravel()
    for axis, cohort in zip(axes, cohorts, strict=True):
        _plot_ordination_panel(
            axis,
            coordinates[cohort],
            cluster_col=cluster_col,
            cluster_order=cluster_order,
            colors=colors,
            title=cohort,
        )

    axes[1].legend(
        title=legend_title, loc="upper left", bbox_to_anchor=(1.02, 1.0), markerscale=2
    )
    add_panel_labels(axes)
    return figure
