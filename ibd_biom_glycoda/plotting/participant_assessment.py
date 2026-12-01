"""Figures for participant-level held-out assessment, shared by the diagnostic comparison notebooks.

Each function draws from tables produced by the participant assessment and
``evaluation.participant_diagnostics``; none of them computes a reported number.
``draw_*`` functions fill one given axes, so the manuscript figures can reuse
them as panels; ``plot_*`` functions build a whole figure at Cell width.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ibd_biom_glycoda.evaluation.metrics import (
    SUPPORT_FLAG_OK,
    TARGET_VALUED_METRICS,
)
from ibd_biom_glycoda.evaluation.participant_diagnostics import (
    adaptive_calibration_table,
)
from ibd_biom_glycoda.plotting.labels import label, labels
from ibd_biom_glycoda.plotting.publication import FIGURE_WIDTH, add_panel_labels

__all__ = [
    "PROCESSOR_MARKERS",
    "draw_calibration",
    "draw_cohort_metric_intervals",
    "draw_generalization_gaps",
    "plot_calibration_and_risk",
    "plot_cohort_metric_intervals",
    "plot_configuration_differences",
    "plot_generalization_gaps",
    "plot_subgroup_intervals",
]

PROCESSOR_MARKERS = {"Raw": "o", "CLR": "s", "GlyCmp": "^"}
REFERENCE_LINE: dict[str, Any] = {
    "color": "0.6",
    "linestyle": "--",
    "linewidth": 0.6,
    "zorder": 0,
}
LOW_SUPPORT_NOTE = "Open markers: fewer than 20 cases or controls"


def _interval_errors(rows: pd.DataFrame, column: str = "estimate") -> np.ndarray:
    estimate = rows[column].to_numpy(dtype=float)
    return np.vstack(
        [
            estimate - rows["ci_low"].to_numpy(dtype=float),
            rows["ci_high"].to_numpy(dtype=float) - estimate,
        ]
    )


def _reference_value(metric: str) -> float | None:
    if metric in ("AUROC", "AdjustedAUROC"):
        return 0.5
    return TARGET_VALUED_METRICS.get(metric)


def _cohort_handles(cohort_order: Sequence[str], palette: Mapping[str, str]) -> list:
    return [
        Line2D([0], [0], marker="o", linestyle="none", color=palette[c], label=c)
        for c in cohort_order
    ]


def _figure(width: str, height: float, ncols: int, **kwargs):
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(FIGURE_WIDTH[width], height),
        squeeze=False,
        layout="constrained",
        **kwargs,
    )
    return fig, axes.ravel()


def draw_cohort_metric_intervals(
    ax: Axes,
    performance: pd.DataFrame,
    metric: str,
    row_order: Sequence[str],
    cohort_order: Sequence[str],
    cohort_palette: Mapping[str, str],
    row_column: str = "pipeline",
) -> None:
    """Estimates with 95% CIs, one column per ``row_column`` value, dodged by cohort."""
    x_positions = np.arange(len(row_order), dtype=float)
    offsets = np.linspace(-0.22, 0.22, len(cohort_order))
    metric_rows = performance.loc[performance["metric"].eq(metric)]
    for offset, cohort in zip(offsets, cohort_order, strict=True):
        rows = (
            metric_rows.loc[metric_rows["held_out_cohort"].eq(cohort)]
            .set_index(row_column)
            .reindex(row_order)
        )
        valid = np.isfinite(rows["estimate"].to_numpy(dtype=float))
        if not valid.any():
            continue
        ax.errorbar(
            x_positions[valid] + offset,
            rows["estimate"].to_numpy(dtype=float)[valid],
            yerr=_interval_errors(rows)[:, valid],
            fmt="o",
            color=cohort_palette[cohort],
            label=cohort,
        )
    reference = _reference_value(metric)
    if reference is not None:
        ax.axhline(reference, **REFERENCE_LINE)
    ax.set_ylabel(f"{label(metric)} (95% CI)")
    ax.set_xticks(x_positions, labels(row_order), rotation=35, ha="right")


def plot_cohort_metric_intervals(
    performance: pd.DataFrame,
    metrics: Sequence[str],
    pipeline_order: Sequence[str],
    cohort_order: Sequence[str],
    cohort_palette: Mapping[str, str],
) -> tuple[Figure, np.ndarray]:
    """Held-out estimates and 95% CIs for every pipeline, one panel per metric."""
    fig, axes = _figure("double", 2.6, len(metrics))
    for ax, metric in zip(axes, metrics, strict=True):
        draw_cohort_metric_intervals(
            ax, performance, metric, pipeline_order, cohort_order, cohort_palette
        )
    axes[0].legend(
        handles=_cohort_handles(cohort_order, cohort_palette),
        title="Held-out cohort",
        loc="lower left",
    )
    add_panel_labels(axes)
    return fig, axes


def draw_calibration(
    ax: Axes,
    predictions: pd.DataFrame,
    performance: pd.DataFrame,
    pipeline: str,
    cohort: str,
    color: str,
    case_label: str,
) -> None:
    """Adaptive calibration bins for one cohort, with its intercept and slope."""
    rows = predictions.loc[
        predictions["pipeline"].eq(pipeline) & predictions["held_out_cohort"].eq(cohort)
    ]
    calibration = adaptive_calibration_table(rows)
    ax.plot([0, 1], [0, 1], **REFERENCE_LINE)
    ax.errorbar(
        calibration["mean_prediction"],
        calibration["observed_fraction"],
        yerr=np.vstack(
            [
                calibration["observed_fraction"] - calibration["ci_low"],
                calibration["ci_high"] - calibration["observed_fraction"],
            ]
        ),
        fmt="o",
        color=color,
    )
    estimates = performance.loc[
        performance["pipeline"].eq(pipeline) & performance["held_out_cohort"].eq(cohort)
    ].set_index("metric")["estimate"]
    ax.text(
        0.03,
        0.97,
        f"{cohort}\nIntercept {estimates['CalibrationIntercept']:.2f}\n"
        f"Slope {estimates['CalibrationSlope']:.2f}".replace("-", "−"),
        transform=ax.transAxes,
        va="top",
        ha="left",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel=f"Predicted {case_label} probability",
        ylabel=f"Observed {case_label} fraction",
    )
    ax.set_aspect("equal")


def plot_calibration_and_risk(
    predictions: pd.DataFrame,
    performance: pd.DataFrame,
    pipeline: str,
    cohort_order: Sequence[str],
    cohort_palette: Mapping[str, str],
    outcome_labels: Mapping[int, str],
    outcome_colors: Mapping[int, str],
) -> tuple[Figure, np.ndarray]:
    """Calibration by cohort (top) above outcome-stratified predicted risks (bottom).

    ``outcome_labels`` and ``outcome_colors`` map the encoded outcome (0
    control, 1 case) to the diagnostic comparison's display label and color.
    """
    selected = predictions.loc[predictions["pipeline"].eq(pipeline)]
    case_label = outcome_labels[1]
    fig, axes = plt.subplots(
        2,
        len(cohort_order),
        figsize=(FIGURE_WIDTH["double"], 4.2),
        sharex="col",
        squeeze=False,
        layout="constrained",
        height_ratios=(1.3, 1),
    )
    bins = np.linspace(0, 1, 13)
    for column, cohort in enumerate(cohort_order):
        draw_calibration(
            axes[0, column],
            predictions,
            performance,
            pipeline,
            cohort,
            cohort_palette[cohort],
            case_label,
        )
        axes[0, column].set_xlabel("")
        rows = selected.loc[selected["held_out_cohort"].eq(cohort)]
        for outcome in (0, 1):
            axes[1, column].hist(
                rows.loc[rows["outcome"].eq(outcome), "predicted_probability"],
                bins=bins,
                histtype="stepfilled",
                alpha=0.45,
                color=outcome_colors[outcome],
                edgecolor=outcome_colors[outcome],
                label=outcome_labels[outcome],
            )
        axes[1, column].set_xlabel(f"Predicted {case_label} probability")
        axes[1, column].set_ylabel("Participants")
        if column:
            axes[0, column].set_ylabel("")
            axes[1, column].set_ylabel("")
    axes[1, 0].legend(loc="upper left")
    add_panel_labels(axes[0])
    return fig, axes


def plot_subgroup_intervals(
    performance: pd.DataFrame,
    pipeline: str,
    metrics: Sequence[str],
    groups: Sequence[str],
    cohort_order: Sequence[str],
    cohort_palette: Mapping[str, str],
) -> tuple[Figure, np.ndarray]:
    """Age-by-sex estimates by cohort; open markers flag groups with low support."""
    selected = performance.loc[
        performance["pipeline"].eq(pipeline)
        & performance["subgroup_dimension"].eq("age_sex")
    ]
    fig, axes = _figure("double", 2.5, len(metrics))
    x_positions = np.arange(len(groups), dtype=float)
    offsets = np.linspace(-0.2, 0.2, len(cohort_order))
    for ax, metric in zip(axes, metrics, strict=True):
        metric_rows = selected.loc[selected["metric"].eq(metric)]
        for offset, cohort in zip(offsets, cohort_order, strict=True):
            rows = (
                metric_rows.loc[metric_rows["held_out_cohort"].eq(cohort)]
                .set_index("subgroup")
                .reindex(groups)
            )
            color = cohort_palette[cohort]
            estimate = rows["estimate"].to_numpy(dtype=float)
            for supported in (True, False):
                mask = (
                    rows["support_flag"].eq(SUPPORT_FLAG_OK).to_numpy() == supported
                ) & np.isfinite(estimate)
                if mask.any():
                    ax.errorbar(
                        x_positions[mask] + offset,
                        estimate[mask],
                        yerr=_interval_errors(rows)[:, mask],
                        fmt="o",
                        color=color,
                        markerfacecolor=color if supported else "white",
                    )
        reference = _reference_value(metric)
        if reference is not None:
            ax.axhline(reference, **REFERENCE_LINE)
        ax.set_ylabel(f"{label(metric)} (95% CI)")
        ax.set_xticks(x_positions, labels(groups))
    axes[0].legend(
        handles=_cohort_handles(cohort_order, cohort_palette),
        title="Held-out cohort",
        loc="best",
    )
    fig.supxlabel(
        LOW_SUPPORT_NOTE,
        x=1.0,
        ha="right",
        color="0.4",
        fontsize=plt.rcParams["legend.fontsize"],
    )
    add_panel_labels(axes)
    return fig, axes


def draw_configuration_differences(
    ax: Axes,
    comparisons: pd.DataFrame,
    metric: str,
    row_order: Sequence[str],
    cohort_order: Sequence[str],
    cohort_palette: Mapping[str, str],
    row_column: str = "pipeline",
) -> None:
    """Paired ``candidate - reference`` differences with 95% CIs, one row per ``row_column`` value."""
    y_positions = np.arange(len(row_order), dtype=float)
    offsets = np.linspace(-0.22, 0.22, len(cohort_order))
    metric_rows = comparisons.loc[comparisons["metric"].eq(metric)]
    for offset, cohort in zip(offsets, cohort_order, strict=True):
        rows = (
            metric_rows.loc[metric_rows["held_out_cohort"].eq(cohort)]
            .set_index(row_column)
            .reindex(row_order)
        )
        estimate = rows["estimate_candidate_minus_reference"].to_numpy(dtype=float)
        valid = np.isfinite(estimate)
        if valid.any():
            ax.errorbar(
                estimate[valid],
                y_positions[valid] + offset,
                xerr=_interval_errors(rows, "estimate_candidate_minus_reference")[
                    :, valid
                ],
                fmt="o",
                color=cohort_palette[cohort],
                label=cohort,
            )
    ax.axvline(0.0, **REFERENCE_LINE)
    ax.set_xlabel(f"Δ {label(metric)} (95% CI)")
    ax.set_yticks(y_positions, labels(row_order))
    ax.set_ylim(len(row_order) - 0.5, -0.5)


def plot_configuration_differences(
    comparisons: pd.DataFrame,
    metrics: Sequence[str],
    row_order: Sequence[str],
    cohort_order: Sequence[str],
    cohort_palette: Mapping[str, str],
    row_column: str = "pipeline",
) -> tuple[Figure, np.ndarray]:
    """Plot one paired ``candidate - reference`` contrast by row and cohort.

    ``comparisons`` holds ``configuration_comparisons`` rows for a single
    contrast; filter it to one candidate, reference, and setting of every
    other configuration column first. Rows are ``row_column`` values
    (pipelines by default, or for example diagnostic comparisons for one pipeline).
    Cohorts absent from a row are skipped. The contrast is named in the
    x-axis label of each panel.

    Raises
    ------
    ValueError
        If the rows mix contrasts, or a row, cohort, and metric has more
        than one comparison row.
    """
    contrasts = comparisons.loc[
        :, ["comparison_column", "candidate_value", "reference_value"]
    ].drop_duplicates()
    if len(contrasts) != 1:
        raise ValueError(
            f"Expected one contrast, found {len(contrasts)}; filter the comparisons first."
        )
    if comparisons.duplicated([row_column, "held_out_cohort", "metric"]).any():
        raise ValueError(
            f"Each {row_column}, cohort, and metric must have one comparison row; "
            "filter the other configuration columns first."
        )
    contrast = contrasts.iloc[0]
    fig, axes = _figure(
        "double", 0.6 + 0.45 * len(row_order), len(metrics), sharey=True
    )
    for ax, metric in zip(axes, metrics, strict=True):
        draw_configuration_differences(
            ax, comparisons, metric, row_order, cohort_order, cohort_palette, row_column
        )
    fig.supxlabel(
        f"{label(contrast['candidate_value'])} minus {label(contrast['reference_value'])}",
        fontsize=plt.rcParams["axes.labelsize"],
    )
    axes[-1].legend(
        handles=_cohort_handles(
            [c for c in cohort_order if c in set(comparisons["held_out_cohort"])],
            cohort_palette,
        ),
        title="Held-out cohort",
        loc="best",
    )
    add_panel_labels(axes)
    return fig, axes


def draw_generalization_gaps(
    ax: Axes,
    gaps: pd.DataFrame,
    pipelines: Sequence[str],
    color_by: str,
    color_order: Sequence[str],
    palette: Mapping[str, str],
    subgroup_dimension: str = "overall",
    show_intervals: bool = False,
    limit: float | None = None,
) -> None:
    """AUROC drop against log-loss rise from internal test to held-out cohort.

    One marker per ``color_by`` value (``held_out_cohort`` or ``subgroup``) and
    pipeline; marker shape gives the glycan representation. Positive values on
    both axes mean the model did worse on the held-out cohort than on its own
    internal test set. Subgroup points are averaged over held-out cohorts; a
    black marker per pipeline averages the colored ones.
    """
    rows = gaps.loc[
        gaps["subgroup_dimension"].eq(subgroup_dimension)
        & gaps["pipeline"].isin(pipelines)
        & gaps["metric"].isin(["AUROC", "LogLoss"])
    ]
    keys = ["pipeline", color_by]
    values = rows.pivot_table(
        index=keys, columns="metric", values=["generalization_gap", "ci_low", "ci_high"]
    )
    if color_by != "held_out_cohort":
        values = values.groupby(level=keys).mean()
    if limit is None:
        largest = np.nanmax(np.abs(values["generalization_gap"].to_numpy(dtype=float)))
        limit = max(0.1, float(np.ceil(largest / 0.05) * 0.05))
    ax.axhline(0, **REFERENCE_LINE)
    ax.axvline(0, **REFERENCE_LINE)
    ax.fill_between([0, limit], 0, limit, color="0.93", zorder=-1, linewidth=0)
    ax.text(
        limit * 0.97,
        limit * 0.97,
        "Worse on\nheld-out",
        ha="right",
        va="top",
        color="0.45",
    )
    for pipeline in pipelines:
        marker = PROCESSOR_MARKERS.get(pipeline.partition("+")[2], "o")
        for group in color_order:
            if (pipeline, group) not in values.index:
                continue
            row = values.loc[(pipeline, group)]
            x, y = (
                row[("generalization_gap", "AUROC")],
                row[("generalization_gap", "LogLoss")],
            )
            if show_intervals and color_by == "held_out_cohort":
                ax.errorbar(
                    x,
                    y,
                    xerr=[
                        [x - row[("ci_low", "AUROC")]],
                        [row[("ci_high", "AUROC")] - x],
                    ],
                    yerr=[
                        [y - row[("ci_low", "LogLoss")]],
                        [row[("ci_high", "LogLoss")] - y],
                    ],
                    fmt="none",
                    ecolor=palette[group],
                    alpha=0.6,
                    elinewidth=0.6,
                )
            ax.scatter(
                x,
                y,
                marker=marker,
                s=26,
                color=palette[group],
                edgecolor="black",
                linewidth=0.4,
            )
        pipeline_values = values.loc[pipeline]["generalization_gap"]
        ax.scatter(
            pipeline_values["AUROC"].mean(),
            pipeline_values["LogLoss"].mean(),
            marker=marker,
            s=30,
            color="black",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    ax.set_aspect("equal")
    ax.set_xlabel("AUROC drop on held-out cohort")
    ax.set_ylabel("Log-loss rise on held-out cohort")


def generalization_gap_legend(
    ax: Axes,
    color_order: Sequence[str],
    palette: Mapping[str, str],
    processors: Sequence[str],
    title: str,
) -> None:
    """Legend for color groups, glycan representations, and the average marker."""
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=palette[g], label=label(g))
        for g in color_order
    ]
    handles += [
        Line2D(
            [0],
            [0],
            marker=PROCESSOR_MARKERS[p],
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="black",
            label=label(p),
        )
        for p in processors
    ]
    handles.append(
        Line2D([0], [0], marker="o", linestyle="none", color="black", label="Average")
    )
    ax.legend(
        handles=handles, title=title, loc="upper left", bbox_to_anchor=(1.02, 1.0)
    )


def plot_generalization_gaps(
    gaps: pd.DataFrame,
    model_keys: Sequence[str],
    processor_keys: Sequence[str],
    color_by: str,
    color_order: Sequence[str],
    palette: Mapping[str, str],
    subgroup_dimension: str = "overall",
) -> tuple[Figure, np.ndarray]:
    """One gap panel per model, all glycan representations, colored by cohort or subgroup."""
    rows = gaps.loc[
        gaps["subgroup_dimension"].eq(subgroup_dimension)
        & gaps["metric"].isin(["AUROC", "LogLoss"])
    ]
    largest = float(np.nanmax(np.abs(rows["generalization_gap"]))) if len(rows) else 0.1
    limit = max(0.1, float(np.ceil(largest / 0.05) * 0.05))
    fig, axes = _figure("double", 2.7, len(model_keys), sharex=True, sharey=True)
    for ax, model in zip(axes, model_keys, strict=True):
        draw_generalization_gaps(
            ax,
            gaps,
            [f"{model}+{p}" for p in processor_keys],
            color_by,
            color_order,
            palette,
            subgroup_dimension=subgroup_dimension,
            limit=limit,
        )
        ax.set_title(label(model))
        if ax is not axes[0]:
            ax.set_ylabel("")
    title = "Held-out cohort" if color_by == "held_out_cohort" else "Group"
    generalization_gap_legend(axes[-1], color_order, palette, processor_keys, title)
    add_panel_labels(axes)
    return fig, axes
