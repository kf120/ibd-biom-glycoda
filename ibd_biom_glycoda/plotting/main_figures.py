"""Panels for the manuscript figures.

Each ``panel_*`` function draws one panel into a given axes from a table that
an analysis notebook saved under ``outputs/``; none computes a reported number.
``07_manuscript_figures.ipynb`` arranges the panels into Figures 1-6 and the
supplemental figures; ``error_figure`` composes the same six-panel error figure
for every diagnostic comparison.
"""

import re
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ibd_biom_glycoda.data.diagnostic_comparisons import DIAGNOSTIC_COMPARISONS
from ibd_biom_glycoda.data.glycan_traits import TRAIT_BALANCES
from ibd_biom_glycoda.plotting.labels import BALANCE_LABELS, label
from ibd_biom_glycoda.plotting.participant_assessment import REFERENCE_LINE
from ibd_biom_glycoda.plotting.publication import add_panel_labels

DISEASE_ORDER = ("HC", "SC", "CD", "UC")
COHORT_ORDER = ("UK", "US", "IT", "NL")


def _errors(frame: pd.DataFrame, estimate: str = "estimate") -> np.ndarray:
    values = frame[estimate].to_numpy(dtype=float)
    return np.vstack(
        [
            values - frame["ci_low"].to_numpy(float),
            frame["ci_high"].to_numpy(float) - values,
        ]
    )


def _short_peak(peak: str) -> str:
    """``"GP8_FA2_6_G1"`` -> ``"FA2[6]G1"``; ``"GP20__"`` -> ``"GP20"``."""
    number, _, name = peak.partition("_")
    if not name.strip("_"):
        return number
    parts = name.split("_")
    if len(parts) == 3 and parts[1].isdigit():
        return f"{parts[0]}[{parts[1]}]{parts[2]}"
    return name.replace("_", "")


# ---------------------------------------------------------------------------
# Figure 1: study design
# ---------------------------------------------------------------------------


def panel_cohort_composition(
    ax: Axes, composition: pd.DataFrame, disease_colors: Mapping[str, str]
) -> None:
    """Stacked participant counts per cohort, by diagnosis."""
    counts = (
        composition.groupby(["Cohort", "DISEASE"])["n"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=COHORT_ORDER, columns=DISEASE_ORDER, fill_value=0)
    )
    bottom = np.zeros(len(counts))
    for disease in DISEASE_ORDER:
        ax.bar(
            counts.index,
            counts[disease],
            bottom=bottom,
            color=disease_colors[disease],
            label=disease,
            width=0.7,
            linewidth=0,
        )
        bottom += counts[disease].to_numpy()
    for x, total in enumerate(bottom):
        ax.text(x, total, f"{int(total)}", ha="center", va="bottom")
    ax.set_ylabel("Participants")
    ax.set_ylim(0, bottom.max() * 1.1)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        handlelength=0.8,
        columnspacing=0.8,
    )


def panel_diagnostic_comparison_design(
    ax: Axes, predictions: Mapping[str, pd.DataFrame]
) -> None:
    """Comparison-by-cohort grid: cases/controls held out per cohort, blank if not eligible."""
    keys = [key for key in DIAGNOSTIC_COMPARISONS if key in predictions]
    for row, key in enumerate(keys):
        diagnostic_comparison = DIAGNOSTIC_COMPARISONS[key]
        held_out = predictions[key]
        held_out = held_out.loc[held_out["split"].eq("test_out")].drop_duplicates(
            "participant_id"
        )
        for column, cohort in enumerate(COHORT_ORDER):
            eligible = cohort in diagnostic_comparison.cohorts
            ax.add_patch(_cell(column, row, eligible))
            if eligible:
                cohort_rows = held_out.loc[held_out["held_out_cohort"].eq(cohort)]
                ax.text(
                    column,
                    row,
                    f"{int(cohort_rows['outcome'].sum())}/{int((1 - cohort_rows['outcome']).sum())}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                )
            else:
                ax.text(column, row, "–", ha="center", va="center", color="0.6")
    ax.set(xlim=(-0.5, len(COHORT_ORDER) - 0.5), ylim=(len(keys) - 0.5, -0.5))
    ax.set_xticks(range(len(COHORT_ORDER)), COHORT_ORDER)
    ax.set_yticks(range(len(keys)), [label(k) for k in keys])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Cases / controls when held out")


def _cell(column: float, row: float, eligible: bool) -> Rectangle:
    return Rectangle(
        (column - 0.45, row - 0.4),
        0.9,
        0.8,
        facecolor="0.9" if eligible else "white",
        edgecolor="0.7" if eligible else "0.85",
        linewidth=0.5,
    )


def panel_loco_scheme(ax: Axes, cohort_colors: Mapping[str, str]) -> None:
    """Leave-one-cohort-out: each row holds out one cohort and trains on the rest."""
    for row, held_out in enumerate(COHORT_ORDER):
        for column, cohort in enumerate(COHORT_ORDER):
            is_test = cohort == held_out
            ax.add_patch(
                _rectangle(
                    column,
                    row,
                    facecolor=cohort_colors[cohort] if is_test else "0.9",
                    edgecolor="white",
                )
            )
            ax.text(
                column,
                row,
                "Test" if is_test else "Train",
                ha="center",
                va="center",
                color="white" if is_test else "0.35",
            )
    ax.set(xlim=(-0.5, 3.5), ylim=(3.5, -0.5))
    ax.set_xticks(range(4), COHORT_ORDER)
    ax.set_yticks(range(4), [f"Run {i + 1}" for i in range(4)])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("5-fold CV × 5 seeds in training")


def _rectangle(column: float, row: float, facecolor, edgecolor) -> Rectangle:
    return Rectangle(
        (column - 0.48, row - 0.45),
        0.96,
        0.9,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1,
    )


def _vector_heatmap(ax: Axes, matrix: np.ndarray, **kwargs) -> None:
    """Draw ``matrix`` as vector cells centered on integer positions, first row on top.

    Unlike ``imshow``, the cells stay vector shapes in PDF, so no viewer blurs them.
    """
    rows, columns = matrix.shape
    ax.pcolormesh(
        np.arange(columns + 1) - 0.5,
        np.arange(rows + 1) - 0.5,
        np.ma.masked_invalid(matrix),
        edgecolors="face",
        linewidth=0,
        **kwargs,
    )
    ax.set_xlim(-0.5, columns - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)


def panel_balance_definitions(ax: Axes, peaks: Sequence[str]) -> None:
    """Which peaks enter each trait balance, and on which side (+ numerator, − denominator)."""
    matrix = np.zeros((len(TRAIT_BALANCES), len(peaks)))
    for row, balance in enumerate(TRAIT_BALANCES):
        for numerator, denominator in balance.nodes:
            for peak in numerator:
                matrix[row, peaks.index(peak)] = 1
            for peak in denominator:
                matrix[row, peaks.index(peak)] = -1
    _vector_heatmap(ax, matrix, cmap="RdBu_r", vmin=-3, vmax=3)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            if matrix[row, column]:
                ax.text(
                    column,
                    row,
                    "+" if matrix[row, column] > 0 else "−",
                    ha="center",
                    va="center",
                    fontsize=6,
                )
    ax.set_xticks(range(len(peaks)), [_short_peak(p) for p in peaks], rotation=90)
    ax.set_yticks(range(len(TRAIT_BALANCES)), [b.label for b in TRAIT_BALANCES])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------------------
# Figure 2: why compositions
# ---------------------------------------------------------------------------


def panel_false_attribution(
    ax: Axes,
    peaks: pd.DataFrame,
    balances: pd.DataFrame,
    scenario_colors: Mapping[str, str],
) -> None:
    """How often a component whose true change is zero is flagged, per method."""
    unchanged_peaks = peaks.loc[~peaks["absolute_change"].astype(bool)]
    zero_balances = balances.loc[balances["true_shift"].abs() < 1e-12]
    groups = [
        (
            "Peak %",
            unchanged_peaks.loc[
                unchanged_peaks["representation"].str.lower().eq("percentage")
            ],
        ),
        (
            "Peak CLR",
            unchanged_peaks.loc[
                unchanged_peaks["representation"].str.lower().eq("clr")
            ],
        ),
        ("Balance", zero_balances),
    ]
    rng = np.random.default_rng(0)
    scenarios = list(scenario_colors)
    for x, (_, rows) in enumerate(groups):
        for offset, scenario in zip((-0.15, 0.15), scenarios, strict=True):
            values = rows.loc[rows["scenario"].eq(scenario), "rejection_rate"].to_numpy(
                float
            )
            ax.scatter(
                x + offset + rng.uniform(-0.07, 0.07, len(values)),
                values,
                s=8,
                color=scenario_colors[scenario],
                alpha=0.8,
                linewidth=0,
            )
            if len(values):
                ax.plot(
                    [x + offset - 0.1, x + offset + 0.1],
                    [np.median(values)] * 2,
                    color="black",
                )
    ax.axhline(0.05, **REFERENCE_LINE)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Detection rate of unaltered\npeaks and balances")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", color=c, label=s)
            for s, c in scenario_colors.items()
        ],
        loc="center right",
    )


def panel_representation_disagreement(ax: Axes, details: pd.DataFrame) -> None:
    """Share of disease-peak comparisons where percentage and CLR disagree."""
    contrast = details["Contrast"].astype(str).str.extract(r"(SC|CD|UC)")[0]
    summary = (
        details.assign(disease=contrast)
        .groupby("disease")
        .agg(
            direction=("Direction concordant", lambda v: 1 - v.astype(bool).mean()),
            discovery=("Significance changed", lambda v: v.astype(bool).mean()),
        )
        .reindex(["SC", "CD", "UC"])
    )
    x = np.arange(len(summary))
    ax.bar(
        x - 0.18,
        summary["direction"],
        width=0.34,
        color="0.35",
        label="Direction differs",
    )
    ax.bar(
        x + 0.18,
        summary["discovery"],
        width=0.34,
        color="0.7",
        label="Significance differs",
    )
    ax.set_xticks(x, [f"{d} vs HC" for d in summary.index])
    ax.set_ylabel("Proportion of peaks discordant\nbetween % and CLR")
    ax.set_ylim(0, max(0.5, float(summary.to_numpy().max()) * 1.2))
    ax.legend(loc="upper left")


GEOMETRY_LABELS = {
    "Seven trait balances (geometric means)": "7 trait balances",
    "Seven summed log-ratios (conventional traits)": "7 amalgamated log-ratios",
    "First seven principal components": "Best 7 (PCA)",
}


def panel_geometry_kept(ax: Axes, geometry: pd.DataFrame) -> None:
    """Share of log-ratio variance each set of coordinates explains."""
    rows = geometry.loc[geometry["representation"].isin(GEOMETRY_LABELS)].set_index(
        "representation"
    )
    rows = rows.reindex(list(GEOMETRY_LABELS))
    y = np.arange(len(rows))
    ax.barh(
        y,
        rows["explained_logratio_variance"],
        color=["0.3", "0.65", "0.85"],
        height=0.6,
    )
    for yi, value in zip(y, rows["explained_logratio_variance"], strict=True):
        ax.text(value + 0.01, float(yi), f"{value:.0%}", va="center")
    ax.set_yticks(y, [GEOMETRY_LABELS[r] for r in rows.index])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Log-ratio variance explained")


def panel_detection_power(
    ax: Axes, power: pd.DataFrame, direction: str, method_colors: Mapping[str, str]
) -> None:
    """Detection rate against group size for each method, for one direction of change."""
    rows = power.loc[power["direction"].eq(direction)]
    for method, color in method_colors.items():
        line = rows.loc[rows["method"].eq(method)].sort_values("n_per_group")
        ax.plot(
            line["n_per_group"],
            line["rejection_rate"],
            marker="o",
            markersize=2.5,
            color=color,
            label=label(method),
        )
    ax.axhline(0.8, **REFERENCE_LINE)
    ax.set_xscale("log", base=2)
    sizes = sorted(rows["n_per_group"].unique())
    ax.set_xticks(sizes, [str(int(s)) for s in sizes])
    ax.set_xlabel("Participants per group")
    ax.set_ylabel("Detection rate")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")


# ---------------------------------------------------------------------------
# Figure 3: reproducible disease shifts
# ---------------------------------------------------------------------------


def _clean_pair(text: str) -> str:
    """``"A2G1 vs FA2_6_G1 + FA2_3_G1 (RESET)"`` -> ``"A2G1 vs FA2[6]G1 + FA2[3]G1*"``."""
    text = re.sub(r"(\w+?)_(\d)_(\w+)", r"\1[\2]\3", text)
    return text.replace(" (RESET)", "*")


def panel_trait_shifts(
    ax: Axes,
    effects: pd.DataFrame,
    stability: pd.DataFrame,
    disease_colors: Mapping[str, str],
    age: float = 45.0,
    diseases: Sequence[str] = ("SC", "CD", "UC"),
) -> None:
    """Trait shifts against HC at ``age`` (95% CI), with each cohort's own estimate as a tick."""
    names = [b.name for b in TRAIT_BALANCES]
    rows = effects.loc[
        effects["contrast"].eq("both_sexes")
        & effects["age"].eq(age)
        & effects["balance"].isin(names)
    ]
    within = stability.loc[
        stability["analysis"].eq("within_cohort") & stability["status"].eq("estimated")
    ]
    y = np.arange(len(names), dtype=float)
    offsets = dict(zip(diseases, np.linspace(-0.24, 0.24, len(diseases)), strict=True))
    for disease in diseases:
        d = rows.loc[rows["disease"].eq(disease)].set_index("balance").reindex(names)
        ax.errorbar(
            d["estimate"],
            y + offsets[disease],
            xerr=_errors(d),
            fmt="o",
            color=disease_colors[disease],
            label=f"{disease} vs HC",
            zorder=3,
        )
        cohorts = within.loc[
            within["disease"].eq(disease) & within["response"].isin(names)
        ]
        positions = (
            cohorts["response"].map({n: i for i, n in enumerate(names)})
            + offsets[disease]
        )
        ax.scatter(
            cohorts["estimate"],
            positions,
            marker="|",
            s=18,
            color=disease_colors[disease],
            alpha=0.6,
            linewidth=0.8,
            zorder=2,
        )
    ax.axvline(0, **REFERENCE_LINE)
    ax.set_yticks(y, [BALANCE_LABELS[n] for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel(f"Shift vs HC at age {age:g} (balance units)")
    ax.legend(loc="lower right")


def panel_stratum_shifts(
    ax: Axes,
    pairs: pd.DataFrame,
    disease_colors: Mapping[str, str],
    diseases: Sequence[str] = ("CD", "UC"),
) -> None:
    """Shift in each matched pair of the afucosylation and bisection traits.

    Pairs are grouped under a header row named as the trait in panel A; ``*``
    marks a pair the model fits poorly (RESET), to be read descriptively.
    """
    rows = pairs.loc[pairs["disease"].isin(diseases)].copy()
    rows["family"] = rows["pair"].str.extract(r"^([a-z_]+):")[0]
    order = rows.drop_duplicates("pair")[["pair", "family"]]
    trait_names = {b.family: b.label for b in TRAIT_BALANCES}
    positions: dict[str, float] = {}
    tick_labels: list[str] = []
    headers: list[tuple[float, str]] = []
    for family, group in order.groupby("family", sort=False):
        headers.append((len(tick_labels), f"{trait_names[family]} pairs"))
        tick_labels.append("")
        for pair in group["pair"]:
            positions[pair] = len(tick_labels)
            tick_labels.append(_clean_pair(pair.split(": ", 1)[1]))
    offsets = dict(zip(diseases, np.linspace(-0.18, 0.18, len(diseases)), strict=True))
    y = np.array(list(positions.values()), dtype=float)
    for disease in diseases:
        d = (
            rows.loc[rows["disease"].eq(disease)]
            .set_index("pair")
            .reindex(list(positions))
        )
        ax.errorbar(
            d["estimate"],
            y + offsets[disease],
            xerr=_errors(d),
            fmt="o",
            markersize=2.5,
            color=disease_colors[disease],
            label=f"{disease} vs HC",
        )
    for row, name in headers:
        ax.text(
            -0.02,
            row,
            name,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontweight="bold",
        )
    ax.axvline(0, **REFERENCE_LINE)
    ax.set_yticks(y, [tick_labels[int(i)] for i in y])
    ax.set_ylim(len(tick_labels) - 0.5, -0.5)
    ax.set_xlabel("Shift vs HC at age 45 (balance units)")
    ax.legend(loc="upper right", title="* RESET fails")


# ---------------------------------------------------------------------------
# Figures 4 and 6: prediction
# ---------------------------------------------------------------------------


def _diagnostic_comparison_intervals(
    ax: Axes,
    rows: pd.DataFrame,
    diagnostic_comparison_keys: Sequence[str],
    cohort_colors: Mapping[str, str],
    estimate: str = "estimate",
) -> None:
    """One point with 95% CI per diagnostic comparison and held-out cohort."""
    x = np.arange(len(diagnostic_comparison_keys), dtype=float)
    offsets = dict(
        zip(COHORT_ORDER, np.linspace(-0.27, 0.27, len(COHORT_ORDER)), strict=True)
    )
    for cohort in COHORT_ORDER:
        c = (
            rows.loc[rows["held_out_cohort"].eq(cohort)]
            .set_index("diagnostic_comparison")
            .reindex(diagnostic_comparison_keys)
        )
        valid = np.isfinite(c[estimate].to_numpy(float))
        if valid.any():
            ax.errorbar(
                x[valid] + offsets[cohort],
                c[estimate].to_numpy(float)[valid],
                yerr=_errors(c, estimate)[:, valid],
                fmt="o",
                color=cohort_colors[cohort],
                label=cohort,
            )
    ax.set_xticks(x, [label(k) for k in diagnostic_comparison_keys])


def _held_out_overall(
    performance: pd.DataFrame, pipeline: str, metric: str
) -> pd.DataFrame:
    return performance.loc[
        performance["pipeline"].eq(pipeline)
        & performance["metric"].eq(metric)
        & performance["subgroup_dimension"].eq("overall")
        & performance["split"].eq("test_out")
    ]


def panel_diagnostic_comparison_auroc(
    ax: Axes,
    performance: pd.DataFrame,
    diagnostic_comparison_keys: Sequence[str],
    cohort_colors: Mapping[str, str],
    pipeline: str = "LR+CLR",
    metric: str = "AUROC",
) -> None:
    """Held-out AUROC with 95% CI per diagnostic comparison, one point per held-out cohort."""
    _diagnostic_comparison_intervals(
        ax,
        _held_out_overall(performance, pipeline, metric),
        diagnostic_comparison_keys,
        cohort_colors,
    )
    ax.axhline(0.5, **REFERENCE_LINE)
    ax.set_ylabel(f"Held-out {label(metric)} (95% CI)")
    ax.legend(
        title="Held-out cohort", loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4
    )


def panel_diagnostic_comparison_transport(
    ax: Axes,
    gaps: pd.DataFrame,
    diagnostic_comparison_keys: Sequence[str],
    cohort_colors: Mapping[str, str],
    pipeline: str = "LR+CLR",
    metric: str = "AUROC",
) -> None:
    """Generalization gap per diagnostic comparison and held-out cohort; above zero is worse on held-out."""
    rows = gaps.loc[
        gaps["pipeline"].eq(pipeline)
        & gaps["metric"].eq(metric)
        & gaps["subgroup_dimension"].eq("overall")
    ]
    _diagnostic_comparison_intervals(
        ax, rows, diagnostic_comparison_keys, cohort_colors, "generalization_gap"
    )
    ax.axhline(0, **REFERENCE_LINE)
    ax.set_ylabel(f"{label(metric)} drop on held-out cohort (95% CI)")


def panel_diagnostic_comparison_difference(
    ax: Axes,
    performance: pd.DataFrame,
    diagnostic_comparison_keys: Sequence[str],
    cohort_colors: Mapping[str, str],
    metric: str,
    ylabel: str,
    pipeline: str = "LR+CLR",
) -> None:
    """A held-out difference metric per diagnostic comparison and held-out cohort, against zero."""
    _diagnostic_comparison_intervals(
        ax,
        _held_out_overall(performance, pipeline, metric),
        diagnostic_comparison_keys,
        cohort_colors,
    )
    ax.axhline(0, **REFERENCE_LINE)
    ax.set_ylabel(ylabel)


def panel_calibration_overlay(
    ax: Axes,
    calibration: Mapping[str, pd.DataFrame],
    cohort_colors: Mapping[str, str],
    case_label: str,
) -> None:
    """Binned calibration of held-out predictions, one line per cohort."""
    ax.plot([0, 1], [0, 1], **REFERENCE_LINE)
    for cohort, table in calibration.items():
        ax.errorbar(
            table["mean_prediction"],
            table["observed_fraction"],
            yerr=np.vstack(
                [
                    table["observed_fraction"] - table["ci_low"],
                    table["ci_high"] - table["observed_fraction"],
                ]
            ),
            fmt="o-",
            markersize=2.5,
            linewidth=0.8,
            color=cohort_colors[cohort],
            label=cohort,
        )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel=f"Predicted {case_label} probability",
        ylabel=f"Observed {case_label} fraction",
    )
    ax.set_aspect("equal")
    ax.legend(title="Held-out cohort", loc="upper left")


def panel_glycan_gain(
    ax: Axes,
    ablation: pd.DataFrame,
    diagnostic_comparison_keys: Sequence[str],
    cohort_colors: Mapping[str, str],
    pipeline: str = "LR+CLR",
    metric: str = "AUROC",
) -> None:
    """Paired AUROC gain of glycans + age, sex over age, sex alone (95% CI)."""
    rows = ablation.loc[
        ablation["pipeline"].eq(pipeline)
        & ablation["weight_strategy"].eq("none")
        & ablation["candidate_value"].eq("gp_demographic")
        & ablation["reference_value"].eq("demographic")
        & ablation["metric"].eq(metric)
    ]
    y = np.arange(len(diagnostic_comparison_keys), dtype=float)
    offsets = dict(
        zip(COHORT_ORDER, np.linspace(-0.27, 0.27, len(COHORT_ORDER)), strict=True)
    )
    for cohort in COHORT_ORDER:
        c = (
            rows.loc[rows["held_out_cohort"].eq(cohort)]
            .set_index("diagnostic_comparison")
            .reindex(diagnostic_comparison_keys)
        )
        estimate = c["estimate_candidate_minus_reference"].to_numpy(float)
        valid = np.isfinite(estimate)
        if valid.any():
            ax.errorbar(
                estimate[valid],
                y[valid] + offsets[cohort],
                xerr=_errors(c, "estimate_candidate_minus_reference")[:, valid],
                fmt="o",
                color=cohort_colors[cohort],
            )
    ax.axvline(0, **REFERENCE_LINE)
    ax.set_yticks(y, [label(k) for k in diagnostic_comparison_keys])
    ax.set_ylim(len(diagnostic_comparison_keys) - 0.5, -0.5)
    ax.set_xlabel(f"{label(metric)} gain from glycans\nover age and sex (95% CI)")


def panel_subgroup_error_rates(
    ax: Axes,
    performance: pd.DataFrame,
    metric: str,
    cohort_colors: Mapping[str, str],
    groups: Sequence[str] = ("<40 | F", ">40 | F", "<40 | M", ">40 | M"),
    pipeline: str = "LR+CLR",
) -> None:
    """Held-out error rate by age-by-sex group within each cohort; open = low support."""
    rows = performance.loc[
        performance["pipeline"].eq(pipeline)
        & performance["split"].eq("test_out")
        & performance["subgroup_dimension"].eq("age_sex")
        & performance["metric"].eq(metric)
    ]
    x = np.arange(len(groups), dtype=float)
    cohorts = [c for c in COHORT_ORDER if c in set(rows["held_out_cohort"])]
    offsets = dict(zip(cohorts, np.linspace(-0.22, 0.22, len(cohorts)), strict=True))
    for cohort in cohorts:
        c = (
            rows.loc[rows["held_out_cohort"].eq(cohort)]
            .set_index("subgroup")
            .reindex(groups)
        )
        estimate = c["estimate"].to_numpy(float)
        for supported in (True, False):
            mask = (c["support_flag"].eq("OK").to_numpy() == supported) & np.isfinite(
                estimate
            )
            if mask.any():
                ax.errorbar(
                    x[mask] + offsets[cohort],
                    estimate[mask],
                    yerr=_errors(c)[:, mask],
                    fmt="o",
                    color=cohort_colors[cohort],
                    markerfacecolor=cohort_colors[cohort] if supported else "white",
                )
    ax.set_xticks(x, [label(g).replace(" ", "\n", 1) for g in groups])
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel(f"{label(metric)} (95% CI)")


def panel_gap_decomposition(
    ax: Axes,
    gaps: pd.DataFrame,
    cohort_order: Sequence[str],
    error_rate: str = "FNR",
    pipeline: str = "LR+CLR",
) -> None:
    """Female-minus-male gap in ``error_rate`` split into ranking and operating-point parts."""
    rows = gaps.loc[
        gaps["pipeline"].eq(pipeline)
        & gaps["predictor_set"].eq("gp_demographic")
        & gaps["weight_strategy"].eq("none")
        & gaps["group_column"].eq("sex")
        & gaps["error_rate"].eq(error_rate)
    ]
    parts = (
        ("gap", "Total difference", "0.2"),
        ("ranking", "Ranking", "#56B4E9"),
        ("operating", "Operating point", "#E69F00"),
    )
    x = np.arange(len(cohort_order), dtype=float)
    for offset, (component, name, color) in zip((-0.25, 0.0, 0.25), parts, strict=True):
        c = (
            rows.loc[rows["component"].eq(component)]
            .set_index("held_out_cohort")
            .reindex(cohort_order)
        )
        ax.bar(x + offset, c["estimate"], width=0.24, color=color, label=name)
        ax.errorbar(
            x + offset, c["estimate"], yerr=_errors(c), fmt="none", ecolor="0.3"
        )
    ax.axhline(0, color="0.3", linewidth=0.6)
    ax.set_xticks(x, cohort_order)
    ax.set_xlabel("Held-out cohort")
    ax.set_ylabel(f"Female − male {label(error_rate)}")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, columnspacing=0.8)


def panel_sex_threshold_fix(
    ax: Axes, rates: pd.DataFrame, cohort_order: Sequence[str], pipeline: str = "LR+CLR"
) -> None:
    """False-negative rate in women and men: shared threshold against one threshold per sex."""
    rows = rates.loc[
        rates["pipeline"].eq(pipeline)
        & rates["feature"].eq("sex")
        & rates["error_rate"].eq("FNR")
    ]
    strategies = list(dict.fromkeys(rows["threshold_strategy"]))
    names = {
        s: ("Separate thresholds by sex" if "sex" in s else "Shared threshold")
        for s in strategies
    }
    x = np.arange(len(cohort_order), dtype=float)
    for sex, offset, color in (("F", -0.12, "#D55E00"), ("M", 0.12, "#0072B2")):
        for strategy in strategies:
            c = rows.loc[
                rows["region"].eq(sex) & rows["threshold_strategy"].eq(strategy)
            ]
            c = c.set_index("held_out_cohort").reindex(cohort_order)
            shared = names[strategy] == "Shared threshold"
            ax.errorbar(
                x + offset + (0 if shared else 0.06),
                c["estimate"],
                yerr=_errors(c),
                fmt="o",
                color=color,
                markerfacecolor=color if shared else "white",
            )
    ax.set_xticks(x, cohort_order)
    ax.set_xlabel("Held-out cohort")
    ax.set_ylabel(f"{label('FNR')} (95% CI)")
    ax.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", linestyle="none", color="#D55E00", label="Female"
            ),
            Line2D(
                [0], [0], marker="o", linestyle="none", color="#0072B2", label="Male"
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                color="0.3",
                label="Shared threshold",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                color="0.3",
                markerfacecolor="white",
                label="Separate thresholds by sex",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
    )


def panel_case_score_gap(
    ax: Axes,
    score_gap: pd.DataFrame,
    cohort_order: Sequence[str],
    min_visible: float = 0.02,
) -> None:
    """Female-minus-male mean case score split by trait family (median over fits), per cohort.

    Negative parts are stacked left of zero and positive parts right of it; the
    diamond is their sum. Families never larger than ``min_visible`` in absolute
    value are drawn but left out of the legend.
    """
    table = (
        score_gap.groupby(["held_out_cohort", "family"])["difference"]
        .median()
        .unstack("family")
        .reindex(index=cohort_order)
        .fillna(0.0)
    )
    families = [f for f in FAMILY_COLORS if f in table.columns]
    y = np.arange(len(table), dtype=float)
    left_negative = np.zeros(len(table))
    left_positive = np.zeros(len(table))
    for family in families:
        values = table[family].to_numpy(float)
        negative = values < 0
        starts = np.where(negative, left_negative, left_positive)
        visible = np.abs(values).max() >= min_visible
        ax.barh(
            y,
            values,
            left=starts,
            color=FAMILY_COLORS[family],
            height=0.6,
            linewidth=0,
            label=label(family).capitalize() if visible else None,
        )
        left_negative += np.where(negative, values, 0.0)
        left_positive += np.where(negative, 0.0, values)
    ax.plot(
        table[families].sum(axis=1),
        y,
        "D",
        color="black",
        markersize=3.5,
        label="Total",
    )
    ax.axvline(0, color="0.3", linewidth=0.6)
    ax.set_yticks(y, [f"{c} held out" for c in table.index])
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.set_xlabel("Female − male, mean case score (log-odds)")
    ax.legend(loc="lower left", fontsize=5.5, handlelength=1.0)


def panel_missed_case_geometry(
    ax: Axes,
    geometry: pd.DataFrame,
    cohort_order: Sequence[str],
    case_label: str,
    control_like_quantile: float = 0.9,
    space: str = "clr",
    seed: int = 0,
) -> None:
    """Where detected and missed cases sit among their cohort's controls.

    Each point is a held-out case; its value is the quantile of its distance
    from the cohort's mean control profile among the controls' own distances.
    Below the dashed line the case is inside the controls' usual range.
    """
    cases = geometry.loc[
        geometry["space"].eq(space)
        & geometry["outcome"].eq(1)
        & geometry["error_type"].isin(["TP", "FN"])
    ]
    rng = np.random.default_rng(seed)
    x = np.arange(len(cohort_order), dtype=float)
    groups = (
        ("TP", -0.18, "0.65", f"Detected {case_label}"),
        ("FN", 0.18, "#D55E00", f"Missed {case_label}"),
    )
    for error_type, offset, color, name in groups:
        for i, cohort in enumerate(cohort_order):
            values = cases.loc[
                cases["cohort"].eq(cohort) & cases["error_type"].eq(error_type),
                "control_quantile",
            ].to_numpy(float)
            if values.size == 0:
                continue
            ax.scatter(
                x[i] + offset + rng.uniform(-0.1, 0.1, values.size),
                values,
                s=3,
                color=color,
                alpha=0.6 if error_type == "TP" else 0.9,
                linewidths=0,
                label=name if i == 0 else None,
            )
            share = float(np.mean(values <= control_like_quantile))
            # Two rows of labels so neighboring percentages never collide.
            ax.text(
                x[i] + offset,
                1.02 if error_type == "TP" else 1.09,
                f"{share:.0%}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                color="0.3" if error_type == "TP" else color,
            )
    ax.axhline(control_like_quantile, **REFERENCE_LINE)
    ax.set_xticks(x, cohort_order)
    ax.set_xlabel("Held-out cohort")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Distance from mean control\n(quantile among controls)")
    ax.legend(loc="lower left", markerscale=2.5)


# ---------------------------------------------------------------------------
# Figure 5: traits inside the model
# ---------------------------------------------------------------------------


def panel_traits_vs_clr(
    ax: Axes,
    comparisons: pd.DataFrame,
    cohort_colors: Mapping[str, str],
    metric: str = "AUROC",
    learned: pd.DataFrame | None = None,
) -> None:
    """Paired held-out differences between glycan representations, per cohort.

    One row per learner for seven traits minus 24 CLR peaks. If ``learned``
    is given, a last row adds one learned balance minus the seven traits;
    those models are fitted once per training set rather than as ensembles,
    so the row is marked and separated.
    """
    rows = comparisons.loc[comparisons["metric"].eq(metric)].assign(
        row=lambda frame: frame["candidate_value"].map(
            lambda p: f"{label(p.partition('+')[0])}: 7 traits − 24 peaks"
        )
    )
    if learned is not None:
        learned_rows = learned.loc[
            learned["metric"].eq(metric)
            & learned["candidate_value"].eq("learned")
            & learned["reference_value"].eq("Seven traits")
        ].assign(row="1 learned balance − 7 traits*")
        rows = pd.concat([rows, learned_rows], ignore_index=True)
    names = list(dict.fromkeys(rows["row"]))
    y = np.arange(len(names), dtype=float)
    cohorts = [c for c in COHORT_ORDER if c in set(rows["held_out_cohort"])]
    offsets = dict(zip(cohorts, np.linspace(-0.2, 0.2, len(cohorts)), strict=True))
    for cohort in cohorts:
        c = rows.loc[rows["held_out_cohort"].eq(cohort)].set_index("row").reindex(names)
        ax.errorbar(
            c["estimate_candidate_minus_reference"],
            y + offsets[cohort],
            xerr=_errors(c, "estimate_candidate_minus_reference"),
            fmt="o",
            color=cohort_colors[cohort],
            label=cohort,
        )
    if learned is not None:
        ax.axhline(len(names) - 1.5, color="0.8", linewidth=0.6)
    ax.axvline(0, **REFERENCE_LINE)
    ax.set_yticks(y, names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel(f"Δ held-out {label(metric)} (95% CI)")
    ax.legend(
        title="Held-out cohort", loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3
    )


FAMILY_COLORS = {
    "galactosylation": "#D55E00",
    "sialylation": "#E69F00",
    "sialylation_degree": "#F5C77E",
    "core_fucosylation": "#0072B2",
    "bisection": "#56B4E9",
    "high_mannose": "#009E73",
    "unassigned": "0.75",
}


def panel_attribution(
    ax: Axes, shares: pd.DataFrame, cohort_order: Sequence[str]
) -> None:
    """Median share of held-out glycan-score variance carried by each trait family.

    Shares are signed covariance contributions, so positive medians stack to the
    right of zero and negative medians to the left; every family stays in the
    legend so that small or offsetting shares remain visible.
    """
    table = (
        shares.groupby(["held_out_cohort", "family"])["share"]
        .median()
        .unstack("family")
        .reindex(index=cohort_order)
    )
    families = [f for f in FAMILY_COLORS if f in table.columns]
    positive_edge = np.zeros(len(table))
    negative_edge = np.zeros(len(table))
    y = np.arange(len(table))
    for family in families:
        values = table[family].fillna(0).to_numpy()
        is_positive = values >= 0
        left = np.where(is_positive, positive_edge, negative_edge + values)
        ax.barh(
            y,
            np.abs(values),
            left=left,
            color=FAMILY_COLORS[family],
            label=label(family).capitalize(),
            height=0.6,
            linewidth=0,
        )
        positive_edge += np.where(is_positive, values, 0.0)
        negative_edge += np.where(is_positive, 0.0, values)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y, [f"{c} held out" for c in table.index])
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.set_xlim(
        min(-0.1, float(negative_edge.min()) - 0.02),
        max(1.0, float(positive_edge.max())),
    )
    ax.set_xlabel("Share of glycan-score variance (median)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))


def panel_group_selection(
    ax: Axes, selection: pd.DataFrame, cohort_order: Sequence[str]
) -> None:
    """How often each glycan group enters the numerator (+) or denominator (−) of the learned balance."""
    groups = list(dict.fromkeys(selection["group"]))
    columns = [
        (cohort, side)
        for cohort in cohort_order
        for side in ("p_numerator", "p_denominator")
    ]
    matrix = np.full((len(groups), len(columns)), np.nan)
    for j, (cohort, side) in enumerate(columns):
        c = (
            selection.loc[selection["held_out_cohort"].eq(cohort)]
            .set_index("group")
            .reindex(groups)
        )
        matrix[:, j] = c[side].to_numpy(float)
    _vector_heatmap(ax, matrix, cmap="Greys", vmin=0, vmax=1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if matrix[i, j] > 0.55 else "black",
                )
    ax.set_xticks(
        range(len(columns)), ["+" if s == "p_numerator" else "−" for _, s in columns]
    )
    for k, cohort in enumerate(cohort_order):
        ax.text(
            2 * k + 0.5, len(groups) - 0.42, f"{cohort} held out", ha="center", va="top"
        )
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(groups)), groups)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------------------
# Figure 6 and Figures S9-S11: one error figure per diagnostic comparison
# ---------------------------------------------------------------------------


def error_figure(
    diagnostic_comparison_key: str,
    performance: pd.DataFrame,
    group_gaps: pd.DataFrame,
    threshold_rates: pd.DataFrame,
    score_gap: pd.DataFrame,
    geometry: pd.DataFrame,
    cohort_colors: Mapping[str, str],
    width: float,
    pipeline: str = "LR+CLR",
) -> Figure:
    """Who bears one diagnostic comparison's held-out errors, in six panels.

    (A, B) false-negative and false-positive rates by age and sex per cohort;
    (C) the women-minus-men false-negative gap split into ranking and operating
    point; (D) shared against separate thresholds by sex; (E) trait families behind
    women's lower case scores; (F) where detected and missed cases sit among
    controls.
    """
    diagnostic_comparison = DIAGNOSTIC_COMPARISONS[diagnostic_comparison_key]
    cohorts = [c for c in COHORT_ORDER if c in diagnostic_comparison.cohorts]
    fig, axes = plt.subplots(3, 2, figsize=(width, 7.0), layout="constrained")
    (ax_a, ax_b), (ax_c, ax_d), (ax_e, ax_f) = axes
    panel_subgroup_error_rates(
        ax_a, performance, "FNR", cohort_colors, pipeline=pipeline
    )
    panel_subgroup_error_rates(
        ax_b, performance, "FPR", cohort_colors, pipeline=pipeline
    )
    ax_b.sharey(ax_a)
    ax_a.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", linestyle="none", color=cohort_colors[c], label=c
            )
            for c in cohorts
        ],
        title="Held-out cohort",
        loc="upper right",
        ncol=len(cohorts),
    )
    panel_gap_decomposition(ax_c, group_gaps, cohorts, pipeline=pipeline)
    panel_sex_threshold_fix(ax_d, threshold_rates, cohorts, pipeline=pipeline)
    panel_case_score_gap(ax_e, score_gap, cohorts)
    panel_missed_case_geometry(
        ax_f, geometry, cohorts, diagnostic_comparison.case_label
    )
    add_panel_labels(axes.ravel())
    return fig


# ---------------------------------------------------------------------------
# Supplemental figures S2, S3, S7, S8
# ---------------------------------------------------------------------------

SEX_COLORS = {"women": "#D55E00", "men": "#0072B2"}


def panel_shift_by_age_and_sex(
    ax: Axes, effects: pd.DataFrame, balance: str, disease: str
) -> None:
    """Shift of one balance against HC at each tabulated age, for women and men (95% CI)."""
    rows = effects.loc[effects["balance"].eq(balance) & effects["disease"].eq(disease)]
    ages = sorted(rows["age"].unique())
    spacing = (ages[-1] - ages[0]) / 40 if len(ages) > 1 else 0.5
    for sex, offset in (("women", -spacing), ("men", spacing)):
        d = rows.loc[rows["contrast"].eq(sex)].sort_values("age")
        ax.errorbar(
            d["age"] + offset,
            d["estimate"],
            yerr=_errors(d),
            fmt="o-",
            markersize=3,
            linewidth=0.8,
            color=SEX_COLORS[sex],
            label=sex.capitalize(),
        )
    ax.axhline(0, **REFERENCE_LINE)
    ax.set_xticks(ages, [f"{a:g}" for a in ages])
    ax.set_xlabel("Age (years)")
    ax.set_title(f"{disease} vs HC")


def panel_summed_trait_perturbation(ax: Axes, changes: pd.DataFrame) -> None:
    """Mean change in each trait when only the G0 glycans rise: balance against summed log-ratio."""
    names = [b.name for b in TRAIT_BALANCES]
    table = changes.set_index("balance").reindex(names)
    y = np.arange(len(names), dtype=float)
    for column, offset, color, name in (
        ("balance change", -0.18, "0.2", "Balance"),
        ("summed log-ratio change", 0.18, "#E69F00", "Amalgamated log-ratio"),
    ):
        ax.barh(y + offset, table[column], height=0.34, color=color, label=name)
    ax.axvline(0, color="0.3", linewidth=0.6)
    ax.set_yticks(y, [BALANCE_LABELS[n] for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("Mean change in trait")
    ax.legend(loc="lower right")


def panel_balance_vs_summed_discovery(
    ax: Axes,
    concordance: pd.DataFrame,
    disease_colors: Mapping[str, str],
    alpha: float = 0.05,
) -> None:
    """q-value of each disease-trait test as a balance against as a summed log-ratio."""
    floor = 1e-3
    for disease, rows in concordance.groupby("disease", sort=False):
        ax.scatter(
            rows["q_balance"].clip(lower=floor),
            rows["q_summed_logratio"].clip(lower=floor),
            color=disease_colors[disease],
            s=18,
            label=f"{disease} vs HC",
            zorder=3,
        )
        # Disagreements are labeled; points that coincide get stacked labels.
        placed: list[np.ndarray] = []
        for _, row in rows.loc[~rows["discovery_agrees"]].iterrows():
            point = (max(row["q_balance"], floor), max(row["q_summed_logratio"], floor))
            position = np.log10(point)
            stacked = sum(bool(np.all(np.abs(position - p) < 0.3)) for p in placed)
            placed.append(position)
            ax.annotate(
                label(row["family"]).capitalize(),
                point,
                xytext=(3, 3 - 7 * stacked),
                textcoords="offset points",
                fontsize=5.5,
                color=disease_colors[disease],
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    limits = (floor * 0.7, 1.2)
    ax.set(xlim=limits, ylim=limits)
    ax.plot(limits, limits, color="0.8", linewidth=0.6, zorder=1)
    ax.axvline(alpha, **REFERENCE_LINE)
    ax.axhline(alpha, **REFERENCE_LINE)
    ax.set_xlabel("q, trait balance")
    ax.set_ylabel("q, amalgamated log-ratio")
    ax.legend(loc="lower right")


SOURCE_LABELS = {
    "unannotated": "Unannotated peak (GP20)",
    "monoantennary": "Monoantennary FA1 vs other G0",
    "arm": "Galactose arm (6- vs 3-)",
    "sialylation_detail": "Monosialylated G1 vs G2",
    "within_trait_heterogeneity": "Within-trait heterogeneity",
}
SOURCE_COLORS = dict(
    zip(SOURCE_LABELS, ("0.55", "#CC79A7", "#56B4E9", "#E69F00", "0.8"), strict=True)
)


def panel_unassigned_sources(
    ax: Axes, sources: pd.DataFrame, cohort_order: Sequence[str]
) -> None:
    """Glycan-score variance outside the seven traits, split into named sources (median over fits)."""
    table = (
        sources.groupby(["held_out_cohort", "source"])["share"]
        .median()
        .unstack("source")
        .reindex(index=cohort_order, columns=list(SOURCE_LABELS))
        .fillna(0.0)
    )
    y = np.arange(len(table), dtype=float)
    left = np.zeros(len(table))
    for source in table.columns:
        values = table[source].to_numpy(float)
        ax.barh(
            y,
            values,
            left=left,
            color=SOURCE_COLORS[source],
            height=0.6,
            linewidth=0,
            label=SOURCE_LABELS[source],
        )
        left += values
    ax.set_yticks(y, [f"{c} held out" for c in table.index])
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.set_xlabel("Share of glycan-score variance outside the seven traits")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))


WEIGHT_COLORS = {
    "none": "0.25",
    "disease_age_sex_equalized": "#E69F00",
    "disease_age_sex_sqrt": "#56B4E9",
}


def panel_weighting_error_rates(
    ax: Axes,
    performance: pd.DataFrame,
    cohort: str,
    error_rate: str,
    groups: Sequence[str] = ("<40 | F", ">40 | F", "<40 | M", ">40 | M"),
    pipeline: str = "LR+CLR",
    predictor_set: str = "gp_demographic",
) -> None:
    """One cohort's error rate by age-by-sex group under each weighting; open = low support.

    ``error_rate`` is ``"FNR"`` or ``"FPR"``, read as one minus sensitivity or
    specificity, with the interval reflected accordingly.
    """
    source = {"FNR": "Sensitivity", "FPR": "Specificity"}[error_rate]
    rows = performance.loc[
        performance["pipeline"].eq(pipeline)
        & performance["predictor_set"].eq(predictor_set)
        & performance["held_out_cohort"].eq(cohort)
        & performance["subgroup_dimension"].eq("age_sex")
        & performance["metric"].eq(source)
        & performance["weight_strategy"].isin(list(WEIGHT_COLORS))
    ]
    x = np.arange(len(groups), dtype=float)
    offsets = dict(zip(WEIGHT_COLORS, (-0.2, 0.0, 0.2), strict=True))
    for weighting, color in WEIGHT_COLORS.items():
        c = (
            rows.loc[rows["weight_strategy"].eq(weighting)]
            .set_index("subgroup")
            .reindex(groups)
        )
        flipped = pd.DataFrame(
            {
                "estimate": 1 - c["estimate"],
                "ci_low": 1 - c["ci_high"],
                "ci_high": 1 - c["ci_low"],
            }
        )
        supported = c["support_flag"].eq("OK").to_numpy()
        for mask, face in ((supported, color), (~supported, "white")):
            if mask.any():
                ax.errorbar(
                    x[mask] + offsets[weighting],
                    flipped["estimate"].to_numpy(float)[mask],
                    yerr=_errors(flipped)[:, mask],
                    fmt="o",
                    markersize=3,
                    color=color,
                    markerfacecolor=face,
                    label=label(weighting) if mask is supported else None,
                )
    ax.set_xticks(x, [label(g).replace(" ", "\n", 1) for g in groups])
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel(f"{label(error_rate)} (95% CI)")
    ax.set_title(f"{cohort} held out")


# ---------------------------------------------------------------------------
# Figure S6: why probabilities shift between cohorts, and a local update
# ---------------------------------------------------------------------------

DIAGNOSTIC_COMPARISON_MARKERS = {
    "ibd_vs_sc": "o",
    "ibd_vs_hc": "s",
    "cd_vs_uc": "^",
    "ibd_vs_non_ibd": "D",
}


def panel_recruitment_intercepts(
    ax: Axes, shifts: pd.DataFrame, cohort_colors: Mapping[str, str]
) -> None:
    """Observed held-out calibration intercept against the shift its recruitment implies."""
    for diagnostic_comparison, rows in shifts.groupby(
        "diagnostic_comparison", sort=False
    ):
        for _, row in rows.iterrows():
            ax.errorbar(
                row["expected_intercept"],
                row["intercept"],
                yerr=[
                    [row["intercept"] - row["intercept_ci_low"]],
                    [row["intercept_ci_high"] - row["intercept"]],
                ],
                fmt=DIAGNOSTIC_COMPARISON_MARKERS.get(diagnostic_comparison, "o"),
                markersize=4,
                color=cohort_colors[row["held_out_cohort"]],
                markeredgecolor="black",
                markeredgewidth=0.4,
            )
    limits = np.array([-2.0, 2.0])
    ax.plot(limits, limits, **REFERENCE_LINE)
    ax.set(xlim=limits, ylim=limits)
    ax.set_xlabel("Intercept expected from recruitment")
    ax.set_ylabel("Observed calibration intercept (95% CI)")
    r = np.corrcoef(shifts["expected_intercept"], shifts["intercept"])[0, 1]
    ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, va="top")
    ax.legend(
        handles=[
            Line2D([0], [0], marker=m, linestyle="none", color="0.5", label=label(k))
            for k, m in DIAGNOSTIC_COMPARISON_MARKERS.items()
            if k in set(shifts["diagnostic_comparison"])
        ],
        loc="lower right",
        fontsize=5.5,
    )


def panel_local_update(
    ax: Axes,
    performance: pd.DataFrame,
    metric: str,
    diagnostic_comparison_keys: Sequence[str],
    cohort_colors: Mapping[str, str],
    mode: str = "intercept_update",
    reference: float | None = None,
) -> None:
    """Held-out ``metric`` before (open) and after (filled) a cross-fitted local update."""
    rows = performance.loc[
        performance["metric"].eq(metric)
        & performance["subgroup_dimension"].eq("overall")
    ]
    x = np.arange(len(diagnostic_comparison_keys), dtype=float)
    offsets = dict(
        zip(COHORT_ORDER, np.linspace(-0.27, 0.27, len(COHORT_ORDER)), strict=True)
    )
    for i, diagnostic_comparison in enumerate(diagnostic_comparison_keys):
        for cohort in COHORT_ORDER:
            c = rows.loc[
                rows["diagnostic_comparison"].eq(diagnostic_comparison)
                & rows["held_out_cohort"].eq(cohort)
            ]
            before = c.loc[c["deployment_mode"].eq("ready_made"), "estimate"]
            after = c.loc[c["deployment_mode"].eq(mode), "estimate"]
            if before.empty or after.empty:
                continue
            position = x[i] + offsets[cohort]
            color = cohort_colors[cohort]
            ax.plot(
                [position, position],
                [before.iloc[0], after.iloc[0]],
                color=color,
                linewidth=0.7,
            )
            ax.plot(
                position,
                before.iloc[0],
                "o",
                markersize=3.5,
                color=color,
                markerfacecolor="white",
            )
            ax.plot(position, after.iloc[0], "o", markersize=3.5, color=color)
    if reference is not None:
        ax.axhline(reference, **REFERENCE_LINE)
    ax.set_xticks(
        x,
        [label(k).replace(" vs ", "\nvs ") for k in diagnostic_comparison_keys],
        fontsize=6,
    )
    ax.set_ylabel(f"Held-out {label(metric).lower()}")
