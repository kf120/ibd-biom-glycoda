"""Descriptive diagnostics computed from participant-level ensemble predictions.

Every function here consumes the one-row-per-participant held-out table built
by the participant assessment (``predicted_probability`` is the fold-and-seed
ensemble probability on the probability scale, ``outcome`` is 0/1).
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from ibd_biom_glycoda.evaluation.metrics import (
    metric_distance_from_ideal,
)

__all__ = [
    "GAP_CHANGE_PATTERNS",
    "adaptive_calibration_table",
    "classify_gap_changes",
    "recruitment_expected_intercepts",
]


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"Missing required columns: {missing}.")


def adaptive_calibration_table(
    predictions: pd.DataFrame,
    max_bins: int = 8,
    min_outcomes_per_bin: int = 5,
) -> pd.DataFrame:
    """Summarize calibration in probability-quantile bins.

    The bin count is ``min(max_bins, max(2, min(cases, controls) //
    min_outcomes_per_bin))``, so sparse outcome classes get fewer, wider bins.
    Tied probabilities can merge quantile edges, leaving fewer bins.

    Parameters
    ----------
    predictions
        One row per participant with ``outcome`` (0/1) and
        ``predicted_probability``.
    max_bins
        Upper limit on the number of quantile bins.
    min_outcomes_per_bin
        Approximate minimum cases and controls per requested bin.

    Returns
    -------
    pd.DataFrame
        One row per bin: ``n``, ``cases``, ``mean_prediction``,
        ``observed_fraction``, and Wilson ``ci_low``/``ci_high`` for the
        observed fraction.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If either outcome class has fewer than two participants, or the bin
        settings are invalid.
    """
    _require_columns(predictions, ("outcome", "predicted_probability"))
    if max_bins < 2:
        raise ValueError(f"max_bins must be at least 2, got {max_bins}.")
    if min_outcomes_per_bin < 1:
        raise ValueError(
            f"min_outcomes_per_bin must be positive, got {min_outcomes_per_bin}."
        )
    outcomes = predictions["outcome"].to_numpy(dtype=int)
    n_cases = int(np.sum(outcomes == 1))
    n_controls = int(np.sum(outcomes == 0))
    if min(n_cases, n_controls) < 2:
        raise ValueError(
            f"Calibration bins need at least two cases and two controls; got "
            f"{n_cases} cases and {n_controls} controls."
        )
    n_bins = min(max_bins, max(2, min(n_cases, n_controls) // min_outcomes_per_bin))
    bins = pd.qcut(predictions["predicted_probability"], q=n_bins, duplicates="drop")
    grouped = (
        predictions.assign(_bin=bins)
        .groupby("_bin", observed=True)
        .agg(
            n=("outcome", "size"),
            cases=("outcome", "sum"),
            mean_prediction=("predicted_probability", "mean"),
        )
        .reset_index(drop=True)
    )
    grouped["observed_fraction"] = grouped["cases"] / grouped["n"]
    ci_low, ci_high = proportion_confint(
        grouped["cases"], grouped["n"], method="wilson"
    )
    # Wilson limits contain the observed fraction exactly; at a fraction of 0
    # or 1 rounding can leave the bound a hair on the wrong side of it.
    grouped["ci_low"] = np.minimum(
        np.asarray(ci_low, dtype=float), grouped["observed_fraction"]
    )
    grouped["ci_high"] = np.maximum(
        np.asarray(ci_high, dtype=float), grouped["observed_fraction"]
    )
    return grouped


def recruitment_expected_intercepts(
    performance: pd.DataFrame, pipeline: str
) -> pd.DataFrame:
    """Compare each held-out calibration intercept with its recruitment shift.

    Cases and controls were recruited separately, so each cohort's case
    fraction is a design choice, not a prevalence. A model developed on
    cohorts with pooled case fraction ``p_dev`` and applied to a cohort with
    case fraction ``p`` is miscalibrated in the large by
    ``logit(p) - logit(p_dev)`` even when its predictor weights transport
    exactly (a prior shift). The development case fraction pools the other
    cohorts of the table, each of which is held out whole in its own run.

    Parameters
    ----------
    performance
        Held-out (``test_out``) participant-assessment rows for one diagnostic comparison,
        overall subgroup, with ``n_cases`` and ``n_controls`` and the
        ``CalibrationIntercept`` and ``CalibrationSlope`` metrics.
    pipeline
        Pipeline to summarize.

    Returns
    -------
    pd.DataFrame
        One row per held-out cohort: counts, case fractions, the expected and
        observed intercepts, their difference, and the observed slope, each
        observed value with its interval.

    Raises
    ------
    KeyError
        If required columns or metrics are missing.
    ValueError
        If the rows mix splits or diagnostic comparisons, or fewer than two cohorts remain.
    """
    _require_columns(
        performance,
        (
            "diagnostic_comparison",
            "split",
            "pipeline",
            "held_out_cohort",
            "metric",
            "estimate",
            "ci_low",
            "ci_high",
            "n_cases",
            "n_controls",
        ),
    )
    rows = performance.loc[performance["pipeline"].eq(pipeline)]
    if "subgroup_dimension" in rows.columns:
        rows = rows.loc[rows["subgroup_dimension"].eq("overall")]
    for column in ("split", "diagnostic_comparison"):
        if rows[column].nunique() > 1:
            raise ValueError(f"performance mixes {column} values; pass one.")
    missing = {"CalibrationIntercept", "CalibrationSlope"} - set(rows["metric"])
    if missing:
        raise KeyError(f"performance lacks {sorted(missing)}.")
    counts = (
        rows.loc[rows["metric"].eq("CalibrationIntercept")]
        .set_index("held_out_cohort")[["n_cases", "n_controls"]]
        .astype(float)
    )
    if len(counts) < 2:
        raise ValueError("At least two held-out cohorts are needed.")

    def logit(p):
        return np.log(p / (1 - p))

    table = counts.assign(case_fraction=counts["n_cases"] / counts.sum(axis=1))
    other_cases = counts["n_cases"].sum() - counts["n_cases"]
    other_total = counts.sum(axis=1).sum() - counts.sum(axis=1)
    table["development_case_fraction"] = other_cases / other_total
    table["expected_intercept"] = logit(table["case_fraction"]) - logit(
        table["development_case_fraction"]
    )
    for metric, name in (
        ("CalibrationIntercept", "intercept"),
        ("CalibrationSlope", "slope"),
    ):
        observed = rows.loc[rows["metric"].eq(metric)].set_index("held_out_cohort")
        table[name] = observed["estimate"]
        table[f"{name}_ci_low"] = observed["ci_low"]
        table[f"{name}_ci_high"] = observed["ci_high"]
    table["intercept_minus_expected"] = table["intercept"] - table["expected_intercept"]
    return table.reset_index().assign(
        diagnostic_comparison=rows["diagnostic_comparison"].iloc[0], pipeline=pipeline
    )


GAP_CHANGE_PATTERNS = (
    "unclear",
    "worse_served_improved",
    "converged",
    "leveled_down",
    "widened",
)
"""Labels from :func:`classify_gap_changes`, in reporting order."""


def classify_gap_changes(gap_changes: pd.DataFrame) -> pd.DataFrame:
    """Label how each paired subgroup-gap change came about.

    Consumes :func:`~ibd_biom_glycoda.evaluation.subgroup_assessment.evaluate_subgroup_gap_changes`
    output. The worse-served group is the one further from the metric's ideal
    under the reference configuration (:func:`metric_distance_from_ideal`).
    Patterns:

    - ``unclear``: the interval for the gap change includes 0 or is missing.
    - ``worse_served_improved``: the gap narrowed, the worse-served group
      moved toward the ideal, and the better-served group did not move away.
    - ``converged``: the gap narrowed, the worse-served group improved, and
      the better-served group got worse.
    - ``leveled_down``: the gap narrowed without the worse-served group
      improving.
    - ``widened``: the gap grew.

    Group movements are point estimates; read them with ``first_change`` and
    ``second_change`` intervals. A clear gap change in a target-valued metric
    can still pass through zero, so ``abs_gap_change`` decides narrowing.

    Raises
    ------
    KeyError
        If required columns are missing.
    """
    _require_columns(
        gap_changes,
        (
            "metric",
            "first_group",
            "second_group",
            "abs_gap_change",
            "ci_low",
            "ci_high",
            "first_reference",
            "first_candidate",
            "second_reference",
            "second_candidate",
        ),
    )
    rows = []
    for row in gap_changes.itertuples(index=False):
        distance = {
            (group, side): metric_distance_from_ideal(
                row.metric, getattr(row, f"{group}_{side}")
            )
            for group in ("first", "second")
            for side in ("reference", "candidate")
        }
        worse, better = (
            ("first", "second")
            if distance[("first", "reference")] >= distance[("second", "reference")]
            else ("second", "first")
        )
        worse_improved = distance[(worse, "candidate")] < distance[(worse, "reference")]
        better_worsened = (
            distance[(better, "candidate")] > distance[(better, "reference")]
        )
        clear = bool(row.ci_low > 0 or row.ci_high < 0)
        if not clear:
            pattern = "unclear"
        elif row.abs_gap_change >= 0:
            pattern = "widened"
        elif not worse_improved:
            pattern = "leveled_down"
        elif better_worsened:
            pattern = "converged"
        else:
            pattern = "worse_served_improved"
        rows.append(
            {
                "worse_served_group": getattr(row, f"{worse}_group"),
                "worse_served_improved": bool(worse_improved),
                "better_served_worsened": bool(better_worsened),
                "gap_change_pattern": pattern,
            }
        )
    return pd.concat(
        [
            gap_changes.reset_index(drop=True),
            pd.DataFrame(
                rows,
                index=range(len(rows)),
                columns=[
                    "worse_served_group",
                    "worse_served_improved",
                    "better_served_worsened",
                    "gap_change_pattern",
                ],
            ),
        ],
        axis=1,
    )
