"""Pre-modeling representation and support-count tables.

These describe who is represented in an analysis dataset -- by cohort, age
group, sex, and their intersection -- before any model is fit. They reuse the
low-support and non-estimability conventions defined in
:mod:`ibd_biom_glycoda.evaluation.metrics` so a reader sees the same
"LOW SUPPORT" / "NOT ESTIMABLE" language here as in the downstream
performance tables.

@author: Konstantinos Flevaris
"""

import numpy as np
import pandas as pd

from ibd_biom_glycoda.evaluation.metrics import support_flag

DEFAULT_CASE_LABEL = "Case"
DEFAULT_CONTROL_LABEL = "Control"

ALL_LABEL = "All"


def _case_control_counts(disease, case_label, control_label):
    """Return (n_cases, n_controls) for a disease-label series."""
    n_cases = int((disease == case_label).sum())
    n_controls = int((disease == control_label).sum())
    return n_cases, n_controls


def _participant_ids(df, id_col):
    """Return the participant-identifier series, falling back to the index."""
    return df[id_col] if id_col in df.columns else df.index.to_series()


def build_representation_table(
    df,
    diagnostic_comparison=None,
    id_col="Imperial_ID",
    disease_col="DISEASE",
    cohort_col="Cohort",
    age_group_col="Age_Group",
    sex_col="Sex",
    case_label=DEFAULT_CASE_LABEL,
    control_label=DEFAULT_CONTROL_LABEL,
):
    """Build a support-count table by cohort and by cohort-age-sex cell.

    One row summarizes the whole dataset, one row summarizes each cohort, and
    one row summarizes each cohort-by-age-group-by-sex cell, all flagged with
    the same ``LOW SUPPORT`` / ``NOT ESTIMABLE`` convention used for
    performance tables (:func:`ibd_biom_glycoda.evaluation.metrics.support_flag`).
    This describes the sample, not a model result: it has no dependency on
    predictions and can be produced as soon as a diagnostic comparison dataset exists.

    Parameters
    ----------
    df : pd.DataFrame
        Prepared diagnostic comparison dataset, one row per participant.
    diagnostic_comparison : str, optional
        Diagnostic comparison label recorded in the ``Diagnostic comparison`` column of the output, for
        stacking tables from more than one diagnostic comparison definition.
    id_col : str, optional
        Participant identifier column, used only to check uniqueness. Falls
        back to the DataFrame index if not present as a column.
    disease_col, cohort_col, age_group_col, sex_col : str, optional
        Column names for outcome, cohort, pre-specified age group, and sex.
    case_label, control_label : str, optional
        Values of ``disease_col`` denoting cases and controls.

    Returns
    -------
    pd.DataFrame
        One row per (cohort, age group, sex) cell, plus a per-cohort row
        (``Age Group`` and ``Sex`` set to ``"All"``) and an overall row
        (``Cohort`` also ``"All"``). Columns: ``Diagnostic comparison``, ``Cohort``,
        ``Age Group``, ``Sex``, ``N``, ``N Cases``, ``N Controls``,
        ``Case Fraction``, ``Support Flag``.

    Raises
    ------
    ValueError
        If ``df`` is empty, if participant identifiers are not unique, or if
        any required column is missing.
    """
    if df.empty:
        raise ValueError("build_representation_table: df is empty.")

    required = [disease_col, cohort_col, age_group_col, sex_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"build_representation_table: df is missing columns {missing}."
        )

    participant_ids = _participant_ids(df, id_col)
    if participant_ids.duplicated().any():
        n_dup = int(participant_ids.duplicated().sum())
        raise ValueError(
            f"build_representation_table: {n_dup} duplicate participant "
            f"identifier(s) in '{id_col}'; identifiers must be unique."
        )

    def _row(label_cohort, label_age, label_sex, subset):
        n_cases, n_controls = _case_control_counts(
            subset[disease_col], case_label, control_label
        )
        n = n_cases + n_controls
        support = {"n": n, "n_cases": n_cases, "n_controls": n_controls}
        return {
            "Diagnostic comparison": diagnostic_comparison,
            "Cohort": label_cohort,
            "Age Group": label_age,
            "Sex": label_sex,
            "N": n,
            "N Cases": n_cases,
            "N Controls": n_controls,
            "Case Fraction": (n_cases / n) if n else np.nan,
            "Support Flag": support_flag(support),
        }

    rows = [_row(ALL_LABEL, ALL_LABEL, ALL_LABEL, df)]

    for cohort, cohort_df in df.groupby(cohort_col, observed=True):
        rows.append(_row(cohort, ALL_LABEL, ALL_LABEL, cohort_df))
        for (age_group, sex), cell_df in cohort_df.groupby(
            [age_group_col, sex_col], observed=True
        ):
            rows.append(_row(cohort, age_group, sex, cell_df))

    return pd.DataFrame(rows)


def summarize_excluded_diagnoses(
    df_raw, df_processed, disease_col="DISEASE", id_col="Imperial_ID"
):
    """Report diagnosis codes present before filtering but absent afterward.

    Compares participant identifiers rather than raw category labels, since a
    processed dataset commonly remaps ``DISEASE`` codes (for example several
    codes collapsed into ``'HC'``) before dropping any rows; comparing labels
    directly would flag every remapped code as "excluded" even though its
    participants remain.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Dataset before comparison-specific filtering.
    df_processed : pd.DataFrame
        Diagnostic comparison dataset after filtering.
    disease_col : str, optional
        Raw diagnosis column name, read from ``df_raw``.
    id_col : str, optional
        Participant identifier column, or the index if not a column, in both
        ``df_raw`` and ``df_processed``.

    Returns
    -------
    pd.DataFrame
        Columns ``Diagnosis``, ``N Excluded``, ``N Retained``, one row per
        raw diagnosis code with at least one excluded participant, ordered by
        ``N Excluded`` descending.

    Raises
    ------
    ValueError
        If ``disease_col`` is missing from ``df_raw``.
    """
    if disease_col not in df_raw.columns:
        raise ValueError(
            f"summarize_excluded_diagnoses: df_raw is missing '{disease_col}'."
        )

    raw_ids = _participant_ids(df_raw, id_col)
    retained_ids = set(_participant_ids(df_processed, id_col))

    excluded_mask = ~raw_ids.isin(retained_ids)
    excluded_diagnoses = df_raw.loc[excluded_mask, disease_col]
    retained_diagnoses = df_raw.loc[~excluded_mask, disease_col]

    excluded_counts = excluded_diagnoses.value_counts()
    retained_counts = retained_diagnoses.value_counts()

    columns = ["Diagnosis", "N Excluded", "N Retained"]
    if excluded_counts.empty:
        return pd.DataFrame(columns=columns)

    rows = [
        {
            "Diagnosis": diagnosis,
            "N Excluded": int(count),
            "N Retained": int(retained_counts.get(diagnosis, 0)),
        }
        for diagnosis, count in excluded_counts.items()
    ]
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values("N Excluded", ascending=False)
        .reset_index(drop=True)
    )
