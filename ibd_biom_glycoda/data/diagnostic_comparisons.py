"""Canonical definitions of the binary diagnostic comparisons used for prediction.

Each diagnostic comparison notebook selects one definition by key. Diagnoses, eligible
cohorts, outcome labels, and figure names are read from here so that the four
notebooks cannot drift apart on what a case, a control, or a held-out cohort is.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ibd_biom_glycoda.data.dataset import disease_category, prepare_ibd_dataset

__all__ = [
    "BALANCED_OPERATING_POINT",
    "DIAGNOSTIC_COMPARISONS",
    "OPERATING_POINT_KINDS",
    "SCREENING_OPERATING_POINT",
    "DiagnosticComparison",
    "OperatingPointRule",
    "annotate_exclusion_reasons",
    "get_diagnostic_comparison",
    "prepare_diagnostic_comparison_dataset",
]

NEUTRAL_OUTCOME_COLOR = "0.55"
OPERATING_POINT_KINDS = ("screening", "balanced")


@dataclass(frozen=True)
class OperatingPointRule:
    """How a diagnostic comparison's group-blind threshold is selected from development data.

    ``screening`` takes the highest threshold whose development sensitivity
    reaches ``target_sensitivity``: for diagnostic comparisons where a missed case is the
    error to avoid. ``balanced`` maximizes development balanced accuracy
    (Youden's J), which does not favor either outcome class: for diagnostic comparisons
    where neither error is a missed disease and which class is coded positive
    is a labeling convention.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, a screening rule lacks a target in (0, 1], or
        a balanced rule is given one.
    """

    kind: str
    target_sensitivity: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in OPERATING_POINT_KINDS:
            raise ValueError(
                f"kind must be one of {OPERATING_POINT_KINDS}, got {self.kind!r}."
            )
        if self.kind == "screening":
            if self.target_sensitivity is None or not 0 < self.target_sensitivity <= 1:
                raise ValueError(
                    "A screening rule needs target_sensitivity in (0, 1], "
                    f"got {self.target_sensitivity!r}."
                )
        elif self.target_sensitivity is not None:
            raise ValueError("A balanced rule takes no target_sensitivity.")

    @property
    def strategy(self) -> str:
        """The ``threshold_strategy`` label recorded on every assessed row."""
        if self.kind == "screening":
            return f"sensitivity_{self.target_sensitivity:.2f}_development"
        return "balanced_accuracy_development"


SCREENING_OPERATING_POINT = OperatingPointRule("screening", target_sensitivity=0.90)
BALANCED_OPERATING_POINT = OperatingPointRule("balanced")


@dataclass(frozen=True)
class DiagnosticComparison:
    """One binary diagnostic comparison: who is a case, who is a control, and where.

    ``cohorts`` lists every cohort that contains both outcome classes. A cohort
    missing either class cannot serve as development or held-out data, so it is
    removed before splitting rather than averaged in as a different task.
    ``operating_point`` says how its threshold is chosen from development data.
    ``label`` is the diagnostic comparison's name in figures and tables; ``key`` names files.
    """

    key: str
    label: str
    title: str
    description: str
    case_diagnoses: tuple[str, ...]
    control_diagnoses: tuple[str, ...]
    cohorts: tuple[str, ...]
    case_label: str
    control_label: str
    case_color_key: str | None
    control_color_key: str | None
    all_positive_label: str
    none_positive_label: str
    operating_point: OperatingPointRule = SCREENING_OPERATING_POINT

    def __post_init__(self) -> None:
        overlap = set(self.case_diagnoses) & set(self.control_diagnoses)
        if overlap:
            raise ValueError(
                f"Diagnostic comparison {self.key!r} lists {sorted(overlap)} as both case and control."
            )
        if not (self.case_diagnoses and self.control_diagnoses and self.cohorts):
            raise ValueError(
                f"Diagnostic comparison {self.key!r} needs case diagnoses, control diagnoses, and cohorts."
            )

    @property
    def eligible_diagnoses(self) -> tuple[str, ...]:
        return (*self.case_diagnoses, *self.control_diagnoses)

    def outcome_labels(self) -> dict[int, str]:
        """Map the encoded outcome (0 control, 1 case) to its display label."""
        return {0: self.control_label, 1: self.case_label}

    def outcome_colors(self, disease_colors: Mapping[str, str]) -> dict[int, str]:
        """Map the encoded outcome to a palette color, gray when no key is set."""
        return {
            outcome: disease_colors.get(key, NEUTRAL_OUTCOME_COLOR)
            if key
            else NEUTRAL_OUTCOME_COLOR
            for outcome, key in ((0, self.control_color_key), (1, self.case_color_key))
        }


DIAGNOSTIC_COMPARISONS: dict[str, DiagnosticComparison] = {
    diagnostic_comparison.key: diagnostic_comparison
    for diagnostic_comparison in (
        DiagnosticComparison(
            key="ibd_vs_sc",
            label="IBD vs SC",
            title="IBD versus symptomatic controls",
            description=(
                "Primary comparison. Cases are participants with CD or UC, and controls are SC. "
                "The UK, US, and NL cohorts are eligible; the IT cohort recruited no SC."
            ),
            case_diagnoses=("CD", "UC"),
            control_diagnoses=("SC",),
            cohorts=("UK", "US", "NL"),
            case_label="IBD",
            control_label="Symptomatic control",
            case_color_key="IBD",
            control_color_key="SC",
            all_positive_label="Refer all",
            none_positive_label="Refer none",
        ),
        DiagnosticComparison(
            key="ibd_vs_hc",
            label="IBD vs HC",
            title="IBD versus healthy controls",
            description=(
                "Cases are participants with CD or UC, and controls are HC. All four cohorts "
                "are eligible."
            ),
            case_diagnoses=("CD", "UC"),
            control_diagnoses=("HC",),
            cohorts=("UK", "US", "IT", "NL"),
            case_label="IBD",
            control_label="Healthy control",
            case_color_key="IBD",
            control_color_key="HC",
            all_positive_label="Classify all as IBD",
            none_positive_label="Classify none as IBD",
        ),
        DiagnosticComparison(
            key="ibd_vs_non_ibd",
            label="IBD vs Non-IBD",
            title="IBD versus non-IBD controls",
            description=(
                "Cases are participants with CD or UC, and controls are HC and SC combined. All "
                "four cohorts are eligible; the IT cohort contributes HC only."
            ),
            case_diagnoses=("CD", "UC"),
            control_diagnoses=("HC", "SC"),
            cohorts=("UK", "US", "IT", "NL"),
            case_label="IBD",
            control_label="Non-IBD control",
            case_color_key="IBD",
            control_color_key=None,
            all_positive_label="Classify all as IBD",
            none_positive_label="Classify none as IBD",
        ),
        DiagnosticComparison(
            key="cd_vs_uc",
            label="CD vs UC",
            title="CD versus UC",
            description=(
                "Participants with UC are the positive class and participants with CD the "
                "negative class. All four cohorts are eligible."
            ),
            case_diagnoses=("UC",),
            control_diagnoses=("CD",),
            cohorts=("UK", "US", "IT", "NL"),
            case_label="UC",
            control_label="CD",
            case_color_key="UC",
            control_color_key="CD",
            all_positive_label="Classify all as UC",
            none_positive_label="Classify none as UC",
            # Every participant has IBD and UC-positive is a coding convention,
            # so no subtype error is privileged as a missed disease.
            operating_point=BALANCED_OPERATING_POINT,
        ),
    )
}


def get_diagnostic_comparison(key: str) -> DiagnosticComparison:
    """Return the registered diagnostic comparison definition for ``key``.

    Raises
    ------
    KeyError
        If ``key`` is not a registered diagnostic comparison.
    """
    try:
        return DIAGNOSTIC_COMPARISONS[key]
    except KeyError:
        raise KeyError(
            f"Unknown diagnostic comparison {key!r}; choose from {sorted(DIAGNOSTIC_COMPARISONS)}."
        ) from None


def prepare_diagnostic_comparison_dataset(
    df_raw: pd.DataFrame,
    diagnostic_comparison: DiagnosticComparison,
    **prepare_kwargs,
) -> tuple[pd.DataFrame, list[str]]:
    """Build the analysis table for one diagnostic comparison, restricted to its cohorts.

    Parameters
    ----------
    df_raw
        Raw baseline workbook as returned by ``load_dataset_excel``.
    diagnostic_comparison
        Definition whose diagnoses and cohorts select the participants.
    **prepare_kwargs
        Passed to ``prepare_ibd_dataset`` (for example ``glycan_threshold``).

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        Participants indexed by ``Imperial_ID`` with ``DISEASE`` recoded to
        ``Case``/``Control``, and the retained glycan-peak columns.

    Raises
    ------
    ValueError
        If participant IDs repeat, a registered cohort is absent, or a cohort
        lacks either outcome class.
    """
    df_binary, coda_cols = prepare_ibd_dataset(
        df_raw,
        binary=True,
        controls=list(diagnostic_comparison.control_diagnoses),
        cases=list(diagnostic_comparison.case_diagnoses),
        **prepare_kwargs,
    )
    df_binary = df_binary.loc[
        df_binary["Cohort"].isin(diagnostic_comparison.cohorts)
    ].copy()

    if df_binary.index.duplicated().any():
        duplicated = sorted(df_binary.index[df_binary.index.duplicated()].unique())[:5]
        raise ValueError(
            f"Participant identifiers repeat within {diagnostic_comparison.key}: {duplicated}."
        )
    missing = sorted(
        set(diagnostic_comparison.cohorts) - set(df_binary["Cohort"].unique())
    )
    if missing:
        raise ValueError(
            f"Diagnostic comparison {diagnostic_comparison.key} has no participants in cohorts {missing}."
        )
    classes = df_binary.groupby("Cohort", observed=True)["DISEASE"].nunique()
    one_class = sorted(classes.index[classes < 2])
    if one_class:
        raise ValueError(
            f"Diagnostic comparison {diagnostic_comparison.key} cohorts {one_class} lack cases or controls; "
            "remove them from the diagnostic comparison's cohorts."
        )
    return df_binary, coda_cols


def annotate_exclusion_reasons(
    excluded: pd.DataFrame,
    diagnostic_comparison: DiagnosticComparison,
) -> pd.DataFrame:
    """Add a ``Reason`` column to ``summarize_excluded_diagnoses`` output.

    ``prepare_diagnostic_comparison_dataset`` removes participants for exactly two reasons:
    a diagnosis outside the diagnostic comparison, or an eligible diagnosis from a cohort
    the diagnostic comparison does not include.
    """
    eligible = np.array(
        [
            disease_category(code) in diagnostic_comparison.eligible_diagnoses
            for code in excluded["Diagnosis"]
        ],
        dtype=bool,
    )
    return excluded.assign(
        Reason=np.where(
            eligible,
            "Eligible diagnosis from a cohort outside the diagnostic comparison",
            "Diagnosis outside the diagnostic comparison",
        )
    )
