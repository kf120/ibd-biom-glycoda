"""Display names for figures and tables.

Code identifiers (diagnostic comparison keys, metric names, predictor sets, subgroup codes)
stay stable because files and joins depend on them; these maps give the words
a reader sees. Diagnostic comparison names live on the diagnostic comparison definitions themselves.
"""

from collections.abc import Iterable

from ibd_biom_glycoda.data.diagnostic_comparisons import DIAGNOSTIC_COMPARISONS
from ibd_biom_glycoda.data.glycan_traits import TRAIT_BALANCES

METRIC_LABELS: dict[str, str] = {
    "AUROC": "AUROC",
    "AUPRC": "AUPRC",
    "LogLoss": "Log loss",
    "Brier": "Brier score",
    "CalibrationIntercept": "Calibration intercept",
    "CalibrationSlope": "Calibration slope",
    "Sensitivity": "Sensitivity",
    "Specificity": "Specificity",
    "Precision": "PPV",
    "NPV": "NPV",
    "FNR": "FNR",
    "FPR": "FPR",
    "PositiveLikelihoodRatio": "Positive likelihood ratio",
    "NegativeLikelihoodRatio": "Negative likelihood ratio",
    "MeanScoreCases": "Mean score, cases",
    "MeanScoreControls": "Mean score, controls",
    "AdjustedAUROC": "Covariate-adjusted AUROC",
    "CovariateAUROCGap": "AUROC − adjusted AUROC",
    "ResidualAgeEffect": "Residual age effect",
    "ResidualFemaleEffect": "Residual female effect",
    "Observed - predicted": "Observed − predicted",
}

PREDICTOR_SET_LABELS: dict[str, str] = {
    "gp_demographic": "Glycans + age, sex",
    "gp": "Glycans",
    "demographic": "Age, sex",
    "gp_demographic_sex_galactosylation": "Glycans + age, sex + sex × galactosylation",
}

WEIGHT_STRATEGY_LABELS: dict[str, str] = {
    "none": "Unweighted",
    "disease_age_sex_equalized": "Equalized",
    "disease_age_sex_sqrt": "Square-root",
    "disease_age_sex_equalized_outcome_preserved": "Equalized, outcome-preserving",
    "disease_age_sex_sqrt_outcome_preserved": "Square-root, outcome-preserving",
}

MODEL_LABELS: dict[str, str] = {"LR": "LR", "XB": "XB"}
PROCESSOR_LABELS: dict[str, str] = {"Raw": "TA", "CLR": "CLR", "GlyCmp": "GlyCompare"}
"""``Raw`` is the code key for total-area (TA) normalized GPs with no further transformation."""

SUBGROUP_LABELS: dict[str, str] = {
    "<40 | F": "Female <40",
    ">40 | F": "Female >40",
    "<40 | M": "Male <40",
    ">40 | M": "Male >40",
    "F": "Female",
    "M": "Male",
    "<40": "Under 40 years",
    ">40": "Over 40 years",
    "All": "All",
}

DEPLOYMENT_MODE_LABELS: dict[str, str] = {
    "ready_made": "Original",
    "intercept_update": "Intercept update",
    "intercept_and_slope": "Intercept-and-slope update",
    "age_update": "Age-aware update",
    "age_sex_update": "Age- and sex-aware update",
}

TEST_METHOD_LABELS: dict[str, str] = {
    "peak_percentage_simes": "Peaks, TA (any)",
    "peak_clr_simes": "Peaks, CLR (any)",
    "balance_simes": "Balances (any)",
    "balance_hotelling": "Balances, joint",
    "full_logratio_hotelling": "All log-ratios, joint",
}


BALANCE_LABELS: dict[str, str] = {
    balance.name: balance.label for balance in TRAIT_BALANCES
}
DIAGNOSTIC_COMPARISON_LABELS: dict[str, str] = {
    key: e.label for key, e in DIAGNOSTIC_COMPARISONS.items()
}

_ALL_LABELS: dict[str, str] = {
    **METRIC_LABELS,
    **PREDICTOR_SET_LABELS,
    **WEIGHT_STRATEGY_LABELS,
    **MODEL_LABELS,
    **PROCESSOR_LABELS,
    **SUBGROUP_LABELS,
    **DEPLOYMENT_MODE_LABELS,
    **TEST_METHOD_LABELS,
    **BALANCE_LABELS,
    **DIAGNOSTIC_COMPARISON_LABELS,
}


def pipeline_label(pipeline: str) -> str:
    """``"XB+GlyCmp"`` -> ``"XB + GlyCompare"``."""
    model, _, processor = pipeline.partition("+")
    if not processor:
        return label(pipeline)
    return f"{MODEL_LABELS.get(model, model)} + {PROCESSOR_LABELS.get(processor, processor)}"


def label(value: object) -> str:
    """Display name of a code identifier; unknown codes lose their underscores."""
    text = str(value)
    if text in _ALL_LABELS:
        return _ALL_LABELS[text]
    if "+" in text:
        return pipeline_label(text)
    return text.replace("_", " ")


def labels(values: Iterable[object]) -> list[str]:
    """Display names of several code identifiers, in order."""
    return [label(value) for value in values]
