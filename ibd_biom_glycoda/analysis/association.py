"""Association analyses for compositional IgG glycomics data."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests

from ibd_biom_glycoda.data.transformations import apply_clr_transformation

ASSOCIATION_FORMULA_RHS = (
    "C(DISEASE, Treatment('HC')) * Age + "
    "C(Sex, Treatment('F')) * Age + I(Age**2) + "
    "C(Cohort, Treatment('UK'))"
)
DISEASE_MAIN_TERMS = (
    "C(DISEASE, Treatment('HC'))[T.SC]",
    "C(DISEASE, Treatment('HC'))[T.CD]",
    "C(DISEASE, Treatment('HC'))[T.UC]",
)


@dataclass
class AssociationRepresentations:
    """Validated percentage and deterministic CLR modeling frames."""

    percentage: pd.DataFrame
    clr: pd.DataFrame
    contract_summary: pd.DataFrame


@dataclass
class AssociationModelResults:
    """Fitted HC3 models and their multiplicity-adjusted terms."""

    fits: Mapping[str, Any]
    terms: pd.DataFrame


def preprocess_linear_modeling(
    df, disease_cat=("Non-IBD", "CD", "UC"), center_age=True
):
    """
    Ensure categorical encoding for ``Sex``, ``Cohort`` and ``DISEASE``
    and optionally center the ``Age`` column around 40 years old

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing at least ``Age``, ``Sex``, ``Cohort`` and
        ``DISEASE`` columns.
    disease_cat : sequence of str, default ('Non-IBD', 'CD', 'UC')
        Ordered categories to use for the ``DISEASE`` categorical.
    center_age : bool, default True
        If True, center the ``Age`` column around 40 years old.

    Returns
    -------
    pandas.DataFrame
        Modified copy of ``df`` with standardized age (if requested) and
        appropriate categorical dtypes.
    """
    df = df.copy()

    if center_age:
        df["Age"] = df["Age"] - 40

    df["Sex"] = df["Sex"].astype("category")
    df["Cohort"] = df["Cohort"].astype("category")
    df["DISEASE"] = pd.Categorical(
        df["DISEASE"], categories=list(disease_cat), ordered=True
    )

    return df


def check_ols_diagnostics(results_fixed, alpha=0.05, cooks_concern=0.5, verbose=True):
    """
    Per-GP diagnostics that vary across models: functional form (RESET),
    influential observations (Cook's distance), and residual shape.

    Parameters
    ----------
    results_fixed : dict
        Mapping of glycan name -> fitted OLS result.
    alpha : float
        Significance level for RESET test.
    cooks_concern : float
        Cook's distance threshold for genuine concern (default 0.5).
        The conservative 4/n threshold is always reported alongside.
    verbose : bool
        If True, prints summary table and flags.

    Returns
    -------
    pd.DataFrame
        One row per GP with diagnostic metrics.
    """

    diag_recs = []
    for glycan, ols in results_fixed.items():
        resid = ols.resid
        n = len(resid)
        conservative_threshold = 4 / n

        try:
            reset_res = linear_reset(ols, power=2, use_f=True)
            reset_p = float(reset_res.pvalue)
            reset_f = float(reset_res.fvalue)
        except (ValueError, np.linalg.LinAlgError) as exc:
            warnings.warn(
                f"RESET could not be computed for {glycan} ({exc!r}); "
                "its functional form is unchecked.",
                stacklevel=2,
            )
            reset_p = np.nan
            reset_f = np.nan

        infl = ols.get_influence()
        cooks = infl.cooks_distance[0]
        max_cooks = float(cooks.max())
        n_above_conservative = int((cooks > conservative_threshold).sum())
        n_above_concern = int((cooks > cooks_concern).sum())

        cooks_median = float(np.median(cooks))
        cooks_p95 = float(np.percentile(cooks, 95))
        cooks_p99 = float(np.percentile(cooks, 99))

        skew = float(stats.skew(resid))
        kurt = float(stats.kurtosis(resid))

        diag_recs.append(
            {
                "glycan": glycan,
                "n_obs": n,
                "reset_F": reset_f,
                "reset_p": reset_p,
                "reset_fail": reset_p < alpha if np.isfinite(reset_p) else None,
                "max_cooks_d": max_cooks,
                "cooks_median": cooks_median,
                "cooks_p95": cooks_p95,
                "cooks_p99": cooks_p99,
                "n_cooks_above_4n": n_above_conservative,
                "cooks_4n_threshold": conservative_threshold,
                "n_cooks_above_concern": n_above_concern,
                "cooks_concern_threshold": cooks_concern,
                "resid_skew": skew,
                "resid_kurtosis": kurt,
            }
        )

    df_diag = pd.DataFrame(diag_recs)

    if verbose:
        n_reset_fail = df_diag["reset_fail"].sum()
        n_concern = (df_diag["n_cooks_above_concern"] > 0).sum()

        print("=" * 68)
        print("  PER-GP OLS DIAGNOSTICS")
        print("=" * 68)
        print(f"  Models checked:            {len(df_diag)}")
        print(f"  RESET failures (p<{alpha}):   {n_reset_fail} / {len(df_diag)}")
        print(f"  GPs with Cook's D > {cooks_concern}:   {n_concern} / {len(df_diag)}")
        print()

        problems = df_diag[
            df_diag["reset_fail"] | (df_diag["n_cooks_above_concern"] > 0)
        ]
        if not problems.empty:
            print("  Flagged GPs:")
            for _, row in problems.iterrows():
                flags = []
                if row["reset_fail"]:
                    flags.append(f"RESET p={row['reset_p']:.4g}")
                if row["n_cooks_above_concern"] > 0:
                    flags.append(
                        f"{row['n_cooks_above_concern']} obs with "
                        f"Cook's D > {cooks_concern} "
                        f"(max={row['max_cooks_d']:.4f})"
                    )
                print(f"    {row['glycan']:25s} {'; '.join(flags)}")
        else:
            print("  No GPs flagged for genuine concern.")

        print()
        print("  Cook's distance distribution across all GPs:")
        print(
            f"    Median:  {df_diag['cooks_median'].min():.6f} – "
            f"{df_diag['cooks_median'].max():.6f}"
        )
        print(
            f"    P95:     {df_diag['cooks_p95'].min():.4f} – "
            f"{df_diag['cooks_p95'].max():.4f}"
        )
        print(
            f"    P99:     {df_diag['cooks_p99'].min():.4f} – "
            f"{df_diag['cooks_p99'].max():.4f}"
        )
        print(
            f"    Max:     {df_diag['max_cooks_d'].min():.4f} – "
            f"{df_diag['max_cooks_d'].max():.4f}"
        )

        max_cooks = df_diag["max_cooks_d"].max()
        relation = "above" if max_cooks > cooks_concern else "at or below"
        print()
        print(
            f"  Observations above the conservative 4/n threshold "
            f"({df_diag['cooks_4n_threshold'].iloc[0]:.4f}): "
            f"{df_diag['n_cooks_above_4n'].min()}-"
            f"{df_diag['n_cooks_above_4n'].max()} per GP."
        )
        print(
            f"  Max Cook's D across all GPs is {max_cooks:.4f}, "
            f"{relation} the concern threshold of {cooks_concern}."
        )
        print("=" * 68)

    return df_diag


def check_term_collinearity(ols_fit) -> tuple[pd.DataFrame, float]:
    """Generalized VIF per model term and the column-equilibrated condition number.

    A categorical factor or an interaction spans several design columns, so
    per-column VIFs depend on the coding and reference level. The generalized
    VIF (Fox and Monette, 1992) treats each term's columns as one block:
    ``GVIF = det(R_term) det(R_rest) / det(R)`` over the correlation matrix of
    the non-intercept columns. ``GVIF ** (1 / (2 df))`` is comparable with
    ``sqrt(VIF)`` across terms of different size, and equals it for 1-df terms.

    The condition number is computed after scaling every design column,
    intercept included, to unit length (Belsley, Kuh and Welsch), so it does
    not reflect the units of age.

    Lower-order terms of an interaction depend on where continuous variables
    are centered; their GVIF does too. The highest-order terms, and joint tests
    of complete term families, do not.

    Parameters
    ----------
    ols_fit : statsmodels OLS result
        A fit from a Patsy formula, so that term-to-column blocks are known.

    Returns
    -------
    tuple of (pandas.DataFrame, float)
        One row per non-intercept term (``term``, ``df``, ``GVIF``,
        ``GVIF_1_2df``), and the equilibrated condition number.

    Raises
    ------
    ValueError
        If the fit carries no Patsy design information.
    """
    design_info = getattr(ols_fit.model.data, "design_info", None)
    if design_info is None:
        raise ValueError("The fit has no Patsy design information.")
    exog = np.asarray(ols_fit.model.exog, dtype=float)
    names = list(ols_fit.model.exog_names)
    intercept = [i for i, name in enumerate(names) if name == "Intercept"]
    non_intercept = [i for i in range(len(names)) if i not in intercept]
    correlation = np.corrcoef(exog[:, non_intercept], rowvar=False)
    position = {names[i]: k for k, i in enumerate(non_intercept)}
    determinant = np.linalg.det(correlation)

    rows = []
    for term, columns in design_info.term_name_slices.items():
        if term == "Intercept":
            continue
        block = [position[name] for name in names[columns]]
        rest = [k for k in range(len(non_intercept)) if k not in block]
        gvif = (
            np.linalg.det(correlation[np.ix_(block, block)])
            * np.linalg.det(correlation[np.ix_(rest, rest)])
            / determinant
        )
        rows.append(
            {
                "term": term,
                "df": len(block),
                "GVIF": float(gvif),
                "GVIF_1_2df": float(gvif ** (1 / (2 * len(block)))),
            }
        )
    equilibrated = exog / np.linalg.norm(exog, axis=0)
    return pd.DataFrame(rows), float(np.linalg.cond(equilibrated))


def check_residual_variance(
    results_fixed: Mapping[str, Any],
    groups: pd.DataFrame,
) -> pd.DataFrame:
    """Breusch-Pagan test and residual spread across groups, per response.

    HC3 standard errors remain valid under heteroscedasticity, but residual
    permutation tests assume exchangeable residuals, and a variance that
    differs by disease is itself a description of the data. Each grouping
    column of ``groups`` gives the ratio of the largest to the smallest group
    residual standard deviation.

    Parameters
    ----------
    results_fixed : mapping
        Response name -> fitted OLS result.
    groups : pandas.DataFrame
        Grouping columns indexed like the fitted rows.

    Returns
    -------
    pandas.DataFrame
        One row per response: Breusch-Pagan LM statistic and p-value, and
        ``sd_ratio_<column>`` for each grouping column.
    """
    rows = []
    for response, fit in results_fixed.items():
        residuals = pd.Series(np.asarray(fit.resid), index=fit.model.data.row_labels)
        lm, lm_p, _, _ = het_breuschpagan(residuals.to_numpy(), fit.model.exog)
        row = {
            "response": response,
            "breusch_pagan_lm": float(lm),
            "breusch_pagan_p": float(lm_p),
        }
        aligned = groups.loc[residuals.index]
        for column in aligned.columns:
            spread = residuals.groupby(aligned[column], observed=True).std(ddof=1)
            row[f"sd_ratio_{column}"] = float(spread.max() / spread.min())
        rows.append(row)
    return pd.DataFrame(rows)


def collect_model_terms(glycan, fit, prefixes=None):
    """
    Collect fixed-effect parameter estimates from a model.

    Parameters
    ----------
    glycan : str
        Name of the glycan (used in the output records).
    fit : statsmodels result
        Fitted model result object with ``params``, ``bse`` and ``pvalues``.
    prefixes : list of str
        Parameter name prefixes to collect (e.g. "C(DISEASE)", "Age").

    Returns
    -------
    list of dict
        List of records with keys: 'glycan', 'param', 'est_fixed',
        'se_fixed' and 'pval_fixed'.
    """

    if prefixes is None:
        prefixes = ["C(DISEASE", "Age", "C(Sex"]

    params = fit.params
    ses = fit.bse
    pvals = fit.pvalues

    records = []
    for param in params.index:
        if any(param.startswith(pref) for pref in prefixes):
            records.append(
                {
                    "glycan": glycan,
                    "param": param,
                    "est_fixed": params[param],
                    "se_fixed": ses[param],
                    "pval_fixed": pvals[param],
                }
            )
    return records


def prepare_association_representations(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    disease_order: Sequence[str] = ("HC", "SC", "CD", "UC"),
    closure_total: float = 100.0,
    closure_atol: float = 1e-8,
    clr_atol: float = 1e-10,
    random_state: int = 42,
) -> AssociationRepresentations:
    """Prepare matched percentage and deterministic CLR modeling frames.

    Parameters
    ----------
    frame : pandas.DataFrame
        Sample-level metadata and strictly positive closed compositions.
    feature_cols : sequence of str
        Ordered compositional peak columns.
    disease_order : sequence of str, optional
        Ordered disease categories, with the reference category first.
    closure_total : float, optional
        Required total for each closed composition.
    closure_atol : float, optional
        Absolute tolerance for the closure contract.
    clr_atol : float, optional
        Absolute tolerance for the deterministic CLR zero-sum contract.
    random_state : int, optional
        Explicit reproducibility interface; deterministic CLR draws no noise.

    Returns
    -------
    AssociationRepresentations
        Matched modeling frames and a compact contract summary.
    """
    features = list(feature_cols)
    required = ["Age", "Sex", "Cohort", "DISEASE", *features]
    missing = [column for column in required if column not in frame]
    if missing:
        raise KeyError(f"Association frame is missing columns: {missing}")
    if not features:
        raise ValueError("feature_cols must contain at least one peak")
    if len(features) != len(set(features)):
        raise ValueError("feature_cols must contain unique peak names")
    if not frame.index.is_unique:
        raise ValueError("Association samples must have a unique index")

    values = frame[features].astype(float)
    array = values.to_numpy()
    if not np.isfinite(array).all() or (array <= 0).any():
        raise ValueError("Compositional peaks must be finite and strictly positive")
    row_sums = values.sum(axis=1)
    if not np.allclose(row_sums, closure_total, rtol=0.0, atol=closure_atol):
        raise ValueError(f"Compositional rows must sum to {closure_total:g}")

    clr_values = apply_clr_transformation(
        values,
        group1=frame.index.tolist(),
        group2=[],
        gamma=0.0,
        custom_scale=None,
        random_state=random_state,
    )
    clr_row_sums = clr_values.sum(axis=1)
    if not np.allclose(clr_row_sums, 0.0, rtol=0.0, atol=clr_atol):
        maximum_error = float(np.abs(clr_row_sums).max())
        raise ValueError(
            "CLR coordinates must sum to zero within each sample; "
            f"maximum absolute error is {maximum_error:.3g}"
        )

    percentage = preprocess_linear_modeling(
        frame.copy(), disease_cat=list(disease_order), center_age=True
    )
    clr = frame.copy()
    clr[features] = clr_values
    clr = preprocess_linear_modeling(
        clr, disease_cat=list(disease_order), center_age=True
    )
    contract_summary = pd.DataFrame(
        {
            "Contract": [
                "Samples",
                "Peaks",
                "Closed row-sum range",
                "Maximum absolute CLR row sum",
                "CLR gamma",
            ],
            "Observed": [
                len(frame),
                len(features),
                f"{row_sums.min():.8f}-{row_sums.max():.8f}",
                f"{np.abs(clr_row_sums).max():.3g}",
                "0 (deterministic)",
            ],
        }
    )
    return AssociationRepresentations(percentage, clr, contract_summary)


def adjust_bh(
    p_values: Sequence[float], *, alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Benjamini-Hochberg without changing test families.

    Parameters
    ----------
    p_values : sequence of float
        Raw p-values from one prespecified multiplicity family.
    alpha : float, optional
        Family false-discovery-rate threshold.

    Returns
    -------
    tuple of numpy.ndarray
        BH adjusted p-values and rejection indicators.
    """
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("p_values must be a non-empty one-dimensional sequence")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("p_values must be finite and lie in [0, 1]")
    _, adjusted, _, _ = multipletests(values, alpha=alpha, method="fdr_bh")
    return adjusted, adjusted < alpha


def fit_association_models(
    frame: pd.DataFrame,
    response_cols: Sequence[str],
    *,
    formula_rhs: str = ASSOCIATION_FORMULA_RHS,
    cov_type: str = "HC3",
    alpha: float = 0.05,
    term_prefixes: Sequence[str] = (
        "C(DISEASE",
        "Age",
        "I(Age ** 2)",
        "C(Sex",
    ),
) -> AssociationModelResults:
    """Fit matched OLS models and adjust each coefficient family over peaks.

    Each response uses the same sample rows, formula, and HC3 covariance
    estimator. Multiplicity is controlled separately for each model term, so
    the 24 peaks within a disease contrast form one prespecified family.

    Parameters
    ----------
    frame : pandas.DataFrame
        Prepared modeling frame with centered age and categorical metadata.
    response_cols : sequence of str
        Response peaks or balances to model.
    formula_rhs : str, optional
        Right-hand side shared by all models.
    cov_type : str, optional
        Statsmodels covariance estimator.
    alpha : float, optional
        BH false-discovery-rate threshold.
    term_prefixes : sequence of str, optional
        Model-term prefixes retained in the result table.

    Returns
    -------
    AssociationModelResults
        Fitted models and a tidy coefficient table containing 95% confidence
        intervals, ``q_bh``, and ``significant_bh``.
    """
    responses = list(response_cols)
    missing = [column for column in responses if column not in frame]
    if missing:
        raise KeyError(f"Association responses are missing: {missing}")
    if not responses or len(responses) != len(set(responses)):
        raise ValueError("response_cols must be non-empty and unique")

    fits: dict[str, Any] = {}
    records: list[dict[str, object]] = []
    for response in responses:
        fit = smf.ols(f"{response} ~ {formula_rhs}", data=frame).fit(cov_type=cov_type)
        fits[response] = fit
        records.extend(collect_model_terms(response, fit, prefixes=list(term_prefixes)))

    terms = pd.DataFrame(records)
    terms["ci_lower"] = terms["est_fixed"] - 1.96 * terms["se_fixed"]
    terms["ci_upper"] = terms["est_fixed"] + 1.96 * terms["se_fixed"]
    terms["q_bh"] = np.nan
    terms["significant_bh"] = False
    for _, positions in terms.groupby("param", sort=False).groups.items():
        adjusted, rejected = adjust_bh(
            terms.loc[positions, "pval_fixed"].to_numpy(), alpha=alpha
        )
        terms.loc[positions, "q_bh"] = adjusted
        terms.loc[positions, "significant_bh"] = rejected
    return AssociationModelResults(fits=fits, terms=terms)


def extract_disease_main_associations(terms: pd.DataFrame) -> pd.DataFrame:
    """Return ordered HC-referenced disease main effects from a term table."""
    required = {
        "glycan",
        "param",
        "est_fixed",
        "se_fixed",
        "ci_lower",
        "ci_upper",
        "pval_fixed",
        "q_bh",
        "significant_bh",
    }
    missing = sorted(required.difference(terms.columns))
    if missing:
        raise KeyError(f"Association term table is missing columns: {missing}")
    term_to_contrast = {
        term: term.split("[T.", 1)[1].rstrip("]") + " vs HC"
        for term in DISEASE_MAIN_TERMS
    }
    main = terms.loc[terms["param"].isin(DISEASE_MAIN_TERMS)].copy()
    main["Contrast"] = main["param"].map(term_to_contrast)
    order = [term_to_contrast[term] for term in DISEASE_MAIN_TERMS]
    main["Contrast"] = pd.Categorical(main["Contrast"], order, ordered=True)
    return main.sort_values(["Contrast", "glycan"]).reset_index(drop=True)


def compare_association_representations(
    percentage_terms: pd.DataFrame,
    clr_terms: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare matched percentage and deterministic CLR disease conclusions.

    Returns a contrast-level concordance summary and peak-level paired details.
    Coefficient magnitudes are retained on their native scales and are not
    compared directly.
    """
    percentage = extract_disease_main_associations(percentage_terms)
    clr = extract_disease_main_associations(clr_terms)
    paired = percentage.merge(
        clr,
        on=["glycan", "param", "Contrast"],
        suffixes=("_percentage", "_clr"),
        validate="one_to_one",
    )
    paired["Direction concordant"] = np.sign(paired["est_fixed_percentage"]) == np.sign(
        paired["est_fixed_clr"]
    )
    paired["Significance changed"] = (
        paired["significant_bh_percentage"] != paired["significant_bh_clr"]
    )

    rows: list[dict[str, object]] = []
    for contrast, subset in paired.groupby("Contrast", observed=True, sort=False):
        percentage_sig = subset["significant_bh_percentage"]
        clr_sig = subset["significant_bh_clr"]
        changed = subset.loc[subset["Significance changed"], "glycan"]
        rows.append(
            {
                "Contrast": str(contrast),
                "Peaks": len(subset),
                "Direction concordant": int(subset["Direction concordant"].sum()),
                "TA discoveries": int(percentage_sig.sum()),
                "CLR discoveries": int(clr_sig.sum()),
                "Both": int((percentage_sig & clr_sig).sum()),
                "TA only": int((percentage_sig & ~clr_sig).sum()),
                "CLR only": int((~percentage_sig & clr_sig).sum()),
                "Changed peaks": ", ".join(changed) if len(changed) else "None",
            }
        )
    return pd.DataFrame(rows), paired


def compute_logratio_balance(
    frame: pd.DataFrame,
    numerator_cols: Sequence[str],
    denominator_cols: Sequence[str],
    *,
    name: str = "balance",
) -> pd.Series:
    """Compute a normalized log2 balance between two disjoint peak sets.

    The balance is ``sqrt(rs / (r + s))`` times the log-ratio of geometric
    means, where ``r`` and ``s`` are the numbers of numerator and denominator
    peaks, respectively.
    """
    numerator = list(numerator_cols)
    denominator = list(denominator_cols)
    if not numerator or not denominator:
        raise ValueError("Both balance peak sets must be non-empty")
    if len(numerator) != len(set(numerator)) or len(denominator) != len(
        set(denominator)
    ):
        raise ValueError("Balance peak sets must not contain duplicates")
    overlap = sorted(set(numerator).intersection(denominator))
    if overlap:
        raise ValueError(f"Balance peak sets must be disjoint; overlap: {overlap}")
    missing = [column for column in [*numerator, *denominator] if column not in frame]
    if missing:
        raise KeyError(f"Balance frame is missing columns: {missing}")
    values = frame[[*numerator, *denominator]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Balance peaks must be finite and strictly positive")

    r = len(numerator)
    s = len(denominator)
    normalization = np.sqrt(r * s / (r + s))
    log_numerator = np.log2(frame[numerator].to_numpy(dtype=float)).mean(axis=1)
    log_denominator = np.log2(frame[denominator].to_numpy(dtype=float)).mean(axis=1)
    return pd.Series(
        normalization * (log_numerator - log_denominator),
        index=frame.index,
        name=name,
    )
