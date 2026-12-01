"""Disease-by-sex-by-age inference on glycan trait balances.

Each response is a prespecified trait balance (see
:mod:`ibd_biom_glycoda.data.glycan_traits`): a log-ratio describing a
combined, relative change across several glycans. The model for every
balance is

    balance ~ disease * sex * age + RCS(age) + cohort + cohort x disease

with disease referenced to healthy controls, sex to women, and cohort to the
UK. The disease, sex, and interaction terms use linear age; the restricted
cubic spline adds a shared nonlinear age shape (replacing a single quadratic,
which failed RESET once the interactions were added). The cohort-by-disease
term (on by default) lets each site have its own disease shift, so that
site-specific disease effects cannot reach the sex terms through the unequal
sex mix of the disease groups across sites. Only observed cohort-by-disease
cells get a column. The sex modification itself is assumed common to all
sites.

Inference follows three rules:

- **Joint tests of complete term families.** Lower-order terms of an
  interaction (for example disease-by-sex) describe one age, the center, so
  they are not tested alone. The tested families -- disease-by-sex together
  with disease-by-sex-by-age, and disease-by-sex-by-age alone -- do not depend
  on where age is centered.
- **Heteroscedasticity-robust statistics, wild-bootstrap p-values.** Residual
  variance differs by disease, so the Wald statistic uses HC3 and its p-value
  comes from a restricted wild bootstrap with Rademacher weights. The same
  weight multiplies every balance of a participant, so the dependence among
  balances is preserved in multi-balance tests.
- **Simple effects instead of raw coefficients.** Disease differences are
  reported for each sex at stated ages, only within the age range that every
  compared group covers. With cohort-by-disease, a disease difference is the
  average of the site-specific differences, weighted by each site's number of
  participants in the two compared groups.

Balance families with more than one balance (galactosylation) are tested
jointly, as one multivariate hypothesis.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices, dmatrix
from scipy import stats

from ibd_biom_glycoda.analysis.association import (
    adjust_bh,
    check_ols_diagnostics,
    check_residual_variance,
    check_term_collinearity,
)
from ibd_biom_glycoda.data.glycan_traits import (
    TRAIT_BALANCES,
    TraitBalance,
)

__all__ = [
    "AGE_SHAPES",
    "AGE_SPLINE_COLUMNS",
    "AGE_SPLINE_QUANTILES",
    "INTERACTION_FORMULA_RHS",
    "SPECIFICATIONS",
    "TERM_FAMILIES",
    "BalanceModelDesign",
    "age_spline_knots",
    "assess_balance_model_assumptions",
    "balance_families",
    "build_balance_model_design",
    "cohort_disease_column",
    "disease_association_columns",
    "disease_effect_stability",
    "fit_balance_models",
    "jointly_test_disease_associations",
    "jointly_test_term_families",
    "representation_concordance",
    "restricted_cubic_spline",
    "robust_wald_statistic",
    "simple_disease_effects",
    "simple_effect_contrasts",
    "specification_sensitivity",
    "summarize_claims",
    "wild_bootstrap_wald_test",
]

DISEASE_TERM = "C(DISEASE, Treatment('HC'))"
SEX_TERM = "C(Sex, Treatment('F'))"
COHORT_TERM = "C(Cohort, Treatment('UK'))"
AGE_SPLINE_QUANTILES = (0.05, 0.35, 0.65, 0.95)
"""Knot quantiles of a 4-knot restricted cubic spline (Harrell, 2015)."""
AGE_SPLINE_COLUMNS = ("age_spline_1", "age_spline_2")
INTERACTION_FORMULA_RHS = (
    f"{DISEASE_TERM} * {SEX_TERM} * Age + "
    f"{' + '.join(AGE_SPLINE_COLUMNS)} + {COHORT_TERM}"
)
TERM_FAMILIES: Mapping[str, tuple[str, ...]] = {
    "sex_modification_of_disease": (
        f"{DISEASE_TERM}:{SEX_TERM}",
        f"{DISEASE_TERM}:{SEX_TERM}:Age",
    ),
    "age_varying_sex_modification": (f"{DISEASE_TERM}:{SEX_TERM}:Age",),
}
"""Tested term families. Both are invariant to the centering of age."""

_DISEASES = ("HC", "SC", "CD", "UC")
_SEXES = ("F", "M")
_REFERENCE_COHORT = "UK"
_REFERENCE_DISEASE = "HC"


def cohort_disease_column(cohort: str, disease: str) -> str:
    """Name of the indicator column for one cohort-by-disease cell."""
    name = f"cohort_{cohort}_x_{disease}"
    if not name.isidentifier():
        raise ValueError(f"Cohort {cohort!r} does not give a valid column name.")
    return name


def _cohort_disease_indicators(
    frame: pd.DataFrame, cells: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            cohort_disease_column(cohort, disease): (
                frame["Cohort"].astype(str).eq(cohort)
                & frame["DISEASE"].astype(str).eq(disease)
            ).astype(float)
            for cohort, disease in cells
        },
        index=frame.index,
    )


def restricted_cubic_spline(
    values: np.ndarray, knots: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Return the nonlinear columns of a restricted cubic spline.

    For ``K`` knots there are ``K - 2`` columns; with the linear term they span
    cubic splines that are linear beyond the outer knots. Columns are divided
    by ``(t_K - t_1) ** 2`` so they share the scale of ``values``.

    Raises
    ------
    ValueError
        If fewer than three knots are given or knots are not strictly increasing.
    """
    t = np.asarray(knots, dtype=float)
    if t.ndim != 1 or len(t) < 3 or not np.all(np.diff(t) > 0):
        raise ValueError(
            "A restricted cubic spline needs at least three strictly increasing knots."
        )
    x = np.asarray(values, dtype=float)[:, None]

    def cube(u: np.ndarray) -> np.ndarray:
        return np.clip(u, 0.0, None) ** 3

    k = len(t)
    last, penultimate = t[-1], t[-2]
    inner = t[: k - 2][None, :]
    columns = (
        cube(x - inner)
        - cube(x - penultimate) * (last - inner) / (last - penultimate)
        + cube(x - last) * (penultimate - inner) / (last - penultimate)
    )
    return columns / (last - t[0]) ** 2


def age_spline_knots(
    age: pd.Series, quantiles: Sequence[float] = AGE_SPLINE_QUANTILES
) -> np.ndarray:
    """Return spline knots at the given quantiles of the analysis sample's age."""
    knots = np.quantile(np.asarray(age, dtype=float), quantiles)
    if not np.all(np.diff(knots) > 0):
        raise ValueError(
            f"Age quantiles {quantiles} do not give distinct knots: {knots}."
        )
    return knots


def balance_families(
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> dict[str, tuple[str, ...]]:
    """Group balance names by family, in declaration order."""
    families: dict[str, list[str]] = {}
    for balance in balances:
        families.setdefault(balance.family, []).append(balance.name)
    return {family: tuple(names) for family, names in families.items()}


@dataclass
class BalanceModelDesign:
    """The modeling frame, full design, and the facts needed to rebuild rows.

    ``frame`` holds metadata, balances, spline columns, and cohort-by-disease
    indicators, with ``Age`` centered at ``age_center`` years. ``knots`` are on
    the centered scale. ``cohort_disease_cells`` lists the (cohort, disease)
    cells with their own column; it is empty when the term is off.
    """

    frame: pd.DataFrame
    design: pd.DataFrame
    knots: np.ndarray
    age_center: float
    formula_rhs: str = INTERACTION_FORMULA_RHS
    responses: tuple[str, ...] = field(default_factory=tuple)
    cohort_disease_cells: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def cohort_disease_columns(self) -> tuple[str, ...]:
        return tuple(cohort_disease_column(c, d) for c, d in self.cohort_disease_cells)

    def rows(self, profiles: pd.DataFrame) -> np.ndarray:
        """Design rows for covariate profiles given with ``Age`` in years."""
        profiles = profiles.copy()
        profiles["Age"] = profiles["Age"] - self.age_center
        spline = restricted_cubic_spline(profiles["Age"].to_numpy(), self.knots)
        for position, column in enumerate(AGE_SPLINE_COLUMNS):
            profiles[column] = spline[:, position]
        indicators = _cohort_disease_indicators(profiles, self.cohort_disease_cells)
        profiles[list(indicators.columns)] = indicators
        for column in ("DISEASE", "Sex", "Cohort"):
            profiles[column] = pd.Categorical(
                profiles[column], categories=self.frame[column].cat.categories
            )
        (matrix,) = build_design_matrices([self.design.design_info], profiles)
        return np.asarray(matrix, dtype=float)


AGE_SHAPES = ("spline", "quadratic")


def _formula_rhs(
    age_shape: str, sex_modification: bool, cohort_reference: str | None
) -> str:
    core = (
        f"{DISEASE_TERM} * {SEX_TERM} * Age"
        if sex_modification
        else f"{DISEASE_TERM} * Age + {SEX_TERM} * Age"
    )
    shape = " + ".join(AGE_SPLINE_COLUMNS) if age_shape == "spline" else "I(Age ** 2)"
    parts = [core, shape]
    if cohort_reference is not None:
        parts.append(f"C(Cohort, Treatment('{cohort_reference}'))")
    return " + ".join(parts)


def build_balance_model_design(
    frame: pd.DataFrame,
    responses: Sequence[str],
    *,
    age_center: float = 40.0,
    knots: Sequence[float] | None = None,
    cohort_by_disease: bool = True,
    age_shape: str = "spline",
    sex_modification: bool = True,
) -> BalanceModelDesign:
    """Validate the modeling frame and build the interaction design.

    The default is the primary specification. The options exist for
    sensitivity analyses and subsets: a quadratic age term instead of the
    spline, no sex modification of the disease and age terms, and no
    cohort-by-disease shifts. With one cohort the cohort terms are dropped.
    The reference cohort is the UK, or, without it, the largest cohort that
    contains every disease present. Disease levels absent from ``frame`` get
    no columns.

    Parameters
    ----------
    frame : pandas.DataFrame
        One row per participant with ``Age`` (centered at ``age_center``),
        ``Sex`` (F/M), ``DISEASE`` (HC/SC/CD/UC), ``Cohort``, and the
        ``responses`` columns.
    responses : sequence of str
        Response columns (balances or CLR peaks) sharing the design.
    age_center : float, default=40.0
        Age in years that ``Age = 0`` represents.
    knots : sequence of float, optional
        Spline knots on the centered scale; by default the
        ``AGE_SPLINE_QUANTILES`` of the sample's age.
    cohort_by_disease : bool, default=True
        Give each observed non-reference cohort-by-disease cell its own
        disease shift.
    age_shape : {"spline", "quadratic"}, default="spline"
        Shared nonlinear age term.
    sex_modification : bool, default=True
        Let the disease and disease-by-age terms differ by sex.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If levels are unexpected, healthy controls are absent, values are not
        finite, the index repeats, or the design is rank deficient.
    """
    if age_shape not in AGE_SHAPES:
        raise ValueError(f"age_shape must be one of {AGE_SHAPES}.")
    responses = tuple(responses)
    required = ["Age", "Sex", "DISEASE", "Cohort", *responses]
    missing = [column for column in required if column not in frame]
    if missing:
        raise KeyError(f"Balance model frame is missing columns: {missing}")
    if not responses or len(set(responses)) != len(responses):
        raise ValueError("responses must be non-empty and unique.")
    if not frame.index.is_unique:
        raise ValueError("Participants must have a unique index.")
    unexpected = {
        "DISEASE": sorted(set(frame["DISEASE"].astype(str)) - set(_DISEASES)),
        "Sex": sorted(set(frame["Sex"].astype(str)) - set(_SEXES)),
    }
    if any(unexpected.values()):
        raise ValueError(f"Unexpected levels: {unexpected}")
    if _REFERENCE_DISEASE not in set(frame["DISEASE"].astype(str)):
        raise ValueError("Healthy controls, the disease reference, are absent.")
    numeric = frame[["Age", *responses]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Age and response values must be finite.")

    model_frame = frame[required].copy()
    present = set(model_frame["DISEASE"].astype(str))
    model_frame["DISEASE"] = pd.Categorical(
        model_frame["DISEASE"].astype(str),
        categories=[d for d in _DISEASES if d in present],
    )
    model_frame["Sex"] = pd.Categorical(
        model_frame["Sex"].astype(str), categories=_SEXES
    )
    model_frame["Cohort"] = pd.Categorical(model_frame["Cohort"].astype(str))
    knot_values = (
        age_spline_knots(model_frame["Age"])
        if knots is None
        else np.asarray(knots, float)
    )
    spline = restricted_cubic_spline(model_frame["Age"].to_numpy(), knot_values)
    for position, column in enumerate(AGE_SPLINE_COLUMNS):
        model_frame[column] = spline[:, position]

    cohorts = sorted(model_frame["Cohort"].cat.categories)
    cohort_reference = None
    if len(cohorts) > 1:
        # The reference cohort carries every disease's main effect, so it must
        # contain every disease present; otherwise a disease's main effect is
        # the sum of its cohort shifts and the design is singular.
        complete = (
            model_frame.groupby("Cohort", observed=True)["DISEASE"]
            .nunique()
            .eq(len(present))
        )
        candidates = [cohort for cohort in cohorts if complete.get(cohort, False)]
        if not candidates:
            raise ValueError(
                "No cohort contains every disease present, so none can be the reference."
            )
        sizes = model_frame["Cohort"].value_counts()
        cohort_reference = (
            _REFERENCE_COHORT
            if _REFERENCE_COHORT in candidates
            else max(candidates, key=lambda cohort: (sizes[cohort], cohort))
        )
    formula_rhs = _formula_rhs(age_shape, sex_modification, cohort_reference)
    cells: tuple[tuple[str, str], ...] = ()
    if cohort_by_disease and cohort_reference is not None:
        observed = model_frame.groupby(["Cohort", "DISEASE"], observed=True).size()
        cells = tuple(
            (str(cohort), str(disease))
            for (cohort, disease), count in observed.items()
            if count > 0
            and cohort != cohort_reference
            and disease != _REFERENCE_DISEASE
        )
        indicators = _cohort_disease_indicators(model_frame, cells)
        model_frame[list(indicators.columns)] = indicators
        formula_rhs = " + ".join([formula_rhs, *indicators.columns])

    design = dmatrix(formula_rhs, model_frame, return_type="dataframe")
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError("The balance interaction design is rank deficient.")
    return BalanceModelDesign(
        model_frame,
        design,
        knot_values,
        float(age_center),
        formula_rhs=formula_rhs,
        responses=responses,
        cohort_disease_cells=cells,
    )


def fit_balance_models(model: BalanceModelDesign) -> dict[str, Any]:
    """Fit one HC3 OLS model per balance with the shared interaction design."""
    return {
        response: smf.ols(f"{response} ~ {model.formula_rhs}", data=model.frame).fit(
            cov_type="HC3"
        )
        for response in model.responses
    }


def _term_columns(design: pd.DataFrame, terms: Sequence[str]) -> list[int]:
    slices = design.design_info.term_name_slices
    unknown = [term for term in terms if term not in slices]
    if unknown:
        raise KeyError(f"Terms absent from the design: {unknown}")
    return [
        index
        for term in terms
        for index in range(slices[term].start, slices[term].stop)
    ]


def robust_wald_statistic(
    x: np.ndarray, y: np.ndarray, tested: Sequence[int]
) -> tuple[float, int]:
    """HC3 Wald statistic that the ``tested`` coefficients are zero in every response.

    With ``m`` responses sharing the design ``x``, the ``q`` tested
    coefficients of all responses form one ``q * m`` vector. Its HC3 sandwich
    covariance keeps the within-participant covariance between responses, so
    the statistic is invariant to any invertible linear recombination of the
    responses (for example, a rotation of the balances within a family).

    Returns
    -------
    tuple of (float, int)
        The statistic and its degrees of freedom, ``q * m``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    gram_inverse = np.linalg.inv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, gram_inverse, x)
    selector = gram_inverse[list(tested)]  # q x p
    return _wald_from_parts(x, y, gram_inverse, leverage, selector)


def _wald_from_parts(
    x: np.ndarray,
    y: np.ndarray,
    gram_inverse: np.ndarray,
    leverage: np.ndarray,
    selector: np.ndarray,
) -> tuple[float, int]:
    beta = gram_inverse @ x.T @ y
    residuals = (y - x @ beta) / np.clip(1.0 - leverage, np.finfo(float).eps, None)[
        :, None
    ]
    weights = selector @ x.T  # q x n: each tested coefficient is sum_i w_i y_i
    theta = (weights @ y).reshape(-1)  # q*m, row-major (coefficient, response)
    scores = np.einsum("qi,im->iqm", weights, residuals).reshape(len(x), -1)
    covariance = scores.T @ scores
    statistic = float(theta @ np.linalg.solve(covariance, theta))
    return statistic, theta.size


def wild_bootstrap_wald_test(
    x: np.ndarray,
    y: np.ndarray,
    tested: Sequence[int],
    *,
    n_bootstrap: int = 999,
    random_state: int | np.random.Generator = 42,
) -> dict[str, float]:
    """Restricted wild-bootstrap p-value for a robust Wald statistic.

    The null data are the restricted fit (``x`` without the ``tested``
    columns) plus its residuals multiplied by one Rademacher weight per
    participant, shared across responses. The bootstrap p-value is
    ``(1 + #{W* >= W}) / (B + 1)``.

    Returns
    -------
    dict
        ``statistic``, ``df``, ``p_chi2`` (asymptotic), ``p_bootstrap``,
        ``n_bootstrap``.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    tested = sorted(set(tested))
    if not tested or tested[-1] >= x.shape[1]:
        raise ValueError("tested must name at least one existing design column.")
    gram_inverse = np.linalg.inv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, gram_inverse, x)
    selector = gram_inverse[tested]
    statistic, df = _wald_from_parts(x, y, gram_inverse, leverage, selector)

    restricted = np.delete(x, tested, axis=1)
    restricted_beta, *_ = np.linalg.lstsq(restricted, y, rcond=None)
    restricted_fitted = restricted @ restricted_beta
    restricted_residuals = y - restricted_fitted
    rng = np.random.default_rng(random_state)
    exceed = 0
    for _ in range(n_bootstrap):
        signs = rng.choice((-1.0, 1.0), size=len(x))[:, None]
        boot_statistic, _ = _wald_from_parts(
            x,
            restricted_fitted + signs * restricted_residuals,
            gram_inverse,
            leverage,
            selector,
        )
        exceed += boot_statistic >= statistic
    return {
        "statistic": statistic,
        "df": df,
        "p_chi2": float(stats.chi2.sf(statistic, df)),
        "p_bootstrap": (exceed + 1) / (n_bootstrap + 1),
        "n_bootstrap": n_bootstrap,
    }


def jointly_test_term_families(
    model: BalanceModelDesign,
    families: Mapping[str, Sequence[str]],
    *,
    term_families: Mapping[str, Sequence[str]] = TERM_FAMILIES,
    n_bootstrap: int = 999,
    random_state: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Jointly test each term family in each balance family, plus an omnibus row.

    Within a term family, the balance families form one BH
    multiplicity family. The ``all_balances`` row tests every balance at once
    (the combined change across the glycome) and is not part of that
    correction.

    Returns
    -------
    pandas.DataFrame
        One row per term family and balance family with the robust Wald
        statistic, degrees of freedom, asymptotic and bootstrap p-values, and
        ``q_bh`` (BH on the bootstrap p-values).
    """
    unknown = [
        name
        for names in families.values()
        for name in names
        if name not in model.responses
    ]
    if unknown:
        raise KeyError(f"Balances not in the model design: {unknown}")
    x = model.design.to_numpy(dtype=float)
    rows = []
    for offset, (term_family, terms) in enumerate(term_families.items()):
        tested = _term_columns(model.design, terms)
        targets = {**families, "all_balances": model.responses}
        for position, (balance_family, names) in enumerate(targets.items()):
            result = wild_bootstrap_wald_test(
                x,
                model.frame[list(names)].to_numpy(dtype=float),
                tested,
                n_bootstrap=n_bootstrap,
                random_state=random_state + 1000 * offset + position,
            )
            rows.append(
                {
                    "term_family": term_family,
                    "balance_family": balance_family,
                    "balances": ", ".join(names),
                    "n_balances": len(names),
                    **result,
                }
            )
    table = pd.DataFrame(rows)
    table["q_bh"] = np.nan
    for positions in (
        table.loc[table["balance_family"].ne("all_balances")]
        .groupby("term_family", sort=False)
        .groups.values()
    ):
        adjusted, _ = adjust_bh(
            table.loc[positions, "p_bootstrap"].to_numpy(), alpha=alpha
        )
        table.loc[positions, "q_bh"] = adjusted
    return table


def _supported_age_range(
    frame: pd.DataFrame,
    cells: Sequence[tuple[str, str]],
    quantiles: tuple[float, float],
    age_center: float,
) -> tuple[float, float]:
    lows, highs = [], []
    for disease, sex in cells:
        ages = (
            frame.loc[frame["DISEASE"].eq(disease) & frame["Sex"].eq(sex), "Age"]
            + age_center
        )
        if ages.empty:
            raise ValueError(f"No participants with DISEASE={disease}, Sex={sex}.")
        low, high = np.quantile(ages, quantiles)
        lows.append(low)
        highs.append(high)
    return float(max(lows)), float(min(highs))


def _cohort_weights(frame: pd.DataFrame, disease: str, reference: str) -> pd.Series:
    """Weights of the cohorts containing both groups: their share of the two groups' participants."""
    in_groups = frame.loc[frame["DISEASE"].isin([disease, reference])]
    counts = in_groups.groupby(
        [in_groups["Cohort"].astype(str), in_groups["DISEASE"].astype(str)]
    ).size()
    present = counts.unstack(fill_value=0)
    eligible = present.index[
        (present.get(disease, 0) > 0) & (present.get(reference, 0) > 0)
    ]
    if eligible.empty:
        raise ValueError(f"No cohort contains both {disease} and {reference}.")
    sizes = present.loc[eligible].sum(axis=1).astype(float)
    return sizes / sizes.sum()


def _simple_effect_support(
    model: BalanceModelDesign,
    disease: str,
    reference: str,
    quantiles: tuple[float, float],
) -> tuple[float, float]:
    cells = [(d, s) for d in (disease, reference) for s in _SEXES]
    return _supported_age_range(model.frame, cells, quantiles, model.age_center)


def simple_effect_contrasts(
    model: BalanceModelDesign,
    disease: str,
    age: float,
    *,
    reference: str = "HC",
    support_quantiles: tuple[float, float] = (0.05, 0.95),
) -> tuple[dict[str, np.ndarray], tuple[float, float], str]:
    """Coefficient vectors of the four simple disease effects at one age.

    Each vector ``c`` gives one effect as ``c @ beta``: the disease-minus-
    reference difference in women, in men, their equally weighted average
    (``both_sexes``), and the women-minus-men difference. Site-specific
    differences are averaged over the cohorts that contain both groups,
    weighted by their number of participants in those groups.

    Returns
    -------
    tuple
        The vectors by contrast name, the supported age range in years, and
        a label of the cohort weights.

    Raises
    ------
    ValueError
        If ``age`` falls outside the supported range: the overlap of the
        ``support_quantiles`` age ranges of the compared disease-by-sex cells.
    """
    weights = _cohort_weights(model.frame, disease, reference)
    weight_label = ", ".join(
        f"{cohort}={weight:.3f}" for cohort, weight in weights.items()
    )
    low, high = _simple_effect_support(model, disease, reference, support_quantiles)
    if not low <= age <= high:
        raise ValueError(
            f"Ages {[age]} lie outside the supported range {low:.1f}-{high:.1f} "
            f"years for {disease} versus {reference}."
        )
    # Rows in the order (disease F, disease M, reference F, reference M),
    # averaged over cohorts with the declared weights.
    design_rows = sum(
        weight
        * model.rows(
            pd.DataFrame(
                [
                    {"DISEASE": d, "Sex": s, "Age": float(age), "Cohort": cohort}
                    for d in (disease, reference)
                    for s in _SEXES
                ]
            )
        )
        for cohort, weight in weights.items()
    )
    women = design_rows[0] - design_rows[2]
    men = design_rows[1] - design_rows[3]
    vectors = {
        "women": women,
        "men": men,
        "both_sexes": (women + men) / 2,
        "women_minus_men": women - men,
    }
    return vectors, (low, high), weight_label


def simple_disease_effects(
    model: BalanceModelDesign,
    fits: Mapping[str, Any],
    ages: Sequence[float],
    *,
    diseases: Sequence[str] = ("SC", "CD", "UC"),
    reference: str = "HC",
    support_quantiles: tuple[float, float] = (0.05, 0.95),
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Disease-minus-reference balance differences by sex at stated ages.

    For each balance, disease, and age, four HC3 contrasts are reported (see
    :func:`simple_effect_contrasts`). Each contrast is a difference between
    design rows, so it does not depend on how the model is parameterized.
    The cohort weights are recorded in ``cohort_weights``; without
    cohort-by-disease, cohort cancels.

    Raises
    ------
    ValueError
        If an age falls outside the supported range: the overlap of the
        ``support_quantiles`` age ranges of the compared disease-by-sex cells.
    """
    critical = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for disease in diseases:
        low, high = _simple_effect_support(model, disease, reference, support_quantiles)
        outside = [age for age in ages if not low <= age <= high]
        if outside:
            raise ValueError(
                f"Ages {outside} lie outside the supported range {low:.1f}-{high:.1f} "
                f"years for {disease} versus {reference}."
            )
        for age in ages:
            vectors, _, weight_label = simple_effect_contrasts(
                model,
                disease,
                age,
                reference=reference,
                support_quantiles=support_quantiles,
            )
            for contrast, vector in vectors.items():
                for response, fit in fits.items():
                    test = fit.t_test(vector[None, :])
                    estimate = float(np.squeeze(test.effect))
                    se = float(np.squeeze(test.sd))
                    rows.append(
                        {
                            "balance": response,
                            "disease": disease,
                            "reference": reference,
                            "age": float(age),
                            "contrast": contrast,
                            "estimate": estimate,
                            "se": se,
                            "ci_low": estimate - critical * se,
                            "ci_high": estimate + critical * se,
                            "p_value": float(np.squeeze(test.pvalue)),
                            "supported_age_low": low,
                            "supported_age_high": high,
                            "cohort_weights": weight_label,
                        }
                    )
    return pd.DataFrame(rows)


def disease_association_columns(model: BalanceModelDesign, disease: str) -> list[int]:
    """Design columns through which ``disease`` differs from healthy controls.

    These are the disease indicator and every interaction or cohort-specific
    shift that involves it. Together they are zero exactly when the response
    does not depend on this disease at any age, sex, or site.
    """
    level = f"[T.{disease}]"
    columns = [
        position
        for position, name in enumerate(model.design.columns)
        if level in name
        or (name.startswith("cohort_") and name.endswith(f"_x_{disease}"))
    ]
    if not columns:
        raise KeyError(f"Disease {disease!r} has no columns in the design.")
    return columns


def jointly_test_disease_associations(
    model: BalanceModelDesign,
    families: Mapping[str, Sequence[str]],
    *,
    diseases: Sequence[str] = ("SC", "CD", "UC"),
    n_bootstrap: int = 999,
    random_state: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Test, per disease and response family, whether disease relates to the response at all.

    Each test is the robust Wald statistic of every column from
    :func:`disease_association_columns`, jointly over the family's responses,
    with a restricted wild-bootstrap p-value. Within each disease contrast the
    families form one BH multiplicity family.

    Returns
    -------
    pandas.DataFrame
        One row per disease and family: statistic, df, asymptotic and
        bootstrap p-values, and ``q_bh``.
    """
    unknown = [
        name
        for names in families.values()
        for name in names
        if name not in model.responses
    ]
    if unknown:
        raise KeyError(f"Responses not in the model design: {unknown}")
    x = model.design.to_numpy(dtype=float)
    rows = []
    for offset, disease in enumerate(diseases):
        tested = disease_association_columns(model, disease)
        for position, (family, names) in enumerate(families.items()):
            result = wild_bootstrap_wald_test(
                x,
                model.frame[list(names)].to_numpy(dtype=float),
                tested,
                n_bootstrap=n_bootstrap,
                random_state=random_state + 1000 * offset + position,
            )
            rows.append(
                {
                    "disease": disease,
                    "family": family,
                    "n_responses": len(names),
                    **result,
                }
            )
    table = pd.DataFrame(rows)
    table["q_bh"] = np.nan
    for _, positions in table.groupby("disease", sort=False).groups.items():
        adjusted, _ = adjust_bh(
            table.loc[positions, "p_bootstrap"].to_numpy(), alpha=alpha
        )
        table.loc[positions, "q_bh"] = adjusted
    return table


def _sex_averaged_effects(
    frame: pd.DataFrame,
    responses: Sequence[str],
    *,
    diseases: Sequence[str],
    age: float,
    age_center: float,
    alpha: float,
    **specification,
) -> pd.DataFrame:
    """Sex-averaged disease effects at one age, with the HC3 association p-value."""
    model = build_balance_model_design(
        frame, responses, age_center=age_center, **specification
    )
    fits = fit_balance_models(model)
    x = model.design.to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for disease in diseases:
        if disease not in set(model.frame["DISEASE"].astype(str)):
            continue
        try:
            effects = simple_disease_effects(
                model, fits, [age], diseases=(disease,), alpha=alpha
            )
        except ValueError as error:
            rows.extend(
                {"disease": disease, "response": r, "status": str(error)}
                for r in responses
            )
            continue
        effects = effects.loc[effects["contrast"].eq("both_sexes")].set_index("balance")
        tested = disease_association_columns(model, disease)
        for response in responses:
            statistic, df = robust_wald_statistic(
                x, model.frame[response].to_numpy(dtype=float), tested
            )
            rows.append(
                {
                    "disease": disease,
                    "response": response,
                    "estimate": effects.loc[response, "estimate"],
                    "ci_low": effects.loc[response, "ci_low"],
                    "ci_high": effects.loc[response, "ci_high"],
                    "association_p": float(stats.chi2.sf(statistic, df)),
                    "n": len(model.frame),
                    "status": "estimated",
                }
            )
    return pd.DataFrame(rows)


def _same_direction(table: pd.DataFrame, reference_mask: pd.Series) -> np.ndarray:
    reference = table.loc[reference_mask].set_index(["disease", "response"])["estimate"]
    aligned = reference.reindex(
        pd.MultiIndex.from_frame(table[["disease", "response"]])
    ).to_numpy(dtype=float)
    estimate = table["estimate"].to_numpy(dtype=float)
    same = np.sign(estimate) == np.sign(aligned)
    return np.where(np.isnan(estimate) | np.isnan(aligned), np.nan, same)


def disease_effect_stability(
    frame: pd.DataFrame,
    responses: Sequence[str],
    *,
    diseases: Sequence[str] = ("SC", "CD", "UC"),
    age: float = 45.0,
    age_center: float = 40.0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Sex-averaged disease effects at ``age``: pooled, within each cohort, and leaving each out.

    Every fit uses the primary specification; cohort terms drop out within a
    single cohort. A subset whose age support excludes ``age`` is reported
    with its reason instead of an estimate; a disease absent from a subset is
    omitted. ``same_direction`` compares each sign with the pooled one.
    P-values are asymptotic HC3 Wald p-values: this is a stability check, not
    the primary test.
    """
    subsets = {("pooled", "all"): frame}
    for cohort in sorted(frame["Cohort"].astype(str).unique()):
        subsets[("within_cohort", cohort)] = frame.loc[
            frame["Cohort"].astype(str).eq(cohort)
        ]
        subsets[("leave_one_out", cohort)] = frame.loc[
            frame["Cohort"].astype(str).ne(cohort)
        ]
    tables = []
    for (analysis, cohort), subset in subsets.items():
        effects = _sex_averaged_effects(
            subset,
            responses,
            diseases=diseases,
            age=age,
            age_center=age_center,
            alpha=alpha,
        )
        tables.append(effects.assign(analysis=analysis, cohort=cohort))
    table = pd.concat(tables, ignore_index=True)
    table["same_direction"] = _same_direction(table, table["analysis"].eq("pooled"))
    return table[
        [
            "analysis",
            "cohort",
            "disease",
            "response",
            "estimate",
            "ci_low",
            "ci_high",
            "association_p",
            "same_direction",
            "n",
            "status",
        ]
    ]


SPECIFICATIONS: Mapping[str, Mapping[str, object]] = {
    "primary": {},
    "quadratic_age": {"age_shape": "quadratic"},
    "no_cohort_by_disease": {"cohort_by_disease": False},
    "no_sex_modification": {"sex_modification": False},
}
"""Model variants for the sensitivity analysis, each changing one choice."""


def specification_sensitivity(
    frame: pd.DataFrame,
    responses: Sequence[str],
    *,
    specifications: Mapping[str, Mapping[str, object]] = SPECIFICATIONS,
    diseases: Sequence[str] = ("SC", "CD", "UC"),
    age: float = 45.0,
    age_center: float = 40.0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Sex-averaged disease effects at ``age`` under each model specification.

    ``same_direction`` compares each sign with the primary specification.
    P-values are asymptotic HC3 Wald p-values.
    """
    if "primary" not in specifications:
        raise ValueError("specifications must include 'primary'.")
    tables = [
        _sex_averaged_effects(
            frame,
            responses,
            diseases=diseases,
            age=age,
            age_center=age_center,
            alpha=alpha,
            **options,
        ).assign(specification=name)
        for name, options in specifications.items()
    ]
    table = pd.concat(tables, ignore_index=True)
    table["same_direction"] = _same_direction(
        table, table["specification"].eq("primary")
    )
    return table[
        [
            "specification",
            "disease",
            "response",
            "estimate",
            "ci_low",
            "ci_high",
            "association_p",
            "same_direction",
        ]
    ]


def representation_concordance(
    tests: Mapping[str, pd.DataFrame],
    effects: Mapping[str, pd.DataFrame],
    families: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    age: float,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compare two representations of the same traits, family by family.

    Parameters
    ----------
    tests, effects : mapping
        Representation name -> output of :func:`jointly_test_disease_associations`
        and of :func:`simple_disease_effects`. Exactly two representations.
    families : mapping
        Representation name -> family -> response names, with the same family
        names and the responses of each family in matching order.
    age : float
        Age of the sex-averaged effects compared for direction.

    Returns
    -------
    pandas.DataFrame
        One row per disease and family: each representation's ``q_bh`` and
        discovery, ``discovery_agrees``, and ``direction_agrees`` (every
        response pair's sex-averaged effect at ``age`` has the same sign).
    """
    names = list(tests)
    if len(names) != 2 or set(names) != set(effects) or set(names) != set(families):
        raise ValueError("Give exactly two representations, the same in every mapping.")
    first, second = names
    if list(families[first]) != list(families[second]):
        raise ValueError(
            "Both representations must have the same families in the same order."
        )
    rows = []
    for disease in tests[first]["disease"].unique():
        for family in families[first]:
            row = {"disease": disease, "family": family}
            for name in names:
                q = (
                    tests[name]
                    .set_index(["disease", "family"])
                    .loc[(disease, family), "q_bh"]
                )
                row[f"q_{name}"] = float(q)
                row[f"discovery_{name}"] = bool(q < alpha)
            signs = []
            for name in names:
                frame = effects[name]
                selected = frame.loc[
                    frame["contrast"].eq("both_sexes")
                    & frame["disease"].eq(disease)
                    & frame["age"].eq(age)
                ].set_index("balance")["estimate"]
                signs.append(
                    np.sign(
                        selected.reindex(list(families[name][family])).to_numpy(
                            dtype=float
                        )
                    )
                )
            row["discovery_agrees"] = (
                row[f"discovery_{first}"] == row[f"discovery_{second}"]
            )
            row["direction_agrees"] = bool(np.all(signs[0] == signs[1]))
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_claims(
    tests: pd.DataFrame,
    families: Mapping[str, Sequence[str]],
    *,
    reset_failures: Sequence[str],
    stability: pd.DataFrame,
    sensitivity: pd.DataFrame,
    concordance: pd.DataFrame | None = None,
    heterogeneity: pd.DataFrame | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """One row per disease and family: the evidence behind each association claim.

    A claim is ``robust`` when the family is a discovery (``q_bh < alpha``),
    every response fits the model (no RESET failure), every within-cohort and
    leave-one-out fit agrees in direction with the pooled fit, and no model
    specification changes the direction. A discovery failing a robustness
    check is ``discovery, not robust``, with the failed checks listed. A
    family with a RESET failure is ``descriptive only`` whatever its q-value.
    A matched trait whose strata respond differently to disease
    (``heterogeneity`` q below ``alpha``) is ``heterogeneous across strata``:
    its pooled balance averages opposite stratum effects, so neither a
    discovery nor "no association" describes it.

    Parameters
    ----------
    tests : pandas.DataFrame
        Output of :func:`jointly_test_disease_associations`.
    families : mapping
        Family -> response names, as tested.
    reset_failures : sequence of str
        Responses failing RESET.
    stability, sensitivity : pandas.DataFrame
        Outputs of :func:`disease_effect_stability` and
        :func:`specification_sensitivity`.
    concordance : pandas.DataFrame, optional
        Output of :func:`representation_concordance`; adds
        ``summed_logratio_agrees``, whether the conventional trait, as a summed
        log-ratio, reaches the same conclusion.
    heterogeneity : pandas.DataFrame, optional
        :func:`jointly_test_disease_associations` on each matched trait's
        between-stratum contrasts, with the trait's family as ``family``.
        Families without a row (single-node traits) are not assessed.
    """
    failing = set(reset_failures)
    cohort_fits = stability.loc[
        stability["analysis"].ne("pooled") & stability["status"].eq("estimated")
    ]
    rows = []
    for disease, family, q in tests[["disease", "family", "q_bh"]].itertuples(
        index=False
    ):
        responses = list(families[family])
        in_family = cohort_fits["disease"].eq(disease) & cohort_fits["response"].isin(
            responses
        )
        agreement = cohort_fits.loc[in_family, "same_direction"].astype(float)
        spec = sensitivity.loc[
            sensitivity["disease"].eq(disease) & sensitivity["response"].isin(responses)
        ]
        checks = {
            "model_fits": not failing.intersection(responses),
            "cohorts_agree": bool(len(agreement)) and bool((agreement == 1.0).all()),
            "specifications_agree": bool(spec["same_direction"].astype(bool).all()),
        }
        discovery = bool(q < alpha)
        strata_q = np.nan
        if heterogeneity is not None:
            match = heterogeneity.loc[
                heterogeneity["disease"].eq(disease)
                & heterogeneity["family"].eq(family)
            ]
            if len(match):
                strata_q = float(match["q_bh"].iloc[0])
        strata_agree = np.nan if np.isnan(strata_q) else bool(strata_q >= alpha)
        if not checks["model_fits"]:
            status = "descriptive only"
        elif strata_agree is False:
            status = "heterogeneous across strata"
        elif not discovery:
            status = "no association"
        elif all(checks.values()):
            status = "robust"
        else:
            status = "discovery, not robust"
        row = {
            "disease": disease,
            "family": family,
            "q_bh": float(q),
            **checks,
            "cohort_agreement": float(agreement.mean()) if len(agreement) else np.nan,
            "strata_q": strata_q,
            "strata_agree": strata_agree,
            "failed_checks": ", ".join(
                name for name, passed in checks.items() if not passed
            ),
            "status": status,
        }
        if concordance is not None:
            match = concordance.loc[
                concordance["disease"].eq(disease) & concordance["family"].eq(family)
            ]
            row["summed_logratio_agrees"] = (
                bool(
                    match["discovery_agrees"].iloc[0]
                    and match["direction_agrees"].iloc[0]
                )
                if len(match)
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def assess_balance_model_assumptions(
    model: BalanceModelDesign,
    fits: Mapping[str, Any],
    *,
    n_bootstrap: int = 999,
    random_state: int = 42,
) -> dict[str, pd.DataFrame | float]:
    """Collect the assumption checks for the interaction models.

    Returns
    -------
    dict
        ``ols``: functional form (RESET), influence (Cook's distance), and
        residual shape per balance, from :func:`check_ols_diagnostics`;
        ``variance``: Breusch-Pagan and residual-SD ratios by disease-by-sex
        and cohort; ``collinearity``: generalized VIF per term (the design is
        shared, so one table); ``condition_number``: column-equilibrated;
        ``age_support``: age range per disease-by-sex cell, in years;
        ``cohort_heterogeneity``: per balance, the wild-bootstrap joint test
        that every cohort-by-disease shift is zero (empty when the term is
        off). A small p-value means the disease effect differs between sites.
    """
    groups = pd.DataFrame(
        {
            "disease_sex": model.frame["DISEASE"].astype(str)
            + "_"
            + model.frame["Sex"].astype(str),
            "cohort": model.frame["Cohort"].astype(str),
        },
        index=model.frame.index,
    )
    collinearity, condition_number = check_term_collinearity(next(iter(fits.values())))
    age_years = model.frame["Age"] + model.age_center
    age_support = (
        age_years.groupby([model.frame["DISEASE"], model.frame["Sex"]], observed=True)
        .describe(percentiles=[0.05, 0.5, 0.95])[
            ["count", "min", "5%", "50%", "95%", "max"]
        ]
        .reset_index()
    )
    heterogeneity = []
    if model.cohort_disease_cells:
        x = model.design.to_numpy(dtype=float)
        tested = [
            model.design.columns.get_loc(column)
            for column in model.cohort_disease_columns
        ]
        for position, response in enumerate(model.responses):
            result = wild_bootstrap_wald_test(
                x,
                model.frame[response].to_numpy(dtype=float),
                tested,
                n_bootstrap=n_bootstrap,
                random_state=random_state + position,
            )
            heterogeneity.append({"balance": response, **result})
    return {
        "ols": check_ols_diagnostics(fits, verbose=False),
        "variance": check_residual_variance(fits, groups),
        "collinearity": collinearity,
        "condition_number": condition_number,
        "age_support": age_support,
        "cohort_heterogeneity": pd.DataFrame(heterogeneity),
    }
