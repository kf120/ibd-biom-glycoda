"""Search for predictive glycan balances without the glycan annotation.

The seven trait balances were defined from the glycan annotation before any result
was seen. This module asks whether a search that is never told the annotation
arrives at the same contrasts. It follows the greedy balance selection of
selbal (Rivera-Pinto et al., 2018, mSystems 3:e00053-18) with the sparsity
rule and stage-wise ensemble of CoDaCoRe (Gordon-Rodriguez et al., 2022,
Bioinformatics 38:157-163). With 24 peaks the search is exhaustive at its
first step, so CoDaCoRe's continuous relaxation is unnecessary.

A balance is a log-ratio of the geometric means of two disjoint peak groups,
scored by an unpenalized logistic model that always contains the covariates
(age and sex), so a balance is chosen only for what it adds to them:

1. The first step tries every pair of peaks.
2. Each later step adds the one peak, to the numerator or the denominator,
   that most lowers the training log loss, until every peak is used.
3. The path length is chosen by stratified K-fold cross-validation, with the
   path rebuilt inside each fold, as the sparsest length whose mean
   validation log loss is within one standard error of the best (CoDaCoRe's
   default rule). Length 0, no balance, is always a candidate.
4. Later balances are searched with the earlier ones held in the model. The
   search stops when cross-validation prefers adding no balance.

Each balance is oriented so that its coefficient in the final model is
positive: a higher value, meaning relatively more numerator glycans, raises
the predicted risk.

Greedy selection among correlated peaks is unstable, so
:func:`stability_search` repeats the search on complementary pairs of disjoint
half-samples (Shah and Samworth, 2013) and reports how often each peak is
selected, how closely independent halves agree as balance directions, and a
consensus balance of the consistently selected peaks.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold, train_test_split

from ibd_biom_glycoda.data.glycan_traits import (
    PEAK_ANNOTATIONS,
    TRAIT_BALANCES,
    TraitBalance,
)

__all__ = [
    "BalanceModel",
    "BalanceSearch",
    "LocoBalanceSearch",
    "StabilitySearch",
    "annotation_contrast",
    "fit_balance_model",
    "group_selection",
    "loco_balance_search",
    "search_balances",
    "stability_search",
]

LEARNED_FAMILY = "learned"
_INTERCEPT = "intercept"
_EPS = 1e-12


@dataclass(frozen=True)
class _Inputs:
    """Validated inputs aligned to the compositions' participant order."""

    logs: np.ndarray
    outcome: np.ndarray
    covariates: np.ndarray
    columns: list[str]
    covariate_names: list[str]
    index: pd.Index


def _validate_inputs(
    compositions: pd.DataFrame, outcome: pd.Series, covariates: pd.DataFrame
) -> _Inputs:
    index = compositions.index
    if index.has_duplicates:
        raise ValueError("Participant identifiers repeat in the compositions.")
    for name, frame in (("outcome", outcome), ("covariates", covariates)):
        if frame.index.has_duplicates or not frame.index.sort_values().equals(
            index.sort_values()
        ):
            raise ValueError(
                f"The {name} must cover exactly the participants of the compositions."
            )
    values = compositions.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Compositions must be finite and strictly positive.")
    y = outcome.reindex(index).to_numpy(dtype=float)
    if not np.isin(y, (0.0, 1.0)).all() or len(np.unique(y)) < 2:
        raise ValueError("The outcome must be coded 0/1 and contain both classes.")
    z = covariates.reindex(index).to_numpy(dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("Covariates must be finite.")
    return _Inputs(
        np.log(values),
        y,
        z,
        list(compositions.columns),
        list(covariates.columns),
        index,
    )


def _fit_logistic(
    design: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-9
) -> np.ndarray:
    """Unpenalized logistic regression by Newton-Raphson; ``design`` includes the intercept."""
    beta = np.zeros(design.shape[1])
    for _ in range(max_iter):
        p = expit(design @ beta)
        hessian = (design * (p * (1 - p))[:, None]).T @ design
        # A later balance's candidate can equal a balance already in the
        # model. The minimum-norm step keeps the fit (and its loss) that of
        # the model without the duplicate instead of diverging.
        step = np.linalg.lstsq(hessian, design.T @ (y - p), rcond=None)[0]
        beta += step
        if np.max(np.abs(step)) < tol:
            return beta
    raise RuntimeError("Logistic fit did not converge; the classes may be separable.")


def _log_loss(design: np.ndarray, beta: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(expit(design @ beta), _EPS, 1 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _balance_values(
    logs: np.ndarray, numerator: Sequence[int], denominator: Sequence[int]
) -> np.ndarray:
    """Isometric log-ratio balance in natural-log units."""
    r, s = len(numerator), len(denominator)
    contrast = logs[:, list(numerator)].mean(axis=1) - logs[:, list(denominator)].mean(
        axis=1
    )
    return np.sqrt(r * s / (r + s)) * contrast


def _training_loss(base: np.ndarray, feature: np.ndarray, y: np.ndarray) -> float:
    design = np.column_stack([base, feature])
    return _log_loss(design, _fit_logistic(design, y), y)


def _greedy_path(
    logs: np.ndarray, y: np.ndarray, base: np.ndarray, max_parts: int
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Best balance of each size from 2 to ``max_parts`` parts, built greedily on training data."""
    n_parts = logs.shape[1]
    pairs = list(combinations(range(n_parts), 2))
    losses = [_training_loss(base, logs[:, i] - logs[:, j], y) for i, j in pairs]
    i, j = pairs[int(np.argmin(losses))]
    numerator: tuple[int, ...] = (i,)
    denominator: tuple[int, ...] = (j,)
    path = [(numerator, denominator)]
    while len(numerator) + len(denominator) < max_parts:
        unused = [
            k for k in range(n_parts) if k not in numerator and k not in denominator
        ]
        candidates = [((*numerator, k), denominator) for k in unused] + [
            (numerator, (*denominator, k)) for k in unused
        ]
        losses = [
            _training_loss(base, _balance_values(logs, num, den), y)
            for num, den in candidates
        ]
        numerator, denominator = candidates[int(np.argmin(losses))]
        path.append((numerator, denominator))
    return path


def _select_size(
    logs: np.ndarray,
    y: np.ndarray,
    base: np.ndarray,
    strata: np.ndarray,
    max_parts: int,
    n_folds: int,
    seed: int,
) -> tuple[int, pd.DataFrame]:
    """Choose the path length by K-fold CV with the one-standard-error rule.

    Returns the selected size (0 means no balance) and the CV curve.
    """
    sizes = [0, *range(2, max_parts + 1)]
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
        logs, strata
    )
    curve = np.empty((n_folds, len(sizes)))
    for f, (train, valid) in enumerate(folds):
        beta = _fit_logistic(base[train], y[train])
        curve[f, 0] = _log_loss(base[valid], beta, y[valid])
        path = _greedy_path(logs[train], y[train], base[train], max_parts)
        for position, (num, den) in enumerate(path, start=1):
            design = np.column_stack([base, _balance_values(logs, num, den)])
            beta = _fit_logistic(design[train], y[train])
            curve[f, position] = _log_loss(design[valid], beta, y[valid])
    mean = curve.mean(axis=0)
    se = curve.std(axis=0, ddof=1) / np.sqrt(n_folds)
    best = int(np.argmin(mean))
    selected = sizes[int(np.flatnonzero(mean <= mean[best] + se[best])[0])]
    table = pd.DataFrame({"size": sizes, "mean_log_loss": mean, "se": se})
    table["selected"] = table["size"].eq(selected)
    return selected, table


def _peak_label(column: str) -> str:
    by_column = {s.column: s for s in PEAK_ANNOTATIONS}
    annotation = by_column.get(column)
    if annotation is None:
        return column
    return (
        f"{annotation.peak} ({annotation.oxford})"
        if annotation.oxford
        else annotation.peak
    )


def _as_balance(
    name: str, numerator: Sequence[str], denominator: Sequence[str]
) -> TraitBalance:
    label = (
        " + ".join(map(_peak_label, numerator))
        + " / "
        + " + ".join(map(_peak_label, denominator))
    )
    return TraitBalance(
        name,
        LEARNED_FAMILY,
        label,
        f"Learned balance: {label}",
        ((tuple(numerator), tuple(denominator)),),
    )


@dataclass(frozen=True)
class BalanceModel:
    """A logistic model of the outcome on covariates and fixed balances.

    Covariates are standardized with the training mean and SD, which only
    reparameterizes the unpenalized fit. Coefficients are per training SD for
    covariates and per natural-log balance unit for balances.
    """

    balances: tuple[TraitBalance, ...]
    covariate_names: tuple[str, ...]
    covariate_mean: np.ndarray
    covariate_scale: np.ndarray
    coefficients: pd.Series

    def _design(
        self, compositions: pd.DataFrame, covariates: pd.DataFrame
    ) -> np.ndarray:
        if not covariates.index.sort_values().equals(compositions.index.sort_values()):
            raise ValueError(
                "The covariates must cover exactly the participants of the compositions."
            )
        z = covariates.reindex(compositions.index)[list(self.covariate_names)].to_numpy(
            dtype=float
        )
        columns = [
            np.ones(len(compositions)),
            *((z - self.covariate_mean) / self.covariate_scale).T,
        ]
        columns += [
            balance.balance(compositions).to_numpy() for balance in self.balances
        ]
        return np.column_stack(columns)

    def linear_predictor(
        self, compositions: pd.DataFrame, covariates: pd.DataFrame
    ) -> pd.Series:
        """Log-odds for each participant of ``compositions`` (peak percentages)."""
        return pd.Series(
            self._design(compositions, covariates) @ self.coefficients.to_numpy(),
            index=compositions.index,
            name="linear_predictor",
        )

    def predict_proba(
        self, compositions: pd.DataFrame, covariates: pd.DataFrame
    ) -> pd.Series:
        """Predicted probability of the case class for each participant."""
        return expit(self.linear_predictor(compositions, covariates)).rename(
            "predicted_probability"
        )


def _fit_model(inputs: _Inputs, balances: Sequence[TraitBalance]) -> BalanceModel:
    mean = inputs.covariates.mean(axis=0)
    scale = inputs.covariates.std(axis=0, ddof=1)
    if (scale <= 0).any():
        raise ValueError("Every covariate must vary in the training data.")
    compositions = pd.DataFrame(
        np.exp(inputs.logs), index=inputs.index, columns=inputs.columns
    )
    design = np.column_stack(
        [np.ones(len(inputs.index)), (inputs.covariates - mean) / scale]
        + [balance.balance(compositions).to_numpy() for balance in balances]
    )
    beta = _fit_logistic(design, inputs.outcome)
    names = [
        _INTERCEPT,
        *inputs.covariate_names,
        *(balance.name for balance in balances),
    ]
    return BalanceModel(
        tuple(balances),
        tuple(inputs.covariate_names),
        mean,
        scale,
        pd.Series(beta, index=names),
    )


def fit_balance_model(
    compositions: pd.DataFrame,
    outcome: pd.Series,
    covariates: pd.DataFrame,
    balances: Sequence[TraitBalance] = (),
) -> BalanceModel:
    """Fit the outcome on covariates and the given balances, unpenalized.

    Parameters
    ----------
    compositions
        Strictly positive glycan peak abundances, one row per participant.
    outcome
        0 (control) / 1 (case), indexed by the same participants.
    covariates
        Numeric covariates (for example age and a male indicator), indexed by
        the same participants.
    balances
        Balances to include; none gives the covariate-only model.

    Raises
    ------
    ValueError
        If the participants differ between inputs, the compositions are not
        strictly positive, or the outcome lacks a class.
    """
    return _fit_model(_validate_inputs(compositions, outcome, covariates), balances)


@dataclass(frozen=True)
class BalanceSearch:
    """Result of one search: the final model and the CV curve for each rank.

    ``cv_curves`` has one row per rank and candidate size; rank ``k`` is the
    search for the ``k``-th balance given the earlier ones. The last rank's
    selected size is 0 unless the search stopped at ``max_balances``.
    """

    model: BalanceModel
    cv_curves: pd.DataFrame

    @property
    def balances(self) -> tuple[TraitBalance, ...]:
        return self.model.balances


def search_balances(
    compositions: pd.DataFrame,
    outcome: pd.Series,
    covariates: pd.DataFrame,
    strata: pd.Series | None = None,
    *,
    max_balances: int = 3,
    max_parts: int | None = None,
    n_folds: int = 5,
    seed: int = 0,
) -> BalanceSearch:
    """Greedy, cross-validated search for predictive balances.

    Parameters
    ----------
    compositions, outcome, covariates
        As in :func:`fit_balance_model`; every fit uses only these
        participants.
    strata
        Labels for the stratified inner folds, indexed by participant;
        defaults to the outcome.
    max_balances
        Most balances to learn.
    max_parts
        Most peaks in one balance; defaults to all peaks.
    n_folds
        Inner cross-validation folds for choosing each balance's size.
    seed
        Seed for the inner fold assignment, the only random step.

    Raises
    ------
    ValueError
        If the inputs are invalid, ``strata`` does not cover the participants,
        or ``max_parts`` is outside 2 to the number of peaks.
    """
    inputs = _validate_inputs(compositions, outcome, covariates)
    n_peaks = len(inputs.columns)
    max_parts = n_peaks if max_parts is None else max_parts
    if not 2 <= max_parts <= n_peaks:
        raise ValueError(f"max_parts must lie in [2, {n_peaks}], got {max_parts}.")
    if max_balances < 1:
        raise ValueError(f"max_balances must be at least 1, got {max_balances}.")
    if strata is None:
        labels = inputs.outcome
    else:
        if strata.index.has_duplicates or not strata.index.sort_values().equals(
            inputs.index.sort_values()
        ):
            raise ValueError(
                "The strata must cover exactly the participants of the compositions."
            )
        labels = strata.reindex(inputs.index).astype(str).to_numpy()

    # The covariates are standardized once on all search participants. The
    # fits are unpenalized, so this affine change does not alter any fold's
    # predictions and carries no information between folds.
    scale = inputs.covariates.std(axis=0, ddof=1)
    if (scale <= 0).any():
        raise ValueError("Every covariate must vary in the training data.")
    base = np.column_stack(
        [
            np.ones(len(inputs.index)),
            (inputs.covariates - inputs.covariates.mean(axis=0)) / scale,
        ]
    )

    balances: list[TraitBalance] = []
    curves = []
    for rank in range(1, max_balances + 1):
        size, curve = _select_size(
            inputs.logs, inputs.outcome, base, labels, max_parts, n_folds, seed
        )
        curves.append(curve.assign(rank=rank))
        if size == 0:
            break
        numerator, denominator = _greedy_path(
            inputs.logs, inputs.outcome, base, max_parts
        )[size - 2]
        balances.append(
            _as_balance(
                f"learned_{rank}",
                [inputs.columns[k] for k in numerator],
                [inputs.columns[k] for k in denominator],
            )
        )
        base = np.column_stack(
            [base, _balance_values(inputs.logs, numerator, denominator)]
        )

    model = _fit_model(inputs, balances)
    oriented = []
    for balance in balances:
        if model.coefficients[balance.name] < 0:
            ((top, bottom),) = balance.nodes
            balance = _as_balance(balance.name, bottom, top)
        oriented.append(balance)
    model = _fit_model(inputs, oriented)
    cv_curves = pd.concat(curves, ignore_index=True)[
        ["rank", "size", "mean_log_loss", "se", "selected"]
    ]
    return BalanceSearch(model, cv_curves)


_ATTRIBUTES = ("galactoses", "sialic_acids", "core_fucose", "bisecting")


def annotation_contrast(balance: TraitBalance) -> dict[str, float | int]:
    """Mean annotated attribute of the numerator minus that of the denominator.

    Means are over complex glycans only; a side with none gives NaN. A pure
    galactosylation contrast oriented toward G0 has a negative
    ``galactoses`` difference and differences near 0 for the rest. Peaks that
    are not complex (M5 and the unannotated GP20) are counted per side.
    """
    by_column = {s.column: s for s in PEAK_ANNOTATIONS}
    sides = {
        "numerator": balance.numerator_peaks,
        "denominator": balance.denominator_peaks,
    }
    summary: dict[str, float | int] = {}
    means = {}
    for side, peaks in sides.items():
        annotations = [by_column[peak] for peak in peaks]
        complex_ = [a for a in annotations if a.kind == "complex"]
        summary[f"{side}_noncomplex"] = len(annotations) - len(complex_)
        means[side] = {
            attribute: float(np.mean([float(getattr(s, attribute)) for s in complex_]))
            if complex_
            else np.nan
            for attribute in _ATTRIBUTES
        }
    for attribute in _ATTRIBUTES:
        summary[attribute] = (
            means["numerator"][attribute] - means["denominator"][attribute]
        )
    return summary


def _complementary_halves(
    index: pd.Index, strata: pd.Series, seed: int
) -> tuple[pd.Index, pd.Index]:
    """Split ``index`` into two disjoint halves, balanced within each stratum."""
    first, second = train_test_split(
        index, train_size=0.5, stratify=strata.loc[index], random_state=seed
    )
    return pd.Index(first), pd.Index(second)


def _balance_rows(
    search: BalanceSearch, columns: list[str], keys: Mapping
) -> tuple[list[dict], list[dict], list[dict]]:
    """Summary, peak, and trait-similarity rows for every balance of one search."""
    trait_vectors = {trait.name: trait.vector(columns) for trait in TRAIT_BALANCES}
    balance_rows, peak_rows, similarity_rows = [], [], []
    for rank, balance in enumerate(search.balances, start=1):
        cosines = {
            name: float(balance.vector(columns) @ vector)
            for name, vector in trait_vectors.items()
        }
        closest = max(cosines, key=lambda name: abs(cosines[name]))
        balance_rows.append(
            {
                **keys,
                "rank": rank,
                "label": balance.label,
                "n_numerator": len(balance.numerator_peaks),
                "n_denominator": len(balance.denominator_peaks),
                "coefficient": float(search.model.coefficients[balance.name]),
                **annotation_contrast(balance),
                "closest_trait": closest,
                "closest_cosine": cosines[closest],
            }
        )
        for side, peaks in (
            ("numerator", balance.numerator_peaks),
            ("denominator", balance.denominator_peaks),
        ):
            peak_rows += [
                {**keys, "rank": rank, "peak": peak, "side": side} for peak in peaks
            ]
        similarity_rows += [
            {**keys, "rank": rank, "trait": name, "cosine": c}
            for name, c in cosines.items()
        ]
    return balance_rows, peak_rows, similarity_rows


@dataclass(frozen=True)
class StabilitySearch:
    """A balance search on one dataset and its complementary-pairs replicates.

    Resample 0 is the search on every participant. Pair ``b`` splits the
    participants into two disjoint, stratum-balanced halves (resamples
    ``2b - 1`` and ``2b``), each searched independently, following
    complementary-pairs stability selection (Shah and Samworth, 2013, JRSS-B
    75:55-80). Selection probabilities, agreement, and the consensus use the
    first balance of each search only.

    Attributes
    ----------
    full
        The search on every participant.
    balances, peaks, similarity, cv_curves
        Per-search frames keyed by ``resample``, ``pair`` (0 for the full
        search), and ``half``; see :class:`LocoBalanceSearch`.
    selection
        One row per peak: the share of half-samples whose first balance puts
        it in the numerator (``p_numerator``) or the denominator
        (``p_denominator``). A half-sample that selects no balance counts as
        selecting neither.
    agreement
        One row per pair: the cosine between the two halves' first balances
        (``between_halves``, from disjoint participants) and each half's
        cosine with the full search's first balance. NaN where a search
        selected no balance.
    consensus
        The balance of every peak selected on the same side in at least
        ``threshold`` of half-samples, or None if either side is empty.
    threshold
        The consensus threshold.
    """

    full: BalanceSearch
    balances: pd.DataFrame
    peaks: pd.DataFrame
    similarity: pd.DataFrame
    cv_curves: pd.DataFrame
    selection: pd.DataFrame
    agreement: pd.DataFrame
    consensus: TraitBalance | None
    threshold: float


def _first_direction(
    peaks: pd.DataFrame, resample: int, columns: list[str]
) -> np.ndarray | None:
    rows = peaks.loc[peaks["resample"].eq(resample) & peaks["rank"].eq(1)]
    if rows.empty:
        return None
    numerator = rows.loc[rows["side"].eq("numerator"), "peak"].tolist()
    denominator = rows.loc[rows["side"].eq("denominator"), "peak"].tolist()
    return _as_balance("direction", numerator, denominator).vector(columns)


def _cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    return np.nan if a is None or b is None else float(a @ b)


def stability_search(
    compositions: pd.DataFrame,
    outcome: pd.Series,
    covariates: pd.DataFrame,
    strata: pd.Series | None = None,
    *,
    n_pairs: int = 25,
    threshold: float = 0.7,
    max_balances: int = 3,
    max_parts: int | None = None,
    n_folds: int = 5,
    seed: int = 0,
    n_jobs: int = 1,
) -> StabilitySearch:
    """Search all participants and ``n_pairs`` complementary pairs of halves.

    Parameters
    ----------
    compositions, outcome, covariates
        As in :func:`fit_balance_model`. The compositions must hold the
        annotated glycan peak columns, since every balance is read
        by annotation against the expert traits.
    strata
        Labels balancing the halves and the inner folds; defaults to the
        outcome.
    n_pairs
        Number of complementary pairs, so ``2 * n_pairs`` half-sample searches.
    threshold
        Selection probability a peak needs, on one side, to enter the
        consensus balance; above 0.5 so the two sides cannot share a peak.
    max_balances, max_parts, n_folds, seed
        Passed to :func:`search_balances`; pair ``b`` is split with seed
        ``seed + b``.
    n_jobs
        Parallel searches.

    Raises
    ------
    ValueError
        If the inputs are invalid, ``n_pairs`` is below 1, or ``threshold``
        is not in (0.5, 1].
    KeyError
        If a peak of an expert trait is not among the composition columns.
    """
    inputs = _validate_inputs(compositions, outcome, covariates)
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be at least 1, got {n_pairs}.")
    if not 0.5 < threshold <= 1:
        raise ValueError(f"threshold must lie in (0.5, 1], got {threshold}.")
    outcome = outcome.reindex(inputs.index)
    covariates = covariates.reindex(inputs.index)
    if strata is None:
        strata = outcome.astype(str)
    elif strata.index.has_duplicates or not strata.index.sort_values().equals(
        inputs.index.sort_values()
    ):
        raise ValueError(
            "The strata must cover exactly the participants of the compositions."
        )
    strata = strata.reindex(inputs.index).astype(str)
    search_kwargs = {
        "max_balances": max_balances,
        "max_parts": max_parts,
        "n_folds": n_folds,
        "seed": seed,
    }

    jobs = [(0, 0, 0, inputs.index)]
    for pair in range(1, n_pairs + 1):
        halves = _complementary_halves(inputs.index, strata, seed + pair)
        jobs += [
            (2 * pair - 2 + half, pair, half, rows)
            for half, rows in enumerate(halves, start=1)
        ]
    searches = Parallel(n_jobs=n_jobs)(
        delayed(search_balances)(
            compositions.loc[rows],
            outcome.loc[rows],
            covariates.loc[rows],
            strata.loc[rows],
            **search_kwargs,
        )
        for _, _, _, rows in jobs
    )

    columns = list(inputs.columns)
    balance_rows, peak_rows, similarity_rows, curves = [], [], [], []
    for (resample, pair, half, _), search in zip(jobs, searches, strict=True):
        keys = {"resample": resample, "pair": pair, "half": half}
        rows = _balance_rows(search, columns, keys)
        balance_rows += rows[0]
        peak_rows += rows[1]
        similarity_rows += rows[2]
        curves.append(search.cv_curves.assign(**keys))
    peaks = pd.DataFrame(
        peak_rows, columns=["resample", "pair", "half", "rank", "peak", "side"]
    )

    half_sample_peaks = peaks.loc[peaks["pair"].gt(0) & peaks["rank"].eq(1)]
    counts = (
        half_sample_peaks.groupby(["peak", "side"])
        .size()
        .unstack("side")
        .reindex(index=columns, columns=["numerator", "denominator"])
        .fillna(0)
    )
    selection = pd.DataFrame(
        {
            "peak": columns,
            "p_numerator": counts["numerator"].to_numpy() / (2 * n_pairs),
            "p_denominator": counts["denominator"].to_numpy() / (2 * n_pairs),
        }
    )
    numerator = selection.loc[selection["p_numerator"].ge(threshold), "peak"].tolist()
    denominator = selection.loc[
        selection["p_denominator"].ge(threshold), "peak"
    ].tolist()
    consensus = (
        _as_balance("consensus", numerator, denominator)
        if numerator and denominator
        else None
    )

    full_direction = _first_direction(peaks, 0, columns)
    agreement_rows = []
    for pair in range(1, n_pairs + 1):
        first, second = (
            _first_direction(peaks, 2 * pair - 2 + half, columns) for half in (1, 2)
        )
        agreement_rows.append(
            {
                "pair": pair,
                "between_halves": _cosine(first, second),
                "half_1_with_full": _cosine(first, full_direction),
                "half_2_with_full": _cosine(second, full_direction),
            }
        )
    return StabilitySearch(
        full=searches[0],
        balances=pd.DataFrame(balance_rows),
        peaks=peaks,
        similarity=pd.DataFrame(similarity_rows),
        cv_curves=pd.concat(curves, ignore_index=True),
        selection=selection,
        agreement=pd.DataFrame(agreement_rows),
        consensus=consensus,
        threshold=threshold,
    )


@dataclass(frozen=True)
class LocoBalanceSearch:
    """A :func:`stability_search` on each development set, with held-out predictions.

    Every frame of :class:`StabilitySearch` is stacked with a
    ``held_out_cohort`` column.

    Attributes
    ----------
    balances
        One row per held-out cohort, search, and learned balance: membership,
        size, coefficient, annotation contrast, and the closest expert trait
        by absolute cosine.
    peaks
        One row per peak of each learned balance, with its ``side``.
    similarity
        Cosine of each learned balance's CLR direction with each expert trait.
    cv_curves
        The inner CV curves behind every search.
    selection, agreement
        As in :class:`StabilitySearch`.
    consensus
        One row per held-out cohort with the consensus label (None if there
        is none).
    predictions
        Held-out probabilities of the full search's model (``learned``), the
        consensus balance refitted on the whole development set
        (``consensus``, absent where there is none), and each reference model.
    """

    balances: pd.DataFrame
    peaks: pd.DataFrame
    similarity: pd.DataFrame
    cv_curves: pd.DataFrame
    selection: pd.DataFrame
    agreement: pd.DataFrame
    consensus: pd.DataFrame
    predictions: pd.DataFrame


_RESERVED_MODELS = ("learned", "consensus")
_STACKED = ("balances", "peaks", "similarity", "cv_curves", "selection", "agreement")


def loco_balance_search(
    compositions: pd.DataFrame,
    outcome: pd.Series,
    covariates: pd.DataFrame,
    cohorts: pd.Series,
    held_out_cohorts: Sequence[str],
    reference_models: Mapping[str, Sequence[TraitBalance]],
    *,
    n_pairs: int = 25,
    threshold: float = 0.7,
    max_balances: int = 3,
    max_parts: int | None = None,
    n_folds: int = 5,
    seed: int = 0,
    n_jobs: int = 1,
) -> LocoBalanceSearch:
    """Run :func:`stability_search` with each cohort held out in turn.

    Every search, the consensus, and every reference model see only the
    development cohorts; the held-out cohort is used only to score the final
    predictions. Halves and inner folds are stratified by cohort and outcome.

    Parameters
    ----------
    compositions, outcome, covariates
        As in :func:`fit_balance_model`, for every participant of the diagnostic comparison.
    cohorts
        Cohort label of each participant.
    held_out_cohorts
        Cohorts to hold out, one stability search each.
    reference_models
        Named sets of fixed balances fitted the same way for comparison, for
        example ``{"Age+Sex": (), "G0 trait": (galactosylation_balance,)}``.
    n_pairs, threshold, max_balances, max_parts, n_folds, seed, n_jobs
        Passed to :func:`stability_search`.

    Raises
    ------
    ValueError
        If the participants differ between inputs, a held-out cohort is
        absent, or a reference model uses a reserved name.
    """
    inputs = _validate_inputs(compositions, outcome, covariates)
    if cohorts.index.has_duplicates or not cohorts.index.sort_values().equals(
        inputs.index.sort_values()
    ):
        raise ValueError(
            "The cohorts must cover exactly the participants of the compositions."
        )
    cohorts = cohorts.reindex(inputs.index).astype(str)
    missing = sorted(set(map(str, held_out_cohorts)) - set(cohorts))
    if missing:
        raise ValueError(f"Held-out cohorts {missing} have no participants.")
    reserved = sorted(set(reference_models) & set(_RESERVED_MODELS))
    if reserved:
        raise ValueError(
            f"Reference models may not be named {reserved}; these names are reserved."
        )
    outcome = outcome.reindex(inputs.index)
    covariates = covariates.reindex(inputs.index)
    strata = cohorts + ":" + outcome.astype(int).astype(str)

    stacked: dict[str, list[pd.DataFrame]] = {name: [] for name in _STACKED}
    consensus_rows, predictions = [], []
    for cohort in map(str, held_out_cohorts):
        development = cohorts.ne(cohort).to_numpy()
        held_out = ~development
        dev = (
            compositions.loc[development],
            outcome.loc[development],
            covariates.loc[development],
        )
        result = stability_search(
            *dev,
            strata.loc[development],
            n_pairs=n_pairs,
            threshold=threshold,
            max_balances=max_balances,
            max_parts=max_parts,
            n_folds=n_folds,
            seed=seed,
            n_jobs=n_jobs,
        )
        for name, parts in stacked.items():
            parts.append(getattr(result, name).assign(held_out_cohort=cohort))
        consensus_rows.append(
            {
                "held_out_cohort": cohort,
                "label": None if result.consensus is None else result.consensus.label,
            }
        )
        models = {"learned": result.full.model}
        if result.consensus is not None:
            models["consensus"] = fit_balance_model(*dev, (result.consensus,))
        models |= {
            name: fit_balance_model(*dev, balances)
            for name, balances in reference_models.items()
        }
        for name, model in models.items():
            probability = model.predict_proba(
                compositions.loc[held_out], covariates.loc[held_out]
            )
            predictions.append(
                pd.DataFrame(
                    {
                        "held_out_cohort": cohort,
                        "model": name,
                        "participant_id": probability.index,
                        "outcome": outcome.loc[held_out].to_numpy(dtype=int),
                        "predicted_probability": probability.to_numpy(),
                    }
                )
            )
    return LocoBalanceSearch(
        **{
            name: pd.concat(parts, ignore_index=True) for name, parts in stacked.items()
        },
        consensus=pd.DataFrame(consensus_rows),
        predictions=pd.concat(predictions, ignore_index=True),
    )


def group_selection(
    peaks: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    n_half_samples: int,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Share of half-samples whose first balance uses each peak group on each side.

    Correlated peaks of one annotated group can replace each other between
    searches, so peak-level selection understates how stable the selected
    annotation is. A half-sample selects a group on a side if its first
    balance has at least one of the group's peaks there.

    Parameters
    ----------
    peaks
        The ``peaks`` frame of a :class:`StabilitySearch` or
        :class:`LocoBalanceSearch`.
    groups
        Group name to its peak columns.
    n_half_samples
        Half-sample searches per ``by`` value (``2 * n_pairs``), including
        those that selected no balance.
    by
        Columns reported separately, e.g. ``["held_out_cohort"]``.

    Returns
    -------
    pandas.DataFrame
        One row per ``by`` value and group, with ``p_numerator`` and
        ``p_denominator``.

    Raises
    ------
    ValueError
        If ``n_half_samples`` is below 1 or a ``by`` value has more
        half-sample searches than ``n_half_samples``.
    """
    if n_half_samples < 1:
        raise ValueError(f"n_half_samples must be at least 1, got {n_half_samples}.")
    by = list(by)
    first = peaks.loc[peaks["pair"].gt(0) & peaks["rank"].eq(1)].assign(_all=0)
    keys = [*by] or ["_all"]
    if first.groupby(keys)["resample"].nunique().gt(n_half_samples).any():
        raise ValueError(
            "A group of searches has more half-samples than n_half_samples."
        )
    membership = pd.DataFrame(
        [(peak, name) for name, members in groups.items() for peak in members],
        columns=["peak", "group"],
    )
    hits = first.merge(membership, on="peak").drop_duplicates(
        [*keys, "resample", "group", "side"]
    )
    grid = pd.MultiIndex.from_product(
        [*(first[key].unique() for key in keys), list(groups)], names=[*keys, "group"]
    )
    shares = (
        hits.groupby([*keys, "group", "side"])
        .size()
        .unstack("side")
        .reindex(index=grid, columns=["numerator", "denominator"])
        .fillna(0)
        / n_half_samples
    )
    shares.columns = ["p_numerator", "p_denominator"]
    return shares.reset_index().drop(columns="_all", errors="ignore")
