"""Simulation studies of what log-ratio inference gains over peak-level inference.

Two questions are kept apart, because they support different claims:

- **Attribution (validity).** When only some glycans change in absolute
  amount, do peak-level analyses (percentages or CLR) flag the unchanged
  glycans too, and do trait balances estimate the true log-ratio shifts?
  Relative data cannot say which glycans changed in absolute amount: raising
  one group and lowering every other group by the same factor give identical
  compositions. Log-ratios are what the data identify.
- **Detection (efficiency).** Asked the same question -- is there any
  difference between the two groups' glycomes? -- how many participants does
  each method need? The answer depends on the direction of the true change,
  so several directions are compared, including one the trait balances
  are blind to by construction.

The generator is the same for both. Controls and cases are drawn with
replacement from a reference set of observed compositions (for example the
healthy controls); every case is then perturbed by a fixed log-shift,
``x' = closure(x * exp(shift))``. Truth is therefore exact, and the shift
moves every case by the same log-ratio vector without changing the
covariance, so pooled-covariance Hotelling tests are valid. The reference is
finite and resampled, so simulated groups share its participants; the results
describe the methods under this generator, not new cohorts.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import helmert

from ibd_biom_glycoda.data.glycan_traits import (
    TRAIT_BALANCES,
    TraitBalance,
)
from ibd_biom_glycoda.data.transformations import centered_logratios

__all__ = [
    "DETECTION_METHODS",
    "AttributionResults",
    "balance_matrix",
    "direction_orthogonal_to_balances",
    "draw_two_groups",
    "estimate_n80",
    "hotelling_two_sample_p",
    "localized_log_shift",
    "perturb_compositions",
    "run_attribution_study",
    "run_detection_study",
    "simes_p",
    "unit_direction",
    "welch_tests",
]

DETECTION_METHODS = (
    "peak_percentage_simes",
    "peak_clr_simes",
    "balance_simes",
    "balance_hotelling",
    "full_logratio_hotelling",
)
"""Global tests of 'any difference between groups', all at the same alpha."""


# --- Generator ---------------------------------------------------------------


def localized_log_shift(
    columns: Sequence[str], peaks: Sequence[str], log_fold: float
) -> pd.Series:
    """Natural-log shift changing only ``peaks`` in absolute amount, by ``exp(log_fold)``."""
    missing = sorted(set(peaks).difference(columns))
    if missing:
        raise KeyError(f"Peaks absent from the columns: {missing}")
    shift = pd.Series(0.0, index=list(columns))
    shift[list(peaks)] = float(log_fold)
    return shift


def unit_direction(shift: pd.Series) -> pd.Series:
    """Center a log-shift (its constant part has no effect) and scale it to unit norm."""
    centered = shift - shift.mean()
    norm = float(np.linalg.norm(centered))
    if norm == 0.0:
        raise ValueError("The shift has no log-ratio component.")
    return centered / norm


def perturb_compositions(
    compositions: pd.DataFrame, log_shift: pd.Series
) -> pd.DataFrame:
    """Return ``closure(x * exp(log_shift))``, re-closed to each row's original total."""
    if list(log_shift.index) != list(compositions.columns):
        raise ValueError(
            "The shift must be indexed exactly like the composition columns."
        )
    values = compositions.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Compositions must be finite and strictly positive.")
    shifted = values * np.exp(log_shift.to_numpy(dtype=float))
    totals = values.sum(axis=1, keepdims=True)
    closed = shifted / shifted.sum(axis=1, keepdims=True) * totals
    return pd.DataFrame(closed, index=compositions.index, columns=compositions.columns)


def draw_two_groups(
    reference: pd.DataFrame,
    n_per_group: int,
    log_shift: pd.Series,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw controls and shifted cases from ``reference`` with replacement.

    Returns
    -------
    tuple of numpy.ndarray
        Compositions (``2 * n_per_group`` rows, controls first) and a group
        indicator (0 control, 1 case).
    """
    rows = rng.integers(0, len(reference), size=2 * n_per_group)
    sample = reference.iloc[rows]
    controls = sample.iloc[:n_per_group].to_numpy(dtype=float)
    cases = perturb_compositions(sample.iloc[n_per_group:], log_shift).to_numpy()
    groups = np.repeat([0, 1], n_per_group)
    return np.vstack([controls, cases]), groups


# --- Representations and tests -----------------------------------------------


def balance_matrix(
    columns: Sequence[str], balances: Sequence[TraitBalance] = TRAIT_BALANCES
) -> np.ndarray:
    """Columns-by-balances matrix of unit balance directions, in log2 units."""
    return np.column_stack([balance.vector(columns) for balance in balances]) / np.log(
        2.0
    )


def welch_tests(
    values: np.ndarray, groups: np.ndarray, *, alpha: float = 0.05
) -> dict[str, np.ndarray]:
    """Welch two-sample tests of case-minus-control means, one per column."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    control, case = values[groups == 0], values[groups == 1]
    n0, n1 = len(control), len(case)
    estimate = case.mean(axis=0) - control.mean(axis=0)
    v0, v1 = control.var(axis=0, ddof=1) / n0, case.var(axis=0, ddof=1) / n1
    se = np.sqrt(v0 + v1)
    df = (v0 + v1) ** 2 / (v0**2 / (n0 - 1) + v1**2 / (n1 - 1))
    statistic = estimate / se
    critical = stats.t.ppf(1 - alpha / 2, df)
    return {
        "estimate": estimate,
        "se": se,
        "p": 2 * stats.t.sf(np.abs(statistic), df),
        "ci_low": estimate - critical * se,
        "ci_high": estimate + critical * se,
    }


def simes_p(p_values: np.ndarray) -> float:
    """Simes global p-value; ``simes_p <= alpha`` exactly when BH makes any discovery."""
    ordered = np.sort(np.asarray(p_values, dtype=float))
    m = len(ordered)
    return float(min(1.0, np.min(ordered * m / np.arange(1, m + 1))))


def hotelling_two_sample_p(values: np.ndarray, groups: np.ndarray) -> float:
    """Two-sample Hotelling T-squared p-value with a pooled covariance (F reference)."""
    values = np.asarray(values, dtype=float)
    control, case = values[groups == 0], values[groups == 1]
    n0, n1 = len(control), len(case)
    p = values.shape[1]
    if n0 + n1 - p - 1 <= 0:
        raise ValueError("Too few participants for the number of coordinates.")
    difference = case.mean(axis=0) - control.mean(axis=0)
    pooled = (
        (n0 - 1) * np.cov(control, rowvar=False) + (n1 - 1) * np.cov(case, rowvar=False)
    ) / (n0 + n1 - 2)
    t2 = (
        n0
        * n1
        / (n0 + n1)
        * difference
        @ np.linalg.solve(np.atleast_2d(pooled), difference)
    )
    f = (n0 + n1 - p - 1) / (p * (n0 + n1 - 2)) * t2
    return float(stats.f.sf(f, p, n0 + n1 - p - 1))


def _bh_reject(p_values: np.ndarray, alpha: float) -> np.ndarray:
    m = len(p_values)
    order = np.argsort(p_values)
    passed = p_values[order] <= alpha * np.arange(1, m + 1) / m
    reject = np.zeros(m, dtype=bool)
    if passed.any():
        reject[order[: np.max(np.nonzero(passed)[0]) + 1]] = True
    return reject


# --- (a) Attribution ---------------------------------------------------------


@dataclass
class AttributionResults:
    """Per-peak flagging and per-balance estimation under localized changes."""

    peaks: pd.DataFrame
    balances: pd.DataFrame


def run_attribution_study(
    reference: pd.DataFrame,
    scenarios: Mapping[str, pd.Series],
    *,
    n_per_group: int = 200,
    n_replicates: int = 500,
    alpha: float = 0.05,
    random_state: int = 42,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> AttributionResults:
    """Simulate localized absolute changes and score peak-level and balance outputs.

    For each scenario (a natural-log shift indexed like ``reference``), peaks
    are tested on the percentage and CLR scales with BH across peaks, and
    balances with BH across balances. A peak's ``absolute_change`` is whether
    the scenario changes its absolute amount; each balance's ``true_shift`` is
    its exact log2 change, ``v' shift / ln 2``.

    Returns
    -------
    AttributionResults
        ``peaks``: rejection, increase, and decrease rates per scenario,
        representation, and peak. ``balances``: true shift, mean estimate,
        95% interval coverage, and rejection rate per scenario and balance.
    """
    columns = list(reference.columns)
    directions = balance_matrix(columns, balances)
    names = [balance.name for balance in balances]
    rng = np.random.default_rng(random_state)
    peak_rows, balance_rows = [], []
    for scenario, shift in scenarios.items():
        shift = shift.reindex(columns)
        if shift.isna().any():
            raise KeyError(
                f"Scenario {scenario!r} does not cover every composition column."
            )
        true_shift = shift.to_numpy() @ directions
        counts = {
            representation: {
                "reject": np.zeros(len(columns)),
                "up": np.zeros(len(columns)),
                "down": np.zeros(len(columns)),
            }
            for representation in ("percentage", "CLR")
        }
        b_reject, b_cover, b_estimate = (np.zeros(len(names)) for _ in range(3))
        for _ in range(n_replicates):
            values, groups = draw_two_groups(reference, n_per_group, shift, rng)
            for representation, transformed in (
                ("percentage", values),
                ("CLR", centered_logratios(values)),
            ):
                result = welch_tests(transformed, groups, alpha=alpha)
                reject = _bh_reject(result["p"], alpha)
                counts[representation]["reject"] += reject
                counts[representation]["up"] += reject & (result["estimate"] > 0)
                counts[representation]["down"] += reject & (result["estimate"] < 0)
            result = welch_tests(np.log(values) @ directions, groups, alpha=alpha)
            b_reject += _bh_reject(result["p"], alpha)
            b_cover += (result["ci_low"] <= true_shift) & (
                true_shift <= result["ci_high"]
            )
            b_estimate += result["estimate"]
        for representation, tally in counts.items():
            for position, peak in enumerate(columns):
                peak_rows.append(
                    {
                        "scenario": scenario,
                        "representation": representation,
                        "peak": peak,
                        "absolute_change": bool(shift.iloc[position] != 0.0),
                        "rejection_rate": tally["reject"][position] / n_replicates,
                        "increase_rate": tally["up"][position] / n_replicates,
                        "decrease_rate": tally["down"][position] / n_replicates,
                    }
                )
        for position, name in enumerate(names):
            balance_rows.append(
                {
                    "scenario": scenario,
                    "balance": name,
                    "true_shift": float(true_shift[position]),
                    "mean_estimate": b_estimate[position] / n_replicates,
                    "coverage": b_cover[position] / n_replicates,
                    "rejection_rate": b_reject[position] / n_replicates,
                }
            )
    return AttributionResults(pd.DataFrame(peak_rows), pd.DataFrame(balance_rows))


# --- (b) Detection -----------------------------------------------------------


def direction_orthogonal_to_balances(
    columns: Sequence[str],
    rng: np.random.Generator,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.Series:
    """A random unit log-ratio direction that leaves every balance unchanged."""
    columns = list(columns)
    span = np.column_stack([np.ones(len(columns)), balance_matrix(columns, balances)])
    q, _ = np.linalg.qr(span)
    draw = rng.normal(size=len(columns))
    residual = draw - q @ (q.T @ draw)
    return pd.Series(residual / np.linalg.norm(residual), index=columns)


def _detection_p_values(
    values: np.ndarray, groups: np.ndarray, directions: np.ndarray, ilr: np.ndarray
) -> dict[str, float]:
    clr = centered_logratios(values)
    balances = np.log(values) @ directions
    return {
        "peak_percentage_simes": simes_p(welch_tests(values, groups)["p"]),
        "peak_clr_simes": simes_p(welch_tests(clr, groups)["p"]),
        "balance_simes": simes_p(welch_tests(balances, groups)["p"]),
        "balance_hotelling": hotelling_two_sample_p(balances, groups),
        "full_logratio_hotelling": hotelling_two_sample_p(clr @ ilr, groups),
    }


def run_detection_study(
    reference: pd.DataFrame,
    directions: Mapping[str, pd.Series | None],
    *,
    magnitude: float,
    sizes: Sequence[int],
    n_replicates: int = 500,
    alpha: float = 0.05,
    random_state: int = 42,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.DataFrame:
    """Rejection rate of each global test by effect direction and group size.

    Each direction is made a unit log-ratio vector and scaled to
    ``magnitude`` (an Aitchison distance between group means); ``None``
    is the null. All methods see the same simulated data in every replicate.

    Returns
    -------
    pandas.DataFrame
        ``direction``, ``n_per_group``, ``method``, ``rejection_rate``, and
        its Monte Carlo standard error ``mc_se``.
    """
    columns = list(reference.columns)
    balance_directions = balance_matrix(columns, balances)
    ilr = helmert(len(columns), full=False).T
    rng = np.random.default_rng(random_state)
    rows = []
    for name, direction in directions.items():
        if direction is None:
            shift = pd.Series(0.0, index=columns)
        else:
            shift = magnitude * unit_direction(direction.reindex(columns))
        for n in sizes:
            rejections = dict.fromkeys(DETECTION_METHODS, 0)
            for _ in range(n_replicates):
                values, groups = draw_two_groups(reference, n, shift, rng)
                for method, p in _detection_p_values(
                    values, groups, balance_directions, ilr
                ).items():
                    rejections[method] += p <= alpha
            for method, count in rejections.items():
                rate = count / n_replicates
                rows.append(
                    {
                        "direction": name,
                        "n_per_group": n,
                        "method": method,
                        "rejection_rate": rate,
                        "mc_se": float(np.sqrt(rate * (1 - rate) / n_replicates)),
                    }
                )
    return pd.DataFrame(rows)


def estimate_n80(power: pd.DataFrame, target: float = 0.8) -> pd.DataFrame:
    """Group size reaching ``target`` power, interpolated linearly in log size.

    ``NaN`` when the target is not reached on the simulated grid. When it is
    already reached at the smallest size, that size is returned and
    ``at_smallest_size`` is true: the true value is at or below it.
    """
    rows = []
    for (direction, method), group in power.groupby(
        ["direction", "method"], sort=False
    ):
        group = group.sort_values("n_per_group")
        sizes = group["n_per_group"].to_numpy(dtype=float)
        rates = group["rejection_rate"].to_numpy(dtype=float)
        n80 = np.nan
        at_smallest = False
        above = np.nonzero(rates >= target)[0]
        if above.size:
            first = above[0]
            if first == 0:
                n80, at_smallest = sizes[0], True
            else:
                low, high = rates[first - 1], rates[first]
                fraction = (target - low) / (high - low)
                n80 = float(
                    np.exp(
                        np.log(sizes[first - 1])
                        + fraction * (np.log(sizes[first]) - np.log(sizes[first - 1]))
                    )
                )
        rows.append(
            {
                "direction": direction,
                "method": method,
                "n80_per_group": n80,
                "at_smallest_size": at_smallest,
            }
        )
    return pd.DataFrame(rows)
