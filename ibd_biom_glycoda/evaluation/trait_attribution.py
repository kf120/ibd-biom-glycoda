"""Exact trait attribution of fitted logistic glycan scores.

A logistic model on log-ratio features scores a glycan profile ``x`` as
``w' log(x)`` plus terms for other covariates, with ``w`` summing to zero.
Individual peak coefficients are not identified: CLR features sum to zero, so
infinitely many peak-coefficient vectors give the same scores. ``w`` itself,
the score's dependence on the composition, is identified.

This module recovers ``w`` for every fitted component by probing it through
the component's own fitted preprocessing, then splits it into the
trait balances and an unassigned remainder:

    w = sum_j gamma_j v_j + r,

where ``v_j`` are the trait directions and ``r`` is orthogonal to all of them.
``gamma_j`` is the score change per unit of balance ``j`` with the other traits
held fixed. Because traits are correlated in the data, the individual
``gamma_j`` depend on each other; family-level contributions to the score are
the more stable reading.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import helmert

from ibd_biom_glycoda.analysis.compositional_simulation import perturb_compositions
from ibd_biom_glycoda.data.glycan_traits import (
    PEAK_ANNOTATIONS,
    TRAIT_BALANCES,
    TraitBalance,
)
from ibd_biom_glycoda.evaluation.error_analysis import (
    _component_features,
    _fold_components,
    _stored_held_out_compositions,
)

__all__ = [
    "UNASSIGNED",
    "WITHIN_TRAIT",
    "TraitAttribution",
    "attribute_to_traits",
    "component_clr_coefficients",
    "group_score_differences",
    "residual_directions",
    "unassigned_sources",
]

UNASSIGNED = "unassigned"
_LN2 = np.log(2.0)


def _clr_probe(
    model: Any, processor: Any, predictor_set: str, held_out: pd.DataFrame, covariates
) -> tuple[np.ndarray, float]:
    """Return ``w`` (natural-log, zero-sum) and the largest departure from linearity."""
    columns = list(held_out.columns)
    basis = helmert(len(columns), full=False)  # rows: orthonormal zero-sum directions
    baseline = model.decision_function(
        _component_features(processor, predictor_set, held_out, covariates)
    )
    loadings = np.empty(len(basis))
    nonlinearity = 0.0
    for position, direction in enumerate(basis):
        moved = perturb_compositions(held_out, pd.Series(direction, index=columns))
        change = (
            model.decision_function(
                _component_features(processor, predictor_set, moved, covariates)
            )
            - baseline
        )
        loadings[position] = float(np.mean(change))
        nonlinearity = max(
            nonlinearity, float(np.max(np.abs(change - loadings[position])))
        )
    return basis.T @ loadings, nonlinearity


def component_clr_coefficients(
    results: Mapping[str, Any],
    *,
    pipeline: str,
    compositions: pd.DataFrame,
) -> pd.DataFrame:
    """Recover every fitted component's glycan coefficient vector ``w``.

    Each held-out cohort's stored compositions are shifted by a unit step
    along each orthonormal log-ratio direction and sent through the
    component's own fitted processor and model; the mean change in the
    linear predictor is ``w``'s loading on that direction. ``max_nonlinearity``
    is the largest departure of any participant's change from that mean and
    should be at numerical precision for a linear model.

    Returns
    -------
    pandas.DataFrame
        One row per held-out cohort, seed, and fold: identifiers,
        ``max_nonlinearity``, and one column per peak holding ``w``.

    Raises
    ------
    TypeError
        If a component model has no ``decision_function``.
    KeyError, ValueError
        If stored inputs are missing or disagree with ``compositions``.
    """
    raw_results = results.get("raw", results)
    rows = []
    for cohort, cohort_results in raw_results.items():
        for seed_result in cohort_results[pipeline]:
            predictor_set = seed_result["predictor_set"]
            held_out = _stored_held_out_compositions(seed_result, compositions, cohort)
            for fold, (model, processor, _) in enumerate(
                _fold_components(seed_result), start=1
            ):
                if not hasattr(model, "decision_function"):
                    raise TypeError(f"{type(model).__name__} has no linear predictor.")
                w, nonlinearity = _clr_probe(
                    model, processor, predictor_set, held_out, seed_result["Z_test_out"]
                )
                rows.append(
                    {
                        "held_out_cohort": cohort,
                        "pipeline": pipeline,
                        "predictor_set": predictor_set,
                        "weight_strategy": seed_result.get("weight_strategy"),
                        "seed": seed_result["seed"],
                        "fold_id": fold,
                        "max_nonlinearity": nonlinearity,
                        **dict(zip(compositions.columns, w, strict=True)),
                    }
                )
    return pd.DataFrame(rows)


@dataclass
class TraitAttribution:
    """Per-component trait effects and score-variance shares.

    ``effects``: one row per component and balance with ``gamma`` (logit per
    log2 balance unit, other traits fixed) and ``gamma_per_sd`` (per
    development-cohort SD). ``shares``: one row per component and family
    (plus ``unassigned``) with its covariance share of the held-out glycan
    score variance; shares sum to one within a component and can be negative
    when a part works against the rest.
    """

    effects: pd.DataFrame
    shares: pd.DataFrame


_ID_COLUMNS = (
    "held_out_cohort",
    "pipeline",
    "predictor_set",
    "weight_strategy",
    "seed",
    "fold_id",
)


def attribute_to_traits(
    coefficients: pd.DataFrame,
    compositions: pd.DataFrame,
    cohorts: pd.Series,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> TraitAttribution:
    """Split each component's ``w`` into trait balances and an unassigned remainder.

    The trait part is the least-squares projection of ``w`` onto the trait
    directions; the remainder is orthogonal to every trait. Scores are
    evaluated on the held-out cohort's participants, and balance SDs on the
    development cohorts (every cohort except the held-out one).
    """
    columns = list(compositions.columns)
    directions = np.column_stack([balance.vector(columns) for balance in balances])
    names = [balance.name for balance in balances]
    families: dict[str, list[int]] = {}
    for position, balance in enumerate(balances):
        families.setdefault(balance.family, []).append(position)
    logs = np.log(compositions.to_numpy(dtype=float))
    balance_values = logs @ directions / _LN2  # log2 units
    cohort_labels = cohorts.reindex(compositions.index).to_numpy()

    effect_rows, share_rows = [], []
    for _, row in coefficients.iterrows():
        w = row[columns].to_numpy(dtype=float)
        gamma_natural, *_ = np.linalg.lstsq(directions, w, rcond=None)
        remainder = w - directions @ gamma_natural
        gamma = gamma_natural * _LN2  # per log2 balance unit
        held_out = cohort_labels == row["held_out_cohort"]
        development_sd = balance_values[~held_out].std(axis=0, ddof=1)
        identifiers = {column: row[column] for column in _ID_COLUMNS}
        for position, name in enumerate(names):
            effect_rows.append(
                {
                    **identifiers,
                    "balance": name,
                    "family": balances[position].family,
                    "gamma": float(gamma[position]),
                    "gamma_per_sd": float(gamma[position] * development_sd[position]),
                }
            )
        parts = {
            family: balance_values[held_out][:, members] @ gamma[members]
            for family, members in families.items()
        }
        parts[UNASSIGNED] = logs[held_out] @ remainder
        total = sum(parts.values())
        variance = float(np.var(total, ddof=1))
        for family, part in parts.items():
            share_rows.append(
                {
                    **identifiers,
                    "family": family,
                    "share": float(np.cov(part, total, ddof=1)[0, 1] / variance),
                }
            )
    return TraitAttribution(pd.DataFrame(effect_rows), pd.DataFrame(share_rows))


def _node_vector(
    numerator: Sequence[str], denominator: Sequence[str], columns: list[str]
) -> np.ndarray:
    r, s = len(numerator), len(denominator)
    vector = np.zeros(len(columns))
    vector[[columns.index(peak) for peak in numerator]] = np.sqrt(s / (r * (r + s)))
    vector[[columns.index(peak) for peak in denominator]] = -np.sqrt(r / (s * (r + s)))
    return vector


def residual_directions(columns: Sequence[str]) -> dict[str, list[np.ndarray]]:
    """Named glycan feature that the seven traits exclude by design.

    ``unannotated``: GP20 versus the annotated glycans. ``monoantennary``:
    FA1 versus the other agalactosylated glycans. ``arm``: the a6 versus a3
    galactose isomers, with and without bisection. ``sialylation_detail``:
    monogalactosylated versus digalactosylated monosialylated glycans.
    """
    columns = list(columns)
    by_peak = {s.peak: s.column for s in PEAK_ANNOTATIONS}
    annotated = [s.column for s in PEAK_ANNOTATIONS if s.kind != "unannotated"]
    agalactosylated = [
        s.column for s in PEAK_ANNOTATIONS if s.kind == "complex" and s.galactoses == 0
    ]
    return {
        "unannotated": [_node_vector([by_peak["GP20"]], annotated, columns)],
        "monoantennary": [
            _node_vector(
                [by_peak["GP1"]],
                [p for p in agalactosylated if p != by_peak["GP1"]],
                columns,
            )
        ],
        "arm": [
            _node_vector([by_peak["GP8"]], [by_peak["GP9"]], columns),
            _node_vector([by_peak["GP10"]], [by_peak["GP11"]], columns),
        ],
        "sialylation_detail": [
            _node_vector(
                [by_peak["GP16"]],
                [by_peak["GP17"], by_peak["GP18"], by_peak["GP19"]],
                columns,
            )
        ],
    }


WITHIN_TRAIT = "within_trait_heterogeneity"


def unassigned_sources(
    coefficients: pd.DataFrame,
    compositions: pd.DataFrame,
    cohorts: pd.Series,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.DataFrame:
    """Split each component's unassigned score into named sources.

    The unassigned part of ``w`` (orthogonal to every trait direction) is
    projected, in turn, onto the named directions of
    :func:`residual_directions` after removing what the traits and earlier
    sources already span; whatever remains is ``within_trait_heterogeneity``:
    contrasts inside a trait, such as stratum-specific effects that a pooled
    balance averages away. Shares are covariance shares of the full held-out
    glycan score, so they add up to the ``unassigned`` share of
    :func:`attribute_to_traits`.
    """
    columns = list(compositions.columns)
    traits = np.column_stack([balance.vector(columns) for balance in balances])
    logs = np.log(compositions.to_numpy(dtype=float))
    cohort_labels = cohorts.reindex(compositions.index).to_numpy()
    # Orthonormal bases: the zero-sum constant, the traits, then each source in turn.
    spanned, _ = np.linalg.qr(np.column_stack([np.ones(len(columns)), traits]))
    source_bases = {}
    for name, vectors in residual_directions(columns).items():
        block = np.column_stack(vectors)
        block = block - spanned @ (spanned.T @ block)
        basis, _ = np.linalg.qr(block)
        source_bases[name] = basis
        spanned = np.column_stack([spanned, basis])
    rows = []
    for _, row in coefficients.iterrows():
        w = row[columns].to_numpy(dtype=float)
        gamma, *_ = np.linalg.lstsq(traits, w, rcond=None)
        remainder = w - traits @ gamma
        held_out = cohort_labels == row["held_out_cohort"]
        total = logs[held_out] @ w
        variance = float(np.var(total, ddof=1))
        parts = {}
        rest = remainder.copy()
        for name, basis in source_bases.items():
            projection = basis @ (basis.T @ remainder)
            parts[name] = projection
            rest = rest - projection
        parts[WITHIN_TRAIT] = rest
        for name, vector in parts.items():
            rows.append(
                {
                    **{column: row[column] for column in _ID_COLUMNS},
                    "source": name,
                    "share": float(
                        np.cov(logs[held_out] @ vector, total, ddof=1)[0, 1] / variance
                    ),
                }
            )
    return pd.DataFrame(rows)


def group_score_differences(
    coefficients: pd.DataFrame,
    compositions: pd.DataFrame,
    cohorts: pd.Series,
    groups: pd.Series,
    *,
    first: Any,
    second: Any,
    include: pd.Series | None = None,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.DataFrame:
    """Split a between-group difference in mean glycan score by trait family.

    Within each component's held-out cohort, the mean glycan score of
    ``first`` minus that of ``second`` (for example women minus men among
    cases) is written exactly as a sum over trait families and the unassigned
    remainder. ``include`` restricts the participants (for example to cases).

    Returns
    -------
    pandas.DataFrame
        One row per component and family (plus ``unassigned``) with the
        family's ``difference``; differences sum to the total score difference
        within a component.
    """
    columns = list(compositions.columns)
    directions = np.column_stack([balance.vector(columns) for balance in balances])
    families: dict[str, list[int]] = {}
    for position, balance in enumerate(balances):
        families.setdefault(balance.family, []).append(position)
    logs = np.log(compositions.to_numpy(dtype=float))
    cohort_labels = cohorts.reindex(compositions.index).to_numpy()
    group_labels = groups.reindex(compositions.index).to_numpy()
    included = (
        np.ones(len(compositions), dtype=bool)
        if include is None
        else include.reindex(compositions.index).fillna(False).to_numpy(dtype=bool)
    )
    rows = []
    for _, row in coefficients.iterrows():
        w = row[columns].to_numpy(dtype=float)
        gamma, *_ = np.linalg.lstsq(directions, w, rcond=None)
        parts = {
            family: directions[:, members] @ gamma[members]
            for family, members in families.items()
        }
        parts[UNASSIGNED] = w - directions @ gamma
        in_cohort = (cohort_labels == row["held_out_cohort"]) & included
        in_first, in_second = (
            in_cohort & (group_labels == first),
            in_cohort & (group_labels == second),
        )
        if not in_first.any() or not in_second.any():
            raise ValueError(
                f"No {first!r} or {second!r} participants in cohort {row['held_out_cohort']!r}."
            )
        for family, vector in parts.items():
            scores = logs @ vector
            rows.append(
                {
                    **{column: row[column] for column in _ID_COLUMNS},
                    "family": family,
                    "difference": float(
                        scores[in_first].mean() - scores[in_second].mean()
                    ),
                }
            )
    return pd.DataFrame(rows)
