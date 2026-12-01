"""
@author: Kostis Flevaris
"""

import warnings
from collections import Counter
from dataclasses import dataclass
from functools import partial

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from ibd_biom_glycoda.analysis.pipelines import (
    PARTICIPANT_FIELDS,
    fit_pipeline_experiment,
    make_estimators,
    preprocess_fold_data,
    split_result_keys,
    validate_predictor_set,
)
from ibd_biom_glycoda.data.dataset import (
    UNKNOWN_COHORT_INDEX,
    cohort_index_from_onehot,
    prepare_loco_data,
)
from ibd_biom_glycoda.data.splits import LOCO_SPLITS, SplitData
from ibd_biom_glycoda.utils import seed_everything


def safe_clone(estimator):
    """Clone an estimator, or return it unchanged if cloning is unsupported.

    The fallback reuses the same instance across folds, weakening their
    independence, so it warns rather than failing silently.
    """
    if estimator is None:
        return None
    try:
        return clone(estimator)
    except Exception as exc:
        # Not repr(estimator): BaseEstimator.__repr__ calls the same get_params()
        # that clone() just failed on, which would mask this exception with a second.
        warnings.warn(
            f"safe_clone: clone() failed for a {type(estimator).__name__} instance "
            f"({exc!r}); reusing the same instance instead of an independent clone.",
            stacklevel=2,
        )
        return estimator


def create_group_identifiers(V, Z_bin, age_ranges):
    """
    Create group identifiers from cohort and demographic information.

    Groups are defined as the cross-product: Cohort x Age_bin x Sex

    Parameters
    ----------
    V : array-like, shape (n_samples, n_cohorts)
        One-hot encoded cohort indicators
    Z_bin : array-like, shape (n_samples, 2)
        Binary demographics [Sex, Age_bin]
    age_ranges : list
        Age bin edges (used to determine number of age bins)

    Returns
    -------
    groups : ndarray
        Integer group identifiers for each sample
    n_groups : int
        Total number of unique groups

    Examples
    --------
    With 3 cohorts, 2 age bins, 2 sexes:
    - Total groups: 3 x 2 x 2 = 12
    - Group 0: Cohort_0, Age_0, Sex_0
    - Group 1: Cohort_0, Age_0, Sex_1
    - Group 2: Cohort_0, Age_1, Sex_0
    - ...
    """
    V = V.values if hasattr(V, "values") else np.asarray(V)

    Z_bin = Z_bin.values if hasattr(Z_bin, "values") else np.asarray(Z_bin)

    cohort_idx = cohort_index_from_onehot(V)
    if np.any(cohort_idx == UNKNOWN_COHORT_INDEX):
        raise ValueError(
            "create_group_identifiers received rows with an all-zero cohort one-hot. "
            "These are samples from a cohort the encoder never saw (typically the "
            "held-out cohort); grouping them would silently merge them into the "
            "first training cohort."
        )
    n_cohorts = V.shape[1]

    # Z_bin columns are [Sex, Age_bin].
    sex = Z_bin[:, 0].astype(int)
    age_bin = Z_bin[:, 1].astype(int)

    n_age_bins = len(age_ranges) - 1
    n_sex = 2

    # group_id = cohort_idx * (n_age_bins * n_sex) + age_bin * n_sex + sex
    groups = cohort_idx * (n_age_bins * n_sex) + age_bin * n_sex + sex

    n_groups = n_cohorts * n_age_bins * n_sex

    return groups, n_groups


def create_stratification_labels(V, y, Z_bin, age_ranges):
    """
    Create joint stratification labels combining cohort, demographics, and disease.

    Ensures stratified splits preserve cohort, age, sex, and disease distributions.
    Uses the same grouping logic as create_group_identifiers() for consistency.

    Parameters
    ----------
    V : array-like, shape (n_samples, n_cohorts)
        One-hot encoded cohort indicators
    y : array-like, shape (n_samples,)
        Disease labels (0 to C-1)
    Z_bin : array-like, shape (n_samples, 2)
        Binary demographics [Sex, Age_bin]
    age_ranges : list
        Age bin edges (used to determine number of age bins)

    Returns
    -------
    ndarray
        Joint labels: group_id * n_classes + disease_idx
    """
    demographic_groups, _ = create_group_identifiers(V, Z_bin, age_ranges)
    y = np.asarray(y).astype(int).ravel()
    num_classes = len(np.unique(y))
    stratification_labels = demographic_groups * num_classes + y
    return stratification_labels


def _disease_age_sex_labels(y, Z_bin):
    """Joint disease-age-sex labels, dropping cohort from :func:`create_stratification_labels`."""
    age_bin, sex = extract_age_sex_from_Z(Z_bin)
    age_sex_group = assign_age_sex_strata(age_bin, sex)
    y = np.asarray(y).astype(int).ravel()
    num_classes = len(np.unique(y))
    return age_sex_group * num_classes + y


def _disease_cohort_labels(V, y):
    """Joint disease-cohort labels, dropping age and sex from :func:`create_stratification_labels`."""
    cohort_idx = cohort_index_from_onehot(V)
    y = np.asarray(y).astype(int).ravel()
    num_classes = len(np.unique(y))
    return cohort_idx * num_classes + y


# Deterministic fallback order for select_stratification_labels(), per the
# analysis plan's P0.3: prefer the richest stratification and only relax it
# when a stratum is too small for the requested number of folds.
STRATIFICATION_FALLBACK_ORDER = (
    "joint",
    "disease_age_sex",
    "disease_cohort",
    "disease_only",
)


def select_stratification_labels(V, y, Z_bin, age_ranges, n_folds):
    """Choose the richest feasible stratification for an ``n_folds``-way split.

    ``StratifiedKFold`` requires every distinct label value to have at least
    ``n_folds`` members. Joint cohort-age-sex-disease strata are the most
    informative choice but are also the most likely to violate that
    requirement, since the data include disease-age-sex-cohort cells with
    single-digit counts. Rather than let ``StratifiedKFold`` raise or, worse,
    silently proceed on labels that do not carry the intended meaning, this
    checks each level in :data:`STRATIFICATION_FALLBACK_ORDER` in order and
    returns the first one where every stratum meets the ``n_folds`` floor.

    Parameters
    ----------
    V : array-like, shape (n_samples, n_cohorts)
        One-hot encoded cohort indicators.
    y : array-like, shape (n_samples,)
        Disease labels.
    Z_bin : array-like, shape (n_samples, 2)
        Binary demographics [Sex, Age_bin].
    age_ranges : list
        Age bin edges.
    n_folds : int
        Number of folds the resulting labels must support.

    Returns
    -------
    labels : ndarray
        The selected stratification labels, one per sample.
    info : dict
        ``level`` (the selected entry from ``STRATIFICATION_FALLBACK_ORDER``),
        ``n_strata``, ``min_cell_count``, ``fallback_reason`` (``None`` when
        ``level == 'joint'``, otherwise a human-readable explanation of every
        richer level that was rejected and why), and ``attempts`` (a list of
        per-level diagnostics, in order, including levels never reached).

    Raises
    ------
    ValueError
        If even disease-only labels have a stratum smaller than ``n_folds``.
        Reducing ``n_folds`` or revisiting class balance is required in that
        case; no fallback is safe to attempt below disease-only.
    """
    y = np.asarray(y).astype(int).ravel()
    candidates = {
        "joint": create_stratification_labels(V, y, Z_bin, age_ranges),
        "disease_age_sex": _disease_age_sex_labels(y, Z_bin),
        "disease_cohort": _disease_cohort_labels(V, y),
        "disease_only": y,
    }

    attempts = []
    for level in STRATIFICATION_FALLBACK_ORDER:
        labels = candidates[level]
        counts = Counter(labels.tolist())
        min_cell_count = min(counts.values())
        feasible = min_cell_count >= n_folds
        attempts.append(
            {
                "level": level,
                "n_strata": len(counts),
                "min_cell_count": min_cell_count,
                "feasible": feasible,
            }
        )
        if feasible:
            rejected = attempts[:-1]
            fallback_reason = (
                None
                if not rejected
                else (
                    f"selected '{level}' after rejecting "
                    + "; ".join(
                        f"'{a['level']}' (smallest stratum had {a['min_cell_count']} "
                        f"member(s), below n_folds={n_folds})"
                        for a in rejected
                    )
                )
            )
            return labels, {
                "level": level,
                "n_strata": len(counts),
                "min_cell_count": min_cell_count,
                "fallback_reason": fallback_reason,
                "attempts": attempts,
            }

    raise ValueError(
        f"No stratification level supports n_folds={n_folds}: even disease-only "
        f"labels have a class with only {attempts[-1]['min_cell_count']} member(s). "
        "Reduce n_folds or address the class imbalance before splitting."
    )


def split_train_validation(
    split: SplitData,
    test_size: float = 0.1,
    stratify_by: np.ndarray | None = None,
    random_state: int = 42,
) -> tuple[SplitData, SplitData]:
    """
    Split fold data into train and validation partitions.

    Parameters
    ----------
    split : SplitData
        The fold's training data.
    test_size : float, default=0.1
        Validation split proportion.
    stratify_by : array-like, optional
        Labels used for stratification; defaults to ``split.y``.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    train, validation : SplitData
    """
    stratify = stratify_by if stratify_by is not None else split.y
    train_positions, val_positions = train_test_split(
        np.arange(len(split)),
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return split.take(train_positions), split.take(val_positions)


def extract_age_sex_from_Z(Z_bin):
    """Return age-bin and sex arrays from compact demographic encoding."""
    Z_bin = Z_bin.values if hasattr(Z_bin, "values") else np.asarray(Z_bin)
    sex = Z_bin[:, 0].astype(int)
    age_bin = Z_bin[:, 1].astype(int)
    return age_bin, sex


def assign_age_sex_strata(age_bin, sex):
    """Map (age_bin, sex) pairs to unique stratum identifiers."""
    return age_bin * 2 + sex


def assign_inverse_frequency_weights(strata):
    """Compute inverse-frequency weights so each stratum contributes equally."""
    strata = np.asarray(strata)
    unique, counts = np.unique(strata, return_counts=True)
    N = len(strata)
    k = len(unique)
    weight_per_group = {g: (N / k) / n_g for g, n_g in zip(unique, counts, strict=True)}
    return np.array([weight_per_group[g] for g in strata])


def assign_sqrt_inverse_frequency_weights(strata):
    """Compute square-root inverse-frequency weights, a milder alternative to
    :func:`assign_inverse_frequency_weights`.

    Each stratum's raw weight is ``1 / sqrt(n_g)`` rather than ``1 / n_g``, so
    a ten-person stratum still receives less total weight than a
    two-hundred-person one, but not as little as full inverse weighting would
    give it -- the analog of SubpopBench's ``SqrtReWeight``. Weights are
    normalized to sum to ``N``, the same convention used by
    :func:`assign_inverse_frequency_weights`, so the two are directly
    comparable and both leave total loss mass unchanged.
    """
    strata = np.asarray(strata)
    unique, counts = np.unique(strata, return_counts=True)
    N = len(strata)
    raw_weight_per_group = {
        g: 1.0 / np.sqrt(n_g) for g, n_g in zip(unique, counts, strict=True)
    }
    raw_weights = np.array([raw_weight_per_group[g] for g in strata])
    return raw_weights * (N / raw_weights.sum())


def assign_power_inverse_frequency_weights(strata, alpha, outcomes=None):
    """Compute ``n_cell ** -alpha`` weights, normalized globally or per outcome.

    A cell is a stratum, or an (outcome, stratum) pair when ``outcomes`` is
    given. Without ``outcomes`` the weights sum to ``N``, so ``alpha=1`` and
    ``alpha=0.5`` reproduce :func:`assign_inverse_frequency_weights` and
    :func:`assign_sqrt_inverse_frequency_weights`. With ``outcomes`` each
    outcome's weights sum to its own count ``n_y``,

        w_i = n_y * u_i / sum_{j: y_j = y} u_j,    u_i = n_cell(i) ** -alpha,

    so the weighted case fraction equals the observed one while cells are
    rebalanced within each outcome: at ``alpha=1`` every observed cell of an
    outcome has the same total, at ``alpha=0.5`` totals are proportional to
    the square roots of the cell counts. ``alpha=0`` returns unit weights.
    Absent cells stay absent; nothing is imputed.

    Raises
    ------
    ValueError
        If ``alpha`` is negative or not finite, ``strata`` is empty or not
        one-dimensional, or ``outcomes`` is misaligned, not binary 0/1, or
        lacks one of the two classes.
    """
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError(f"alpha must be finite and non-negative, got {alpha}.")
    strata = np.asarray(strata)
    if strata.ndim != 1 or strata.size == 0:
        raise ValueError("strata must be a non-empty one-dimensional array.")

    if outcomes is None:
        cells = strata
        normalizing_groups = np.zeros(len(strata), dtype=int)
    else:
        outcomes = np.asarray(outcomes).ravel()
        if outcomes.shape != strata.shape:
            raise ValueError(
                f"outcomes has {outcomes.size} values but strata has {strata.size}."
            )
        if not np.isin(outcomes, (0, 1)).all():
            raise ValueError("outcomes must be encoded as 0 and 1.")
        if np.unique(outcomes).size != 2:
            raise ValueError("Outcome-preserving weights need both outcome classes.")
        _, cells = np.unique(
            np.column_stack([outcomes, strata]), axis=0, return_inverse=True
        )
        cells = cells.ravel()
        normalizing_groups = outcomes.astype(int)

    _, cell_index, cell_counts = np.unique(
        cells, return_inverse=True, return_counts=True
    )
    raw = cell_counts[cell_index.ravel()].astype(float) ** -alpha
    weights = np.empty_like(raw)
    for group in np.unique(normalizing_groups):
        mask = normalizing_groups == group
        weights[mask] = raw[mask] * (mask.sum() / raw[mask].sum())
    return weights


OUTCOME_PRESERVING_SCHEMES = {
    "inverse_outcome_preserved": 1.0,
    "sqrt_inverse_outcome_preserved": 0.5,
}
"""Schemes normalized within each outcome, mapped to their exponent ``alpha``."""

WEIGHT_SCHEMES = {
    "inverse": assign_inverse_frequency_weights,
    "sqrt_inverse": assign_sqrt_inverse_frequency_weights,
    **{
        scheme: partial(assign_power_inverse_frequency_weights, alpha=alpha)
        for scheme, alpha in OUTCOME_PRESERVING_SCHEMES.items()
    },
}

WEIGHT_STRATEGIES = {
    "none": None,
    "disease_age_sex_equalized": "inverse",
    "disease_age_sex_sqrt": "sqrt_inverse",
    "disease_age_sex_equalized_outcome_preserved": "inverse_outcome_preserved",
    "disease_age_sex_sqrt_outcome_preserved": "sqrt_inverse_outcome_preserved",
}
"""Training-loss weighting strategies, keyed by their ``weight_strategy``
assessment label and mapped to a ``WEIGHT_SCHEMES`` entry. Every weighted
strategy stratifies on disease, age group, and sex; ``'none'`` is the
unweighted fit, which targets the observed development population. The
``_outcome_preserved`` strategies rebalance demographic cells within each
outcome while keeping the observed case and control loss totals."""

WEIGHT_NORMALIZATION = {
    strategy: (
        None
        if scheme is None
        else "within_outcome"
        if scheme in OUTCOME_PRESERVING_SCHEMES
        else "global"
    )
    for strategy, scheme in WEIGHT_STRATEGIES.items()
}
"""How each strategy's weights are normalized: ``'global'`` (sum to the
training size), ``'within_outcome'`` (sum to each outcome's count), or
``None`` for the unweighted fit."""

WEIGHT_STRATA_COMPONENTS = ("age_sex", "label")


def validate_weight_strategy(weight_strategy):
    """Raise ``ValueError`` unless ``weight_strategy`` is in ``WEIGHT_STRATEGIES``."""
    if weight_strategy not in WEIGHT_STRATEGIES:
        raise ValueError(
            f"Unsupported weight_strategy {weight_strategy!r}; "
            f"choose from {sorted(WEIGHT_STRATEGIES)}."
        )


def build_weight_strata(Z_bin, y=None, components=None):
    """Construct modular stratum IDs for weighting strategies.

    Parameters
    ----------
    Z_bin : array-like, shape (n_samples, 2)
        Encoded demographic covariates [Sex, Age_bin].
    y : array-like, optional
        Label vector. Required when using the "label" component.
    components : sequence of str, optional
        Ordered components to include when building strata. Supported values:
        - "age_sex": use age-sex strata (default)
        - "label": include class labels to capture prevalence

    Returns
    -------
    numpy.ndarray
        Integer stratum IDs spanning the Cartesian product of all components.
    """
    if components is None:
        components = ("age_sex",)
    if isinstance(components, str):
        components = (components,)

    component_arrays = []
    component_bases = []

    def _encode(values):
        values = np.asarray(values)
        unique_vals, inverse = np.unique(values, return_inverse=True)
        return inverse, len(unique_vals)

    for component in components:
        if component == "age_sex":
            age_bin, sex = extract_age_sex_from_Z(Z_bin)
            values, base = _encode(assign_age_sex_strata(age_bin, sex))
        elif component == "label":
            if y is None:
                raise ValueError("y must be provided when components include 'label'.")
            values, base = _encode(np.asarray(y).ravel())
        else:
            raise ValueError(f"Unsupported component '{component}'.")

        component_arrays.append(values)
        component_bases.append(base)

    strata = component_arrays[0]
    for values, base in zip(component_arrays[1:], component_bases[1:], strict=True):
        if base == 0:
            continue
        strata = strata * base + values

    return strata


def compute_sample_weights(Z_bin, y=None, components=None, scheme="inverse"):
    """
    Compute sample weights based on age-sex strata.

    Works with compact Z_bin format (n_samples, 2) where:
    - Column 0: Sex (0 or 1)
    - Column 1: Age bin (0, 1, 2, ...)

    Parameters
    ----------
    Z_bin : array-like, shape (n_samples, 2)
        Binary encoded covariates [Sex, Age_bin]
    y : array-like, optional
        Label vector. Required when including the "label" component.
    components : sequence of str, optional
        Weighting components to include (default: ("age_sex",)).
    scheme : str, optional
        A ``WEIGHT_SCHEMES`` key. ``'inverse'`` (default, unchanged behavior)
        fully equalizes total weight mass across strata. ``'sqrt_inverse'``
        is the milder alternative: it reduces imbalance without letting the
        smallest strata dominate the loss as strongly. The
        ``OUTCOME_PRESERVING_SCHEMES`` apply the same exponents but normalize
        within each outcome of ``y`` (see
        :func:`assign_power_inverse_frequency_weights`).

    Returns
    -------
    weights : numpy array
        Sample weights for each sample

    Raises
    ------
    ValueError
        If ``scheme`` is not one of ``WEIGHT_SCHEMES``, or an
        outcome-preserving scheme is requested without ``y``.
    """
    if scheme not in WEIGHT_SCHEMES:
        raise ValueError(
            f"Unsupported weighting scheme '{scheme}'; choose from {sorted(WEIGHT_SCHEMES)}."
        )
    strata = build_weight_strata(Z_bin, y=y, components=components)
    if scheme in OUTCOME_PRESERVING_SCHEMES:
        if y is None:
            raise ValueError(f"Weighting scheme '{scheme}' requires y.")
        return WEIGHT_SCHEMES[scheme](strata, outcomes=y)
    return WEIGHT_SCHEMES[scheme](strata)


def compute_effective_sample_size(weights):
    """Return Kish's effective sample size for a weight vector.

    ``ESS = (sum(w))^2 / sum(w^2)``. Equals the sample count when every
    weight is equal, and shrinks as weights become more unequal -- the
    sample size an unweighted fit would need to match the precision of the
    weighted one.

    Raises
    ------
    ValueError
        If ``weights`` is empty or every weight is zero.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.size == 0:
        raise ValueError("compute_effective_sample_size: weights is empty.")
    sum_sq = float(np.sum(weights**2))
    if sum_sq <= 0:
        raise ValueError(
            "compute_effective_sample_size: sum of squared weights is zero."
        )
    return float(np.sum(weights)) ** 2 / sum_sq


def summarize_weight_distribution(weights, group_labels=None):
    """Summarize a fitted weight vector for reporting alongside a weighted fit.

    Parameters
    ----------
    weights : array-like
        Sample weights, one per participant.
    group_labels : array-like, optional
        Group identifier per participant (for example a disease-age-sex
        stratum, or the outcome class). When provided, the total weight mass
        contributed by each group -- its effective weighted total -- is
        returned alongside its observed (unweighted) count, so a reader can
        see the population each fitted loss function actually represents.

    Returns
    -------
    dict
        ``ess`` (:func:`compute_effective_sample_size`), ``weight_min``,
        ``weight_max``, and, when ``group_labels`` is given,
        ``effective_totals``: a dict mapping each group to
        ``{'n_observed', 'weighted_total'}``.
    """
    weights = np.asarray(weights, dtype=float)
    summary = {
        "ess": compute_effective_sample_size(weights),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
    }

    if group_labels is not None:
        group_labels = np.asarray(group_labels)
        effective_totals = {}
        for group in np.unique(group_labels):
            mask = group_labels == group
            group_key = group.item() if isinstance(group, np.ndarray) else group
            effective_totals[group_key] = {
                "n_observed": int(mask.sum()),
                "weighted_total": float(weights[mask].sum()),
            }
        summary["effective_totals"] = effective_totals

    return summary


@dataclass(frozen=True)
class LocoOuterData:
    """Development and held-out data for one held-out cohort and seed."""

    seed: int
    loco_cohort: str
    train: SplitData
    test_out: SplitData
    age_ranges: list
    cohort_locations: list


def _loco_split(arrays, metadata, suffix):
    X, Z, Z_bin, y, V = arrays
    return SplitData(
        X=X,
        Z=Z,
        Z_bin=Z_bin,
        y=y,
        V=V,
        **{field: metadata[f"{field}_{suffix}"] for field in PARTICIPANT_FIELDS},
    )


def prepare_loco_data_outer(df_sub, coda_cols, loco_cohort, seed) -> LocoOuterData:
    """Prepare outer-loop datasets for a LOCO run.

    Parameters
    ----------
    df_sub : DataFrame
        Cohort-filtered data.
    coda_cols : list
        Names of compositional features.
    loco_cohort : str
        Cohort held out for testing.
    seed : int
        Random seed for reproducibility.
    """
    seed_everything(seed)

    train_data, test_data, metadata = prepare_loco_data(
        df=df_sub,
        coda_cols=coda_cols,
        loco_test_cohort=loco_cohort,
        random_state=seed,
        print_set_sizes=False,
    )
    return LocoOuterData(
        seed=seed,
        loco_cohort=loco_cohort,
        train=_loco_split(train_data, metadata, "train"),
        test_out=_loco_split(test_data, metadata, "test"),
        age_ranges=metadata["age_ranges"],
        cohort_locations=metadata["cohort_locations"],
    )


@dataclass(frozen=True)
class FoldData:
    """Splits and training weights for one inner fold.

    ``splits`` holds the :data:`LOCO_SPLITS`: the fold's training and
    validation portions, its out-of-fold participants (``test_in``), and the
    held-out cohort (``test_out``). ``weight_summary`` describes the training
    weights (all ones when unweighted) by outcome, age group, and sex.
    """

    splits: dict[str, SplitData]
    sample_weights_train: np.ndarray | None
    weight_summary: dict
    validation_stratification_level: str
    validation_stratification_fallback_reason: str | None


def prepare_loco_data_inner(
    outer: LocoOuterData,
    train_idx,
    val_idx,
    fold_idx: int,
    use_full_stratification_inner_cv: bool = True,
    weight_strategy: str = "none",
    val_size_inner: float = 0.10,
) -> FoldData:
    """Assemble fold-specific data for the inner cross-validation loop.

    Parameters
    ----------
    outer : LocoOuterData
        Output of ``prepare_loco_data_outer``.
    train_idx, val_idx : array-like
        Positions in ``outer.train`` of the fold's training portion and of
        its out-of-fold participants.
    fold_idx : int
        Fold counter used for seeding.
    use_full_stratification_inner_cv : bool, default=True
        Stratify the validation split by the richest feasible joint labels
        (see :func:`select_stratification_labels`) rather than disease alone.
    weight_strategy : str, default='none'
        A ``WEIGHT_STRATEGIES`` key. Weights are computed from the final
        training portion only.
    val_size_inner : float, default=0.10
        Validation split proportion for the inner CV fold.

    Raises
    ------
    ValueError
        If ``weight_strategy`` is not in ``WEIGHT_STRATEGIES``.
    """
    validate_weight_strategy(weight_strategy)

    fold_train = outer.train.take(train_idx)
    test_in = outer.train.take(val_idx)

    if use_full_stratification_inner_cv:
        # A stratified train/validation split needs two members per stratum.
        # Small diagnostic comparisons can leave a joint cell with one participant, so relax
        # it with the same deterministic chain as the outer split.
        stratification_labels, validation_stratification = select_stratification_labels(
            fold_train.V, fold_train.y, fold_train.Z_bin, outer.age_ranges, n_folds=2
        )
    else:
        stratification_labels = fold_train.y
        validation_stratification = {
            "level": "disease_only",
            "fallback_reason": "use_full_stratification_inner_cv=False: joint stratification not attempted",
        }

    train, val_in = split_train_validation(
        fold_train,
        test_size=val_size_inner,
        stratify_by=stratification_labels,
        random_state=outer.seed + fold_idx,
    )

    weight_scheme = WEIGHT_STRATEGIES[weight_strategy]
    if weight_scheme is None:
        sample_weights_train = None
        reported_weights = np.ones(len(train))
    else:
        sample_weights_train = compute_sample_weights(
            train.Z_bin,
            y=train.y,
            components=WEIGHT_STRATA_COMPONENTS,
            scheme=weight_scheme,
        )
        reported_weights = sample_weights_train
    weight_groups = [
        f"{outcome}|{age_group}|{sex}"
        for outcome, age_group, sex in zip(
            np.asarray(train.y).ravel(), train.age_group, train.sex, strict=True
        )
    ]

    # No trailing newline: the next print continues this line.
    print(
        f" Fold {fold_idx} sizes | "
        f"Train: {len(train)}, "
        f"Val: {len(val_in)}, "
        f"Test In: {len(test_in)}, "
        f"Test Out: {len(outer.test_out)}",
        end=" ",
        flush=True,
    )

    return FoldData(
        splits={
            "train": train,
            "val_in": val_in,
            "test_in": test_in,
            "test_out": outer.test_out,
        },
        sample_weights_train=sample_weights_train,
        weight_summary=summarize_weight_distribution(reported_weights, weight_groups),
        validation_stratification_level=validation_stratification["level"],
        validation_stratification_fallback_reason=validation_stratification[
            "fallback_reason"
        ],
    )


def aggregate_loco_results_across_folds_per_seed(fold_results):
    """Stack per-fold outputs into aggregate arrays.

    Parameters
    ----------
    fold_results : list of dict
        Results returned by each fold.

    Returns
    -------
    dict
        Aggregated outputs keyed as in the fold results.

    Raises
    ------
    ValueError
        If a per-participant field cannot be concatenated across folds.
    """
    aggregated = {}

    per_sample_keys = {key for split in LOCO_SPLITS for key in split_result_keys(split)}
    per_fold_object_keys = {"model", "processor"}

    for key in fold_results[0]:
        if key in per_sample_keys:
            arrays = [
                np.asarray(fold_res[key])
                for fold_res in fold_results
                if fold_res.get(key) is not None
            ]

            if arrays:
                try:
                    aggregated[key] = np.concatenate(arrays, axis=0)
                except ValueError as exc:
                    raise ValueError(
                        f"Cannot concatenate {key!r} across folds: {exc}"
                    ) from exc
            else:
                aggregated[key] = None
        elif key in per_fold_object_keys:
            aggregated[key] = [fold_res[key] for fold_res in fold_results]
        else:
            # Constant across folds: any fold's value is representative.
            aggregated[key] = fold_results[0][key]

    return aggregated


def process_one_loco_run(
    df,
    feature_cols,
    cohort,
    seed,
    processor,
    model_keys,
    model_parameters,
    n_folds,
    use_full_stratification_inner_cv=True,
    weight_strategy="none",
    predictor_set="gp_demographic",
    val_size_inner=0.10,
):
    """Execute one LOCO experiment for a cohort and seed.

    Parameters
    ----------
    df : DataFrame
        Source data for the experiment.
    feature_cols : list
        Names of feature columns.
    cohort : str
        Cohort held out for testing.
    seed : int
        Random seed for reproducibility.
    processor : transformer
        Preprocessing object applied before modelling.
    model_keys : list
        Identifiers for the estimators to train.
    model_parameters : dict
        Parameter grids keyed by model identifier.
    n_folds : int
        Number of inner cross-validation folds.
    use_full_stratification_inner_cv : bool, default=True
        Governs both inner splits. When True, the outer fold split (this
        function's ``StratifiedKFold``) uses the richest feasible joint
        stratification via :func:`select_stratification_labels`, falling back
        deterministically when a joint cell is smaller than ``n_folds``; and
        the fold-training-to-validation split inside
        :func:`prepare_loco_data_inner` uses the same chain with a floor of
        two members per stratum. When False, both splits stratify by disease
        only.
    weight_strategy : str, default='none'
        A ``WEIGHT_STRATEGIES`` key for the training loss.
    predictor_set : {'gp', 'demographic', 'gp_demographic'}, default='gp_demographic'
        Features passed to the estimators. With ``'demographic'`` the GP
        ``processor`` is not used, so the result is the same for every
        processor.
    val_size_inner : float, default=0.10
        Validation split proportion for the inner CV fold.

    Returns
    -------
    tuple
        Cohort name, seed, and aggregated results by model. Each model's
        result dict also carries ``stratification_level``,
        ``stratification_fallback_reason``, and
        ``stratification_min_cell_count``, describing which level this run's
        outer fold split actually used, ``validation_stratification_levels``,
        the level each fold's validation split used, ``predictor_set`` and
        ``weight_strategy``, and ``weight_summaries``, one
        :func:`summarize_weight_distribution` dict per fold.

    Raises
    ------
    ValueError
        If ``weight_strategy`` or ``predictor_set`` is not recognized.
    """
    validate_weight_strategy(weight_strategy)
    validate_predictor_set(predictor_set)
    print(f"  Starting cohort={cohort}, seed={seed}")

    if weight_strategy != "none":
        print(f"     Sample weighting ENABLED - {weight_strategy}")

    outer = prepare_loco_data_outer(
        df_sub=df, coda_cols=feature_cols, loco_cohort=cohort, seed=seed
    )

    if use_full_stratification_inner_cv:
        outer_stratification_labels, stratification_info = select_stratification_labels(
            outer.train.V, outer.train.y, outer.train.Z_bin, outer.age_ranges, n_folds
        )
    else:
        outer_stratification_labels = outer.train.y
        stratification_info = {
            "level": "disease_only",
            "n_strata": len(np.unique(outer.train.y)),
            "min_cell_count": int(
                min(Counter(np.asarray(outer.train.y).tolist()).values())
            ),
            "fallback_reason": "use_full_stratification_inner_cv=False: joint stratification not attempted",
        }

    if stratification_info["fallback_reason"]:
        print(f"     Outer inner-CV split: {stratification_info['fallback_reason']}")
    else:
        print(
            f"     Outer inner-CV split stratified by 'joint' (cohort-age-sex-disease): "
            f"{stratification_info['n_strata']} strata, min cell count "
            f"{stratification_info['min_cell_count']}"
        )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    estimators = make_estimators(model_parameters, seed, model_keys=model_keys)
    fold_results = {model_key: [] for model_key in estimators}
    validation_stratification_levels = []
    weight_summaries = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(outer.train.X, outer_stratification_labels), start=1
    ):
        print(f"    - Fold {fold_idx}/{n_folds}")

        fold = prepare_loco_data_inner(
            outer,
            train_idx,
            val_idx,
            fold_idx,
            use_full_stratification_inner_cv=use_full_stratification_inner_cv,
            weight_strategy=weight_strategy,
            val_size_inner=val_size_inner,
        )
        validation_stratification_levels.append(fold.validation_stratification_level)
        weight_summaries.append(fold.weight_summary)
        if fold.validation_stratification_fallback_reason:
            print(
                f"(validation split: {fold.validation_stratification_fallback_reason})",
                end=" ",
            )

        # Share one independently fitted preprocessor across fold estimators.
        prepared = preprocess_fold_data(
            safe_clone(processor),
            fold.splits,
            seed,
            predictor_set=predictor_set,
            sample_weights_train=fold.sample_weights_train,
        )

        # Fit an independent estimator for each fold.
        for model_key, estimator in estimators.items():
            result = fit_pipeline_experiment(prepared, safe_clone(estimator), seed)
            # Retain fold membership for fold-averaged metrics.
            for name, split in fold.splits.items():
                result[f"{name}_fold_id"] = np.full(len(split), fold_idx, dtype=int)
            fold_results[model_key].append(result)

    aggregated = {
        model_key: aggregate_loco_results_across_folds_per_seed(fold_results[model_key])
        for model_key in fold_results
    }

    for model_key in aggregated:
        aggregated[model_key]["seed"] = seed
        aggregated[model_key]["loco_cohort"] = cohort
        aggregated[model_key]["age_ranges"] = outer.age_ranges
        aggregated[model_key]["cohort_locations"] = outer.cohort_locations
        aggregated[model_key]["stratification_level"] = stratification_info["level"]
        aggregated[model_key]["stratification_fallback_reason"] = stratification_info[
            "fallback_reason"
        ]
        aggregated[model_key]["stratification_min_cell_count"] = stratification_info[
            "min_cell_count"
        ]
        aggregated[model_key]["validation_stratification_levels"] = tuple(
            validation_stratification_levels
        )
        aggregated[model_key]["predictor_set"] = predictor_set
        aggregated[model_key]["weight_strategy"] = weight_strategy
        aggregated[model_key]["weight_summaries"] = tuple(weight_summaries)

    return cohort, seed, aggregated


def validate_loco_config(
    scaled_procs,
    model_keys,
    model_parameters,
    pipeline_keys,
    loco_test_cohorts,
    selected_seeds,
    verbose=True,
):
    """Check the estimator/preprocessor/pipeline configuration before running.

    Catches config drift that would otherwise surface as silently missing
    results downstream: a selected model with no hyperparameters, or
    ``pipeline_keys`` left stale after ``model_keys``/``scaled_procs`` changed.
    Pipeline keys are compared as a set, since ordering carries no meaning.

    Raises
    ------
    ValueError
        If any check fails, listing every problem found.
    """
    model_keys = list(model_keys)
    processor_names = list(scaled_procs)
    pipeline_keys = list(pipeline_keys)
    problems = []

    for name, values in (
        ("model_keys", model_keys),
        ("scaled_procs", processor_names),
        ("pipeline_keys", pipeline_keys),
        ("loco_test_cohorts", list(loco_test_cohorts)),
        ("selected_seeds", list(selected_seeds)),
    ):
        if not values:
            problems.append(f"{name} is empty.")
        duplicates = sorted({v for v in values if values.count(v) > 1})
        if duplicates:
            problems.append(f"{name} contains duplicates: {duplicates}.")

    missing_params = sorted(k for k in model_keys if k not in model_parameters)
    if missing_params:
        problems.append(f"model_parameters has no entry for model(s) {missing_params}.")

    if model_keys and processor_names:
        expected = {f"{m}+{p}" for p in processor_names for m in model_keys}
        actual = set(pipeline_keys)
        if expected != actual:
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            detail = []
            if missing:
                detail.append(f"missing {missing}")
            if unexpected:
                detail.append(f"unexpected {unexpected}")
            problems.append(
                "pipeline_keys does not match model_keys x scaled_procs ("
                + "; ".join(detail)
                + "). Rebuild it as [f'{m}+{p}' for p in PROCESSOR_KEYS for m in MODEL_KEYS]."
            )

    if problems:
        raise ValueError(
            "LOCO configuration is invalid:\n  - " + "\n  - ".join(problems)
        )

    if verbose:
        print(
            f" Config valid: {len(model_keys)} model(s) x {len(processor_names)} "
            f"preprocessor(s) = {len(pipeline_keys)} pipeline(s); "
            f"{len(list(loco_test_cohorts))} cohort(s) x {len(list(selected_seeds))} seed(s)"
        )


def run_loco_cv(
    df,
    feature_cols,
    loco_test_cohorts,
    selected_seeds,
    scaled_procs,
    model_keys,
    model_parameters,
    pipeline_keys,
    n_folds=5,
    n_jobs=1,
    backend="loky",
    use_full_stratification_inner_cv=True,
    weight_strategy="none",
    predictor_set="gp_demographic",
    val_size_inner=0.10,
    validate=True,
):
    """
    Run LOCO cross-validation across cohorts, seeds, and preprocessors.

    The full (preprocessor, cohort, seed) task grid is flattened into a
    single ``joblib.Parallel`` call, scaling from ``n_jobs=1`` (sequential,
    in-process) up to however many cores are available. Each task pins its
    own BLAS/XGBoost threading to 1 for bit-identical reproducibility
    regardless of ``n_jobs`` (see the ``threadpool_limits`` call below).

    Parameters
    ----------
    df : DataFrame
        Full dataset with features and targets.
    feature_cols : list
        Feature column names to include.
    loco_test_cohorts : list
        Cohorts to hold out during LOCO evaluation.
    selected_seeds : list
        Seeds applied for reproducibility.
    scaled_procs : dict
        Mapping from preprocessor name to transformer.
    model_keys : list
        Identifiers of estimators to evaluate.
    model_parameters : dict
        Parameters for each estimator.
    pipeline_keys : list
        Flattened keys combining model and preprocessor.
    n_folds : int, default=5
        Number of inner cross-validation folds.
    n_jobs : int, default=1
        Number of parallel tasks (preprocessor x cohort x seed) to run.
        1 runs sequentially in-process.
    backend : str, default="loky"
        Joblib backend used when running in parallel.
    weight_strategy : str, default='none'
        A ``WEIGHT_STRATEGIES`` key for the training loss. ``'none'`` is the
        unweighted fit.
    predictor_set : {'gp', 'demographic', 'gp_demographic'}, default='gp_demographic'
        Features passed to the estimators. Splits depend only on the cohort
        and seed, so runs that differ only in ``predictor_set`` or
        ``weight_strategy`` share every split and can be compared pairwise.
    val_size_inner : float, default=0.10
        Validation split proportion for the inner CV fold.
    validate : bool, default=True
        Check the model/preprocessor/pipeline configuration up front via
        ``validate_loco_config`` and report the result.

    Returns
    -------
    dict
        ``{"raw": {cohort: {pipeline_key: [per-seed result dict, ...]}}}``,
        with seeds in ``selected_seeds`` order.

    Raises
    ------
    ValueError
        If ``weight_strategy`` or ``predictor_set`` is not recognized, or the
        configuration fails ``validate_loco_config``.
    """
    validate_weight_strategy(weight_strategy)
    validate_predictor_set(predictor_set)
    if validate:
        validate_loco_config(
            scaled_procs=scaled_procs,
            model_keys=model_keys,
            model_parameters=model_parameters,
            pipeline_keys=pipeline_keys,
            loco_test_cohorts=loco_test_cohorts,
            selected_seeds=selected_seeds,
        )

    raw = {cohort: {key: [] for key in pipeline_keys} for cohort in loco_test_cohorts}

    def _run_one(proc_name, processor, cohort, seed):
        # Pin to 1 thread: multi-threaded BLAS reductions aren't bit-identical
        # across thread counts, so this keeps each seed's result independent
        # of n_jobs or machine core count.
        with threadpool_limits(limits=1):
            processor_local = safe_clone(processor)
            _, _, aggregated = process_one_loco_run(
                df=df,
                feature_cols=feature_cols,
                cohort=cohort,
                seed=seed,
                processor=processor_local,
                model_keys=model_keys,
                model_parameters=model_parameters,
                n_folds=n_folds,
                use_full_stratification_inner_cv=use_full_stratification_inner_cv,
                weight_strategy=weight_strategy,
                predictor_set=predictor_set,
                val_size_inner=val_size_inner,
            )
        return proc_name, cohort, seed, aggregated

    tasks = [
        (proc_name, cohort, seed)
        for proc_name in scaled_procs
        for cohort in loco_test_cohorts
        for seed in selected_seeds
    ]
    mode = "sequentially" if n_jobs == 1 else f"in parallel (n_jobs={n_jobs})"
    print(
        f" Processing {len(tasks)} tasks {mode} "
        f"({len(scaled_procs)} preprocessors x {len(loco_test_cohorts)} cohorts "
        f"x {len(selected_seeds)} seeds)..."
    )

    results = Parallel(n_jobs=n_jobs, backend=backend)(
        delayed(_run_one)(proc_name, scaled_procs[proc_name], cohort, seed)
        for proc_name, cohort, seed in tasks
    )

    for proc_name, cohort, seed, aggregated in results:
        for model_key in model_keys:
            raw[cohort][f"{model_key}+{proc_name}"].append(aggregated[model_key])
        print(f"  Done preprocessor={proc_name}, cohort={cohort}, seed={seed}")

    return {"raw": raw}
