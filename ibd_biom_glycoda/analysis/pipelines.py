"""
@author: Kostis Flevaris
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from ibd_biom_glycoda.analysis.association import compute_logratio_balance
from ibd_biom_glycoda.data.glycan_traits import (
    AGALACTOSYLATED_PEAKS,
    GALACTOSYLATED_PEAKS,
)
from ibd_biom_glycoda.data.splits import SplitData
from ibd_biom_glycoda.utils.helpers import seed_everything

PREDICTOR_SETS = ("demographic", "gp", "gp_demographic")
"""Predictor sets for the matched ablation: age and sex only, glycan peaks
only, or both. The labels match the ``predictor_set`` assessment column."""

SEX_GALACTOSYLATION_PREDICTOR_SET = "gp_demographic_sex_galactosylation"
"""GP+demographic features plus one sex-by-galactosylation interaction."""

EXTENDED_PREDICTOR_SETS = (SEX_GALACTOSYLATION_PREDICTOR_SET,)
"""Predictor sets outside the ablation grid. Each is fitted only where its
comparison has been declared, so it is not part of ``PREDICTOR_SETS``."""


def validate_predictor_set(predictor_set):
    """Raise ``ValueError`` unless ``predictor_set`` is a registered predictor set."""
    known = (*PREDICTOR_SETS, *EXTENDED_PREDICTOR_SETS)
    if predictor_set not in known:
        raise ValueError(
            f"Unsupported predictor_set {predictor_set!r}; choose from {known}."
        )


def _standardize_with_training_statistics(values, name):
    train = values["train"]
    mean, sd = float(np.mean(train)), float(np.std(train, ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError(f"{name} has no variation in the training split.")
    return {split: (split_values - mean) / sd for split, split_values in values.items()}


def sex_galactosylation_interaction(X_by_split, Z_by_split):
    """Return the female-by-galactosylation interaction column for each split.

    The agalactosylated-versus-galactosylated balance (the association
    module's peak groups) is computed from each split's raw GP abundances and
    standardized with the training split's mean and SD. It is multiplied by
    the female indicator, column 0 of ``Z`` (1 = F, 0 = M), and the product is
    standardized again with training statistics, so the column enters the
    penalized fit on the scale of the other features. Only the training split
    sets any statistic. With the balance's main effect carried by the GP
    features, the column lets the galactosylation slope differ for women.

    Parameters
    ----------
    X_by_split : dict
        Raw GP abundances (DataFrames with peak columns) keyed by split, with
        a ``'train'`` entry.
    Z_by_split : dict
        Covariate matrices keyed by the same splits; column 0 is recorded sex.

    Returns
    -------
    dict
        One ``(n, 1)`` array per split.

    Raises
    ------
    TypeError
        If a GP split has no peak column names.
    ValueError
        If the sex column is not 0/1, or the balance or the product does not
        vary in the training split.
    """
    balances = {}
    female = {}
    for split, X in X_by_split.items():
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "The interaction needs GP abundances with peak column names."
            )
        balances[split] = compute_logratio_balance(
            X, AGALACTOSYLATED_PEAKS, GALACTOSYLATED_PEAKS
        ).to_numpy(dtype=float)
        sex = np.asarray(Z_by_split[split], dtype=float)[:, 0]
        if not np.isin(sex, (0.0, 1.0)).all():
            raise ValueError("Column 0 of Z must be the 0/1 sex indicator.")
        female[split] = sex
    standardized = _standardize_with_training_statistics(
        balances, "The galactosylation balance"
    )
    products = {split: female[split] * standardized[split] for split in standardized}
    interaction = _standardize_with_training_statistics(products, "The interaction")
    return {split: values.reshape(-1, 1) for split, values in interaction.items()}


PARTICIPANT_FIELDS = ("participant_id", "age", "age_group", "sex")
"""Unscaled evaluation metadata carried into the results for every split."""


def split_result_keys(split: str) -> tuple[str, ...]:
    """Return the result keys holding one entry per participant of ``split``.

    These flat keys are the result contract read by the evaluation modules.
    ``{split}_fold_id`` is added by ``loco_cv.process_one_loco_run``.
    """
    return (
        f"{split}_true",
        f"{split}_pred",
        f"{split}_fold_id",
        f"Z_{split}_bin",
        f"V_{split}",
        *(f"{field}_{split}" for field in PARTICIPANT_FIELDS),
    )


@dataclass(frozen=True)
class PreparedFold:
    """One fold's splits and the feature matrices its estimators are fitted on.

    ``features`` holds one array per split. ``preprocessor`` is the fitted GP
    preprocessor, or ``None`` for the demographic predictor set.
    """

    splits: Mapping[str, SplitData]
    features: dict[str, np.ndarray]
    preprocessor: Any
    sample_weights_train: np.ndarray | None


def build_results_dict(
    estimator: Any,
    preprocessor: Any,
    splits: Mapping[str, SplitData],
    predictions: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """
    Collect a fitted fold's model, predictions, and per-split metadata.

    Returns
    -------
    dict
        The :func:`split_result_keys` of every split except ``fold_id``, plus
        ``model``, ``processor``, and the held-out inputs ``X_test_out`` and
        ``Z_test_out``.
    """
    result: dict[str, Any] = {"model": estimator, "processor": preprocessor}
    for name, split in splits.items():
        result[f"{name}_true"] = np.array(split.y)
        result[f"{name}_pred"] = np.array(predictions[name])
        result[f"Z_{name}_bin"] = split.Z_bin
        result[f"V_{name}"] = split.V
        for field in PARTICIPANT_FIELDS:
            result[f"{field}_{name}"] = np.asarray(getattr(split, field))
    # Held-out inputs, so the fitted fold can re-predict perturbed
    # compositions. Every fold shares the same objects; nothing is copied.
    result["X_test_out"] = splits["test_out"].X
    result["Z_test_out"] = splits["test_out"].Z
    return result


def _as_array(values: Any) -> np.ndarray:
    return values.to_numpy() if hasattr(values, "to_numpy") else np.asarray(values)


def preprocess_fold_data(
    preprocessor: Any,
    splits: Mapping[str, SplitData],
    seed: int,
    predictor_set: str = "gp_demographic",
    sample_weights_train: np.ndarray | None = None,
) -> PreparedFold:
    """
    Build one fold's estimator features, for reuse across estimators.

    Parameters
    ----------
    preprocessor : transformer
        GP preprocessor, fitted here on the training split's ``X``.
    splits : mapping of str to SplitData
        The fold's splits, including ``'train'``.
    seed : int
        Random seed applied before fitting the preprocessor.
    predictor_set : str, default='gp_demographic'
        Features passed to the estimator: one of ``PREDICTOR_SETS`` or
        ``EXTENDED_PREDICTOR_SETS``. ``'demographic'`` uses age and sex
        alone, so ``preprocessor`` is neither fitted nor applied.
        ``SEX_GALACTOSYLATION_PREDICTOR_SET`` appends
        :func:`sex_galactosylation_interaction` to the GP+demographic features.
    sample_weights_train : array-like, optional
        Training weights, or ``None`` for an unweighted fit.

    Raises
    ------
    ValueError
        If ``predictor_set`` is not registered.
    """
    validate_predictor_set(predictor_set)
    seed_everything(seed)

    if predictor_set == "demographic":
        # The GP preprocessor is irrelevant here; fitting it could only
        # consume random state and change nothing the estimator sees.
        features = {
            name: np.asarray(split.Z, dtype=float) for name, split in splits.items()
        }
        return PreparedFold(splits, features, None, sample_weights_train)

    preprocessor.fit(splits["train"].X)
    # Pass arrays to estimators to avoid invalid pandas feature names.
    features = {
        name: _as_array(preprocessor.transform(split.X))
        for name, split in splits.items()
    }

    if predictor_set in ("gp_demographic", SEX_GALACTOSYLATION_PREDICTOR_SET):
        features = {
            name: np.concatenate([features[name], split.Z], axis=1)
            for name, split in splits.items()
        }

    if predictor_set == SEX_GALACTOSYLATION_PREDICTOR_SET:
        interaction = sex_galactosylation_interaction(
            {name: split.X for name, split in splits.items()},
            {name: split.Z for name, split in splits.items()},
        )
        features = {
            name: np.concatenate([features[name], interaction[name]], axis=1)
            for name in features
        }

    return PreparedFold(splits, features, preprocessor, sample_weights_train)


def _fit_and_predict(estimator: Any, prepared: PreparedFold) -> dict[str, np.ndarray]:
    features, splits = prepared.features, prepared.splits
    fit_params: dict[str, Any] = {}
    if prepared.sample_weights_train is not None:
        fit_params["sample_weight"] = prepared.sample_weights_train
    if isinstance(estimator, XGBClassifier):
        # eval_set enables XGBoost early stopping and training-progress monitoring.
        fit_params["eval_set"] = [
            (features["train"], splits["train"].y),
            (features["val_in"], splits["val_in"].y),
        ]
        fit_params["verbose"] = False
    estimator.fit(features["train"], splits["train"].y, **fit_params)
    return {name: estimator.predict_proba(X) for name, X in features.items()}


def fit_pipeline_experiment(
    prepared: PreparedFold, estimator: Any, seed: int
) -> dict[str, Any]:
    """
    Fit one estimator on a prepared fold and collect its results.

    The estimator is fitted on the training split, with ``val_in`` as
    XGBoost's early-stopping set, and predicts every split.

    Returns
    -------
    dict
        See :func:`build_results_dict`.
    """
    seed_everything(seed)
    predictions = _fit_and_predict(estimator, prepared)
    return build_results_dict(
        estimator, prepared.preprocessor, prepared.splits, predictions
    )


def make_preprocessors(processors, selected_keys=None, with_scaler=True):
    """
    Builds a dict of preprocessors, chaining each with:
      1. The provided processor,
      2. Optional RobustScaler.
    """

    selected = selected_keys
    preprocessors = {}
    for name in selected:
        steps = [
            (name.lower(), processors[name]),
        ]
        if with_scaler:
            steps.append(("scaler", RobustScaler()))
        prep = Pipeline(steps)
        preprocessors[name] = prep

    return preprocessors


def make_estimators(parameters, seed, model_keys=None):
    """Instantiate estimators for the configured experiment suite.

    Parameters
    ----------
    parameters : dict
        Hyperparameters keyed by model identifier. Only the keys selected by
        `model_keys` need to be present.
    seed : int
        Random seed forwarded to estimators.
    model_keys : iterable of str, optional
        Which estimators to build. Defaults to every recognized model.

    Returns
    -------
    dict
        Estimators keyed by identifier.
    """
    builders = {
        "LR": lambda: LogisticRegression(**parameters["LR"], random_state=seed),
        # n_jobs=1 overrides any caller value: a reproducibility pin, since
        # threaded BLAS/XGBoost reductions are not bit-identical across thread counts.
        "XB": lambda: XGBClassifier(
            **{**parameters["XB"], "n_jobs": 1}, random_state=seed
        ),
    }

    selected_keys = list(model_keys) if model_keys is not None else list(builders)
    unknown = [key for key in selected_keys if key not in builders]
    if unknown:
        raise ValueError(
            f"Unknown model key(s) {unknown}; supported keys are {sorted(builders)}."
        )

    return {key: builders[key]() for key in selected_keys}
