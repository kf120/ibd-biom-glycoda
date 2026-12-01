"""Tests for preprocessing, fitting, and estimator construction."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from ibd_biom_glycoda.analysis.association import compute_logratio_balance
from ibd_biom_glycoda.analysis.pipelines import (
    PREDICTOR_SETS,
    SEX_GALACTOSYLATION_PREDICTOR_SET,
    build_results_dict,
    fit_pipeline_experiment,
    make_estimators,
    preprocess_fold_data,
    sex_galactosylation_interaction,
    split_result_keys,
    validate_predictor_set,
)
from ibd_biom_glycoda.data.glycan_traits import (
    AGALACTOSYLATED_PEAKS,
    GALACTOSYLATED_PEAKS,
)
from ibd_biom_glycoda.data.splits import LOCO_SPLITS, SplitData


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def _make_split(rng, n, n_features=5, n_cohorts=2):
    age = rng.integers(18, 75, size=n)
    return SplitData(
        X=rng.normal(size=(n, n_features)),
        Z=rng.normal(size=(n, 2)),
        Z_bin=np.column_stack([rng.integers(0, 2, size=n), rng.integers(0, 2, size=n)]),
        y=rng.integers(0, 2, size=n),
        V=np.eye(n_cohorts)[rng.integers(0, n_cohorts, size=n)],
        participant_id=np.array([f"p{i}" for i in range(n)]),
        age=age,
        age_group=np.where(age < 40, "<40", ">40"),
        sex=np.where(rng.integers(0, 2, size=n) == 0, "M", "F"),
    )


def _make_splits(rng, sizes=(60, 10, 10, 10)):
    splits = {
        name: _make_split(rng, n) for name, n in zip(LOCO_SPLITS, sizes, strict=True)
    }
    # LogisticRegression needs both classes in the training fold.
    splits["train"].y[:2] = [0, 1]
    return splits


@pytest.fixture
def splits(rng):
    return _make_splits(rng)


class _CountingScaler(BaseEstimator, TransformerMixin):
    """RobustScaler-like passthrough that counts fit() calls, to verify
    preprocessing runs once per fold rather than once per estimator."""

    def __init__(self):
        self.fit_calls = 0

    def fit(self, X, y=None):
        self.fit_calls += 1
        self._mean = np.mean(X, axis=0)
        return self

    def transform(self, X, y=None):
        return X - self._mean


class TestBuildResultsDict:
    @staticmethod
    def _build(rng, estimator=None, preprocessor=None):
        splits = _make_splits(rng, sizes=(20, 5, 5, 5))
        predictions = {
            name: rng.uniform(size=(len(split), 2)) for name, split in splits.items()
        }
        return (
            splits,
            predictions,
            build_results_dict(estimator, preprocessor, splits, predictions),
        )

    def test_carries_every_per_participant_key_except_the_fold_id(self, rng):
        """The keys fold aggregation concatenates are the keys a fit produces."""
        _, _, result = self._build(rng)

        for split in LOCO_SPLITS:
            expected = set(split_result_keys(split)) - {f"{split}_fold_id"}
            assert expected <= set(result)

    def test_copies_each_split_into_its_flat_keys(self, rng):
        splits, predictions, result = self._build(rng)

        for name, split in splits.items():
            np.testing.assert_array_equal(result[f"{name}_true"], split.y)
            np.testing.assert_array_equal(result[f"{name}_pred"], predictions[name])
            np.testing.assert_array_equal(result[f"Z_{name}_bin"], split.Z_bin)
            np.testing.assert_array_equal(result[f"V_{name}"], split.V)
            for field in ("participant_id", "age", "age_group", "sex"):
                np.testing.assert_array_equal(
                    result[f"{field}_{name}"], getattr(split, field)
                )

    def test_does_not_retain_unused_raw_matrices(self, rng):
        _, _, result = self._build(rng)

        for split in ("train", "val_in", "test_in"):
            assert f"X_{split}" not in result
            assert f"Z_{split}" not in result  # continuous Z; Z_{split}_bin is kept
        assert "subgroup_metrics" not in result

    def test_retains_the_fitted_model_and_processor(self, rng):
        sentinel_model, sentinel_proc = object(), object()
        _, _, result = self._build(rng, sentinel_model, sentinel_proc)

        assert result["model"] is sentinel_model
        assert result["processor"] is sentinel_proc

    def test_retains_held_out_inputs_by_reference(self, rng):
        """Held-out inputs are kept, uncopied, so perturbations can be re-predicted."""
        splits, _, result = self._build(rng)

        assert result["X_test_out"] is splits["test_out"].X
        assert result["Z_test_out"] is splits["test_out"].Z


class TestPreprocessFoldDataSharedAcrossEstimators:
    """Tests reuse of preprocessed fold data across estimators."""

    def test_preprocessor_fits_once_across_two_estimators(self, splits):
        scaler = _CountingScaler()
        prepared = preprocess_fold_data(scaler, splits, seed=0)

        fit_pipeline_experiment(
            prepared, LogisticRegression(max_iter=1000, random_state=0), seed=0
        )
        fit_pipeline_experiment(
            prepared, LogisticRegression(max_iter=1000, random_state=1), seed=0
        )

        assert scaler.fit_calls == 1

    def test_fit_pipeline_experiment_reseeds_for_deterministic_fits(self, splits):
        """Repeated fits start from identical RNG state."""
        scaler = _CountingScaler()
        prepared = preprocess_fold_data(scaler, splits, seed=0)

        result_a = fit_pipeline_experiment(
            prepared, LogisticRegression(max_iter=1000, random_state=0), seed=0
        )
        result_b = fit_pipeline_experiment(
            prepared, LogisticRegression(max_iter=1000, random_state=0), seed=0
        )

        np.testing.assert_array_equal(
            result_a["test_out_pred"], result_b["test_out_pred"]
        )


class TestPreprocessFoldDataPredictorSets:
    """Each predictor set passes exactly its own features to the estimator."""

    def test_demographic_set_uses_age_and_sex_alone(self, splits):
        scaler = _CountingScaler()
        prepared = preprocess_fold_data(
            scaler, splits, seed=0, predictor_set="demographic"
        )

        assert scaler.fit_calls == 0
        assert prepared.preprocessor is None
        for name, split in splits.items():
            np.testing.assert_array_equal(prepared.features[name], split.Z)

    def test_gp_set_excludes_age_and_sex(self, splits):
        prepared = preprocess_fold_data(
            RobustScaler(), splits, seed=0, predictor_set="gp"
        )

        for name, split in splits.items():
            assert prepared.features[name].shape[1] == split.X.shape[1]

    def test_combined_set_appends_age_and_sex_to_the_peaks(self, splits):
        gp = preprocess_fold_data(RobustScaler(), splits, seed=0, predictor_set="gp")
        combined = preprocess_fold_data(
            RobustScaler(), splits, seed=0, predictor_set="gp_demographic"
        )

        for name, split in splits.items():
            np.testing.assert_array_equal(
                combined.features[name],
                np.concatenate([gp.features[name], split.Z], axis=1),
            )

    def test_combined_set_is_the_default(self, splits):
        default = preprocess_fold_data(RobustScaler(), splits, seed=0)
        combined = preprocess_fold_data(
            RobustScaler(), splits, seed=0, predictor_set="gp_demographic"
        )

        np.testing.assert_array_equal(
            default.features["train"], combined.features["train"]
        )

    def test_rejects_an_unknown_predictor_set(self, splits):
        with pytest.raises(ValueError, match="predictor_set"):
            preprocess_fold_data(RobustScaler(), splits, seed=0, predictor_set="age")

    def test_training_weights_reach_the_fit(self, splits):
        weights = np.linspace(0.5, 1.5, len(splits["train"]))
        prepared = preprocess_fold_data(
            RobustScaler(), splits, seed=0, sample_weights_train=weights
        )

        assert prepared.sample_weights_train is weights


class TestMakeEstimatorsXGBoostThreading:
    """Tests XGBoost thread limits within parallel LOCO runs."""

    def test_xgboost_defaults_to_a_single_thread(self):
        parameters = {"LR": {"max_iter": 1000}, "XB": {"n_estimators": 5}}
        estimators = make_estimators(parameters, seed=0)

        assert isinstance(estimators["XB"], XGBClassifier)
        assert estimators["XB"].n_jobs == 1

    def test_user_supplied_n_jobs_cannot_override_the_reproducibility_pin(self):
        """n_jobs=1 is a reproducibility pin, not a performance default, so it must
        win even when 'XB' params request more threads."""
        parameters = {"LR": {"max_iter": 1000}, "XB": {"n_estimators": 5, "n_jobs": 4}}
        estimators = make_estimators(parameters, seed=0)

        assert estimators["XB"].n_jobs == 1

    def test_logistic_regression_still_gets_configured_params_and_seed(self):
        parameters = {"LR": {"max_iter": 1000, "C": 0.5}, "XB": {"n_estimators": 5}}
        estimators = make_estimators(parameters, seed=7)

        assert estimators["LR"].C == 0.5
        assert estimators["LR"].random_state == 7
        assert estimators["XB"].random_state == 7


class TestMakeEstimatorsSelectiveConstruction:
    """An LR-only run must not require an unused 'XB' entry in parameters,
    and vice versa."""

    def test_model_keys_none_still_builds_every_recognized_model(self):
        parameters = {"LR": {"max_iter": 1000}, "XB": {"n_estimators": 5}}
        estimators = make_estimators(parameters, seed=0)

        assert set(estimators) == {"LR", "XB"}

    def test_selecting_lr_only_does_not_require_xb_parameters(self):
        parameters = {"LR": {"max_iter": 1000, "C": 0.5}}
        estimators = make_estimators(parameters, seed=0, model_keys=["LR"])

        assert set(estimators) == {"LR"}
        assert estimators["LR"].C == 0.5

    def test_selecting_xb_only_does_not_require_lr_parameters(self):
        parameters = {"XB": {"n_estimators": 5}}
        estimators = make_estimators(parameters, seed=0, model_keys=["XB"])

        assert set(estimators) == {"XB"}

    def test_unknown_model_key_raises_a_clear_error(self):
        parameters = {"LR": {"max_iter": 1000}}
        with pytest.raises(ValueError, match="Unknown model key"):
            make_estimators(parameters, seed=0, model_keys=["LR", "RF"])


GP_PEAKS = [
    "GP1_FA1",
    "GP2_A2",
    "GP3_A2B",
    "GP4_FA2",
    "GP5_M5",
    "GP6_FA2B",
    "GP7_A2G1",
    "GP8_FA2_6_G1",
    "GP9_FA2_3_G1",
    "GP10_FA2_6_BG1",
    "GP11_FA2_3_BG1",
    "GP12_A2G2",
    "GP13_A2BG2",
    "GP14_FA2G2",
    "GP15_FA2BG2",
    "GP16_FA2G1S1",
    "GP17_A2G2S1",
    "GP18_FA2G2S1",
    "GP19_FA2BG2S1",
    "GP20__",
    "GP21_A2G2S2",
    "GP22_A2BG2S2",
    "GP23_FA2G2S2",
    "GP24_FA2BG2S2",
]
SPLITS = LOCO_SPLITS


@pytest.fixture
def gp_splits(rng):
    """A fold with positive GP abundances and Z = [sex 0/1, scaled age]."""
    sizes = {"train": 60, "val_in": 12, "test_in": 12, "test_out": 14}
    splits = {}
    for name, n in sizes.items():
        base = _make_split(rng, n)
        sex = np.tile([1.0, 0.0], n // 2)
        splits[name] = SplitData(
            X=pd.DataFrame(
                rng.dirichlet(np.full(len(GP_PEAKS), 4.0), size=n) * 100,
                columns=GP_PEAKS,
                index=[f"{name}{i}" for i in range(n)],
            ),
            Z=np.column_stack([sex, rng.normal(size=n)]),
            Z_bin=np.column_stack([sex.astype(int), rng.integers(0, 2, size=n)]),
            y=np.tile([0, 1, 1, 0], n)[:n],
            V=base.V,
            participant_id=base.participant_id,
            age=base.age,
            age_group=base.age_group,
            sex=np.where(sex == 1, "F", "M"),
        )
    return splits


def _field(splits, name):
    return {split: getattr(splits[split], name) for split in SPLITS}


class TestSexGalactosylationInteraction:
    def test_matches_a_hand_computation(self, gp_splits):
        X, Z = _field(gp_splits, "X"), _field(gp_splits, "Z")

        interaction = sex_galactosylation_interaction(X, Z)

        balance = {
            split: compute_logratio_balance(
                X[split], AGALACTOSYLATED_PEAKS, GALACTOSYLATED_PEAKS
            ).to_numpy()
            for split in SPLITS
        }
        mean, sd = balance["train"].mean(), balance["train"].std(ddof=1)
        product = {
            split: Z[split][:, 0] * (balance[split] - mean) / sd for split in SPLITS
        }
        p_mean, p_sd = product["train"].mean(), product["train"].std(ddof=1)
        for split in SPLITS:
            np.testing.assert_allclose(
                interaction[split][:, 0], (product[split] - p_mean) / p_sd
            )
            assert interaction[split].shape == (len(X[split]), 1)

    def test_only_the_training_split_sets_the_statistics(self, gp_splits):
        X, Z = _field(gp_splits, "X"), _field(gp_splits, "Z")
        original = sex_galactosylation_interaction(X, Z)

        shifted = dict(
            X, test_out=X["test_out"].iloc[::-1].set_axis(X["test_out"].index)
        )
        after = sex_galactosylation_interaction(shifted, Z)

        for split in ("train", "val_in", "test_in"):
            np.testing.assert_array_equal(after[split], original[split])
        assert not np.allclose(after["test_out"], original["test_out"])

    def test_every_man_shares_one_value(self, gp_splits):
        X, Z = _field(gp_splits, "X"), _field(gp_splits, "Z")

        interaction = sex_galactosylation_interaction(X, Z)

        men = np.concatenate([interaction[s][Z[s][:, 0] == 0, 0] for s in SPLITS])
        women = np.concatenate([interaction[s][Z[s][:, 0] == 1, 0] for s in SPLITS])
        assert np.ptp(men) == pytest.approx(0.0, abs=1e-12)
        assert np.ptp(women) > 0

    def test_rejects_invalid_inputs(self, gp_splits):
        X, Z = _field(gp_splits, "X"), _field(gp_splits, "Z")
        with pytest.raises(ValueError, match="0/1 sex"):
            sex_galactosylation_interaction(X, dict(Z, train=Z["train"] * 2))
        with pytest.raises(TypeError, match="peak column names"):
            sex_galactosylation_interaction(dict(X, train=X["train"].to_numpy()), Z)
        constant = dict(
            X, train=pd.DataFrame(1.0, index=X["train"].index, columns=GP_PEAKS)
        )
        with pytest.raises(ValueError, match="no variation"):
            sex_galactosylation_interaction(constant, Z)

    def test_appends_one_column_to_the_gp_demographic_features(self, gp_splits):
        combined = preprocess_fold_data(
            RobustScaler(), gp_splits, seed=0, predictor_set="gp_demographic"
        )
        extended = preprocess_fold_data(
            RobustScaler(),
            gp_splits,
            seed=0,
            predictor_set=SEX_GALACTOSYLATION_PREDICTOR_SET,
        )
        interaction = sex_galactosylation_interaction(
            _field(gp_splits, "X"), _field(gp_splits, "Z")
        )

        for split in SPLITS:
            np.testing.assert_array_equal(
                extended.features[split],
                np.concatenate([combined.features[split], interaction[split]], axis=1),
            )

    def test_is_registered_outside_the_ablation_grid(self):
        assert SEX_GALACTOSYLATION_PREDICTOR_SET not in PREDICTOR_SETS
        assert PREDICTOR_SETS == ("demographic", "gp", "gp_demographic")
        validate_predictor_set(SEX_GALACTOSYLATION_PREDICTOR_SET)


def _fit(
    preprocessor,
    estimator,
    splits,
    predictor_set="gp_demographic",
    seed=0,
    sample_weights_train=None,
):
    prepared = preprocess_fold_data(
        preprocessor,
        splits,
        seed,
        predictor_set=predictor_set,
        sample_weights_train=sample_weights_train,
    )
    return fit_pipeline_experiment(prepared, estimator, seed)


def test_fit_result_drops_unused_diagnostic_fields(splits):
    result = _fit(RobustScaler(), LogisticRegression(max_iter=1000), splits)

    for key in ("feature_dimensions", "groups", "use_sample_weights", "sample_weights"):
        assert key not in result


def test_demographic_predictions_do_not_depend_on_the_gp_preprocessor(splits):
    results = [
        _fit(
            preprocessor,
            LogisticRegression(max_iter=1000, random_state=0),
            splits,
            predictor_set="demographic",
        )
        for preprocessor in (RobustScaler(), _CountingScaler())
    ]

    np.testing.assert_array_equal(
        results[0]["test_out_pred"], results[1]["test_out_pred"]
    )


def test_weighted_and_unweighted_fits_differ(splits):
    weights = np.where(splits["train"].y == 1, 5.0, 1.0)
    unweighted, weighted = (
        _fit(
            RobustScaler(),
            LogisticRegression(max_iter=1000, random_state=0),
            splits,
            sample_weights_train=w,
        )
        for w in (None, weights)
    )

    assert not np.allclose(unweighted["test_out_pred"], weighted["test_out_pred"])
