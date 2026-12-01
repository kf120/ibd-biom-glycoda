"""Tests for prediction components, cloning, and LOCO execution."""

import ast
import contextlib
import inspect
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

from ibd_biom_glycoda.analysis import loco_cv
from ibd_biom_glycoda.analysis.loco_cv import (
    aggregate_loco_results_across_folds_per_seed,
    assign_inverse_frequency_weights,
    assign_sqrt_inverse_frequency_weights,
    compute_effective_sample_size,
    compute_sample_weights,
    safe_clone,
    select_stratification_labels,
    summarize_weight_distribution,
    validate_loco_config,
)
from ibd_biom_glycoda.analysis.pipelines import (
    fit_pipeline_experiment,
    preprocess_fold_data,
)
from ibd_biom_glycoda.data.splits import LOCO_SPLITS, SplitData


@pytest.fixture
def rng():
    return np.random.default_rng(7)


class TestAggregateLocoResultsAcrossFoldsPerSeed:
    def test_per_sample_keys_concatenate_across_all_folds(self, rng):
        fold_results = []
        for fold_idx in (1, 2, 3):
            n = 4
            fold_results.append(
                {
                    "test_out_true": rng.integers(0, 2, size=n),
                    "test_out_pred": rng.uniform(size=(n, 2)),
                    "test_out_fold_id": np.full(n, fold_idx),
                    "Z_test_out_bin": rng.integers(0, 2, size=(n, 2)),
                    "V_test_out": np.eye(2)[rng.integers(0, 2, size=n)],
                    "age_ranges": [0, 40, 100],  # constant metadata
                }
            )

        aggregated = aggregate_loco_results_across_folds_per_seed(fold_results)

        assert len(aggregated["test_out_true"]) == 12
        assert len(aggregated["test_out_fold_id"]) == 12
        assert aggregated["Z_test_out_bin"].shape == (12, 2)
        assert aggregated["V_test_out"].shape == (12, 2)
        np.testing.assert_array_equal(
            aggregated["test_out_fold_id"], np.repeat([1, 2, 3], 4)
        )
        # Not just fold 1's copy: all three folds' Z values must be present.
        np.testing.assert_array_equal(
            aggregated["Z_test_out_bin"],
            np.concatenate([fr["Z_test_out_bin"] for fr in fold_results], axis=0),
        )

    def test_constant_metadata_keeps_fold_ones_value(self, rng):
        fold_results = [
            {
                "test_out_true": rng.integers(0, 2, size=3),
                "test_out_pred": rng.uniform(size=(3, 2)),
                "test_out_fold_id": np.full(3, 1),
                "Z_test_out_bin": rng.integers(0, 2, size=(3, 2)),
                "V_test_out": np.eye(2)[rng.integers(0, 2, size=3)],
                "age_ranges": [0, 40, 100],
            },
            {
                "test_out_true": rng.integers(0, 2, size=3),
                "test_out_pred": rng.uniform(size=(3, 2)),
                "test_out_fold_id": np.full(3, 2),
                "Z_test_out_bin": rng.integers(0, 2, size=(3, 2)),
                "V_test_out": np.eye(2)[rng.integers(0, 2, size=3)],
                "age_ranges": [0, 50, 100],
            },
        ]

        aggregated = aggregate_loco_results_across_folds_per_seed(fold_results)

        assert aggregated["age_ranges"] == [0, 40, 100]

    def test_model_and_processor_collect_one_entry_per_fold(self, rng):
        """Retain one fitted model and processor per fold."""
        fold_results = []
        sentinel_models = [object(), object(), object()]
        sentinel_procs = [object(), object(), object()]
        for i, fold_idx in enumerate((1, 2, 3)):
            fold_results.append(
                {
                    "test_out_true": rng.integers(0, 2, size=3),
                    "test_out_pred": rng.uniform(size=(3, 2)),
                    "test_out_fold_id": np.full(3, fold_idx),
                    "Z_test_out_bin": rng.integers(0, 2, size=(3, 2)),
                    "V_test_out": np.eye(2)[rng.integers(0, 2, size=3)],
                    "age_ranges": [0, 40, 100],
                    "model": sentinel_models[i],
                    "processor": sentinel_procs[i],
                }
            )

        aggregated = aggregate_loco_results_across_folds_per_seed(fold_results)

        assert aggregated["model"] == sentinel_models
        assert aggregated["processor"] == sentinel_procs


class TestSafeClone:
    def test_clones_a_standard_estimator(self):
        estimator = LogisticRegression(C=0.5, random_state=7)
        cloned = safe_clone(estimator)

        assert cloned is not estimator
        assert cloned.get_params() == estimator.get_params()

    def test_falls_back_to_original_object_on_clone_failure(self):
        class Unclonable(BaseEstimator):
            """get_params() raising means clone() can't reconstruct it --
            mirrors why _safe_clone existed for e.g. GlyCompareProcessor."""

            def get_params(self, deep=True):
                raise TypeError("cannot introspect params")

        obj = Unclonable()
        assert safe_clone(obj) is obj

    def test_none_passes_through(self):
        assert safe_clone(None) is None


class TestPerFoldCloningPreventsModelAliasing:
    """Tests independence of fitted objects across folds."""

    def _make_splits(self, rng, flip_labels):
        n = 40
        y = rng.integers(0, 2, size=n)
        y[:2] = [0, 1]
        if flip_labels:
            y = 1 - y
        Z_bin = np.column_stack(
            [rng.integers(0, 2, size=n), rng.integers(0, 2, size=n)]
        )
        age = rng.integers(18, 75, size=n)
        split = SplitData(
            X=rng.normal(size=(n, 4)),
            Z=rng.normal(size=(n, 2)),
            Z_bin=Z_bin,
            y=y,
            V=np.eye(2)[rng.integers(0, 2, size=n)],
            participant_id=np.array([f"p{i}" for i in range(n)]),
            age=age,
            age_group=np.where(age < 40, "<40", ">40"),
            sex=np.where(Z_bin[:, 0] == 0, "M", "F"),
        )
        return dict.fromkeys(LOCO_SPLITS, split)

    def test_two_folds_get_independent_fitted_models(self):
        rng = np.random.default_rng(0)
        base_estimator = LogisticRegression(max_iter=1000, random_state=0)

        fold_1_splits = self._make_splits(rng, flip_labels=False)
        fold_2_splits = self._make_splits(
            rng, flip_labels=True
        )  # opposite labels -> different fit

        prepared_1 = preprocess_fold_data(RobustScaler(), fold_1_splits, seed=0)
        result_1 = fit_pipeline_experiment(
            prepared_1, safe_clone(base_estimator), seed=0
        )

        prepared_2 = preprocess_fold_data(RobustScaler(), fold_2_splits, seed=0)
        result_2 = fit_pipeline_experiment(
            prepared_2, safe_clone(base_estimator), seed=0
        )

        assert result_1["model"] is not result_2["model"]
        assert result_1["model"] is not base_estimator
        assert result_2["model"] is not base_estimator
        # Independent fits must retain distinct coefficients.
        assert not np.allclose(result_1["model"].coef_, result_2["model"].coef_)

    def test_without_cloning_folds_would_alias_the_same_object(self):
        """Documents the bug this fixes: reusing (not cloning) the
        estimator across folds means every fold's stored model is the same
        object, reflecting whichever fold happened to fit it last."""
        rng = np.random.default_rng(0)
        shared_estimator = LogisticRegression(max_iter=1000, random_state=0)

        fold_1_splits = self._make_splits(rng, flip_labels=False)
        fold_2_splits = self._make_splits(rng, flip_labels=True)

        prepared_1 = preprocess_fold_data(RobustScaler(), fold_1_splits, seed=0)
        result_1 = fit_pipeline_experiment(
            prepared_1, shared_estimator, seed=0
        )  # no clone

        prepared_2 = preprocess_fold_data(RobustScaler(), fold_2_splits, seed=0)
        result_2 = fit_pipeline_experiment(
            prepared_2, shared_estimator, seed=0
        )  # no clone

        assert result_1["model"] is result_2["model"]
        np.testing.assert_array_equal(result_1["model"].coef_, result_2["model"].coef_)


def _make_fake_process_one_loco_run(calls):
    """Stand-in for process_one_loco_run that avoids needing real LOCO
    data/dataset files: records the (cohort, seed) it was called with and
    returns a per-model result dict carrying only the seed and cohort."""

    def _fake(
        df,
        feature_cols,
        cohort,
        seed,
        processor,
        model_keys,
        model_parameters,
        n_folds,
        **kwargs,
    ):
        calls.append((cohort, seed))
        aggregated = {
            model_key: {"seed": seed, "loco_cohort": cohort} for model_key in model_keys
        }
        return cohort, seed, aggregated

    return _fake


class TestRunLocoCvFlattenedTaskGrid:
    """Tests the flattened preprocessor/cohort/seed task grid."""

    def test_covers_full_preprocessor_x_cohort_x_seed_grid(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            loco_cv, "process_one_loco_run", _make_fake_process_one_loco_run(calls)
        )

        scaled_procs = {"CLR": object(), "GlyCmp": object()}
        loco_test_cohorts = ["UK", "US"]
        selected_seeds = [0, 1, 2]
        model_keys = ["LR", "XB"]
        pipeline_keys = [f"{m}+{p}" for m in model_keys for p in scaled_procs]

        loco_cv.run_loco_cv(
            df=None,
            feature_cols=[],
            loco_test_cohorts=loco_test_cohorts,
            selected_seeds=selected_seeds,
            scaled_procs=scaled_procs,
            model_keys=model_keys,
            model_parameters={"LR": {}, "XB": {}},
            pipeline_keys=pipeline_keys,
            n_folds=3,
            n_jobs=1,
        )

        assert len(calls) == len(scaled_procs) * len(loco_test_cohorts) * len(
            selected_seeds
        )
        expected_pairs = {(c, s) for c in loco_test_cohorts for s in selected_seeds}
        counts = Counter(calls)
        assert set(counts.keys()) == expected_pairs
        # Each (cohort, seed) pair is processed once per preprocessor.
        assert all(count == len(scaled_procs) for count in counts.values())

    def test_result_structure_matches_pipeline_keys(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            loco_cv, "process_one_loco_run", _make_fake_process_one_loco_run(calls)
        )

        scaled_procs = {"CLR": object()}
        loco_test_cohorts = ["UK"]
        selected_seeds = [0, 1]
        pipeline_keys = ["LR+CLR"]

        result = loco_cv.run_loco_cv(
            df=None,
            feature_cols=[],
            loco_test_cohorts=loco_test_cohorts,
            selected_seeds=selected_seeds,
            scaled_procs=scaled_procs,
            model_keys=["LR"],
            model_parameters={"LR": {}, "XB": {}},
            pipeline_keys=pipeline_keys,
            n_folds=3,
            n_jobs=1,
        )

        assert set(result.keys()) == {"raw"}
        runs = result["raw"]["UK"]["LR+CLR"]
        assert [run["seed"] for run in runs] == selected_seeds

    def test_same_coverage_with_multiple_workers(self, monkeypatch):
        """n_jobs>1 must cover exactly the same grid as n_jobs==1 -- using
        the threading backend so the monkeypatched fake (which only exists
        in this test process) is actually visible to the workers, unlike
        loky's separate processes."""
        calls = []
        monkeypatch.setattr(
            loco_cv, "process_one_loco_run", _make_fake_process_one_loco_run(calls)
        )

        scaled_procs = {"CLR": object(), "GlyCmp": object()}
        loco_test_cohorts = ["UK", "US"]
        selected_seeds = [0, 1]
        pipeline_keys = ["LR+CLR", "LR+GlyCmp"]

        loco_cv.run_loco_cv(
            df=None,
            feature_cols=[],
            loco_test_cohorts=loco_test_cohorts,
            selected_seeds=selected_seeds,
            scaled_procs=scaled_procs,
            model_keys=["LR"],
            model_parameters={"LR": {}, "XB": {}},
            pipeline_keys=pipeline_keys,
            n_folds=3,
            n_jobs=2,
            backend="threading",
        )

        assert len(calls) == len(scaled_procs) * len(loco_test_cohorts) * len(
            selected_seeds
        )


class TestRunLocoCvThreadPinning:
    """Tests native thread limits within LOCO tasks."""

    def test_each_task_runs_inside_threadpool_limits_one(self, monkeypatch):
        recorded = []

        @contextlib.contextmanager
        def _fake_threadpool_limits(limits=None, **kwargs):
            recorded.append(limits)
            yield

        calls = []
        monkeypatch.setattr(loco_cv, "threadpool_limits", _fake_threadpool_limits)
        monkeypatch.setattr(
            loco_cv, "process_one_loco_run", _make_fake_process_one_loco_run(calls)
        )

        scaled_procs = {"CLR": object()}
        loco_test_cohorts = ["UK", "US"]
        selected_seeds = [0, 1]
        pipeline_keys = ["LR+CLR"]

        loco_cv.run_loco_cv(
            df=None,
            feature_cols=[],
            loco_test_cohorts=loco_test_cohorts,
            selected_seeds=selected_seeds,
            scaled_procs=scaled_procs,
            model_keys=["LR"],
            model_parameters={"LR": {}, "XB": {}},
            pipeline_keys=pipeline_keys,
            n_folds=3,
            n_jobs=1,
        )

        n_tasks = len(scaled_procs) * len(loco_test_cohorts) * len(selected_seeds)
        assert recorded == [1] * n_tasks


class TestValidateLocoConfig:
    """Config drift that would otherwise surface as silently missing results."""

    @staticmethod
    def _valid_kwargs(**overrides):
        kwargs = dict(
            scaled_procs={"Raw": object(), "CLR": object()},
            model_keys=["LR", "XB"],
            model_parameters={"LR": {}, "XB": {}},
            pipeline_keys=["LR+Raw", "XB+Raw", "LR+CLR", "XB+CLR"],
            loco_test_cohorts=["UK", "US"],
            selected_seeds=[0, 1],
        )
        kwargs.update(overrides)
        return kwargs

    def test_valid_config_passes_and_reports(self, capsys):
        validate_loco_config(**self._valid_kwargs())
        out = capsys.readouterr().out
        assert "Config valid" in out
        assert "2 model(s)" in out
        assert "4 pipeline(s)" in out

    def test_verbose_false_prints_nothing(self, capsys):
        validate_loco_config(**self._valid_kwargs(), verbose=False)
        assert capsys.readouterr().out == ""

    def test_pipeline_key_order_does_not_matter(self):
        # Notebooks build preprocessor-outer; other callers build model-outer.
        validate_loco_config(
            **self._valid_kwargs(pipeline_keys=["LR+Raw", "LR+CLR", "XB+Raw", "XB+CLR"])
        )

    def test_stale_pipeline_keys_after_shrinking_model_keys_raises(self):
        # MODEL_KEYS narrowed to LR but PIPELINE_KEYS still carries the XB entries.
        with pytest.raises(ValueError, match="unexpected"):
            validate_loco_config(
                **self._valid_kwargs(
                    model_keys=["LR"],
                    model_parameters={"LR": {}},
                )
            )

    def test_pipeline_keys_missing_a_pair_raises(self):
        with pytest.raises(ValueError, match="missing"):
            validate_loco_config(
                **self._valid_kwargs(
                    pipeline_keys=["LR+Raw", "XB+Raw", "LR+CLR"],
                )
            )

    def test_model_without_parameters_raises(self):
        with pytest.raises(ValueError, match="model_parameters has no entry"):
            validate_loco_config(**self._valid_kwargs(model_parameters={"LR": {}}))

    def test_duplicate_pipeline_keys_raise(self):
        with pytest.raises(ValueError, match="duplicates"):
            validate_loco_config(
                **self._valid_kwargs(
                    pipeline_keys=["LR+Raw", "LR+Raw", "XB+Raw", "LR+CLR", "XB+CLR"],
                )
            )

    @pytest.mark.parametrize(
        "field, empty",
        [
            ("model_keys", []),
            ("scaled_procs", {}),
            ("loco_test_cohorts", []),
            ("selected_seeds", []),
        ],
    )
    def test_empty_inputs_raise(self, field, empty):
        with pytest.raises(ValueError, match=f"{field} is empty"):
            validate_loco_config(**self._valid_kwargs(**{field: empty}))

    def test_every_problem_is_reported_together(self):
        with pytest.raises(ValueError) as excinfo:
            validate_loco_config(
                **self._valid_kwargs(
                    model_keys=["LR", "RF"],
                    model_parameters={"LR": {}},
                )
            )
        message = str(excinfo.value)
        assert "model_parameters has no entry" in message
        assert "pipeline_keys does not match" in message

    def test_run_loco_cv_rejects_invalid_config_before_running(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            loco_cv, "process_one_loco_run", _make_fake_process_one_loco_run(calls)
        )

        with pytest.raises(ValueError, match="LOCO configuration is invalid"):
            loco_cv.run_loco_cv(
                df=None,
                feature_cols=[],
                loco_test_cohorts=["UK"],
                selected_seeds=[0],
                scaled_procs={"CLR": object()},
                model_keys=["LR"],
                model_parameters={"LR": {}},
                pipeline_keys=["LR+CLR", "XB+CLR"],
                n_folds=3,
                n_jobs=1,
            )
        assert calls == []

    def test_run_loco_cv_validate_false_skips_the_check(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            loco_cv, "process_one_loco_run", _make_fake_process_one_loco_run(calls)
        )

        loco_cv.run_loco_cv(
            df=None,
            feature_cols=[],
            loco_test_cohorts=["UK"],
            selected_seeds=[0],
            scaled_procs={"CLR": object()},
            model_keys=["LR"],
            model_parameters={"LR": {}},
            pipeline_keys=["LR+CLR"],
            n_folds=3,
            n_jobs=1,
            validate=False,
        )
        assert len(calls) == 1


class TestWorkerOutputIsAsciiSafe:
    """Tests compatibility with ASCII-only worker output streams."""

    @staticmethod
    def _string_literals_in_call(node):
        for arg in list(node.args) + [kw.value for kw in node.keywords]:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    yield sub.value

    def test_no_non_ascii_characters_in_print_or_warn_calls(self):
        source_path = Path(inspect.getfile(loco_cv))
        tree = ast.parse(source_path.read_text(encoding="utf-8"))

        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_print = isinstance(func, ast.Name) and func.id == "print"
            is_warn = isinstance(func, ast.Attribute) and func.attr == "warn"
            if not (is_print or is_warn):
                continue
            for text in self._string_literals_in_call(node):
                if not text.isascii():
                    offenders.append((node.lineno, text))

        assert offenders == [], f"Non-ASCII text in print()/warn() calls: {offenders}"


class TestAssignSqrtInverseFrequencyWeights:
    def test_equal_strata_give_uniform_weight_of_one(self):
        strata = np.array([0, 0, 1, 1, 2, 2])
        weights = assign_sqrt_inverse_frequency_weights(strata)
        assert weights == pytest.approx(np.ones(6))

    def test_weights_sum_to_n_like_the_inverse_scheme(self):
        """Both schemes preserve total loss mass; only the spread differs."""
        strata = np.array([0, 0, 0, 0, 0, 1, 1])
        weights = assign_sqrt_inverse_frequency_weights(strata)
        assert weights.sum() == pytest.approx(len(strata))

    def test_milder_than_full_inverse_weighting_on_unequal_strata(self):
        """A ten-person stratum should still out-weigh a two-person one under
        sqrt weighting, unlike under full inverse weighting where every
        stratum's total mass is forced equal."""
        strata = np.array([0] * 10 + [1] * 2)
        sqrt_weights = assign_sqrt_inverse_frequency_weights(strata)
        inverse_weights = assign_inverse_frequency_weights(strata)

        sqrt_ratio = sqrt_weights[strata == 1][0] / sqrt_weights[strata == 0][0]
        inverse_ratio = (
            inverse_weights[strata == 1][0] / inverse_weights[strata == 0][0]
        )

        assert 1.0 < sqrt_ratio < inverse_ratio

    def test_matches_hand_computed_weights(self):
        """Two strata of size 3 and 1: raw weights 1/sqrt(3) and 1, normalized
        to sum to N=4."""
        strata = np.array([0, 0, 0, 1])
        weights = assign_sqrt_inverse_frequency_weights(strata)

        raw = np.array([1 / np.sqrt(3)] * 3 + [1.0])
        expected = raw * (4 / raw.sum())
        assert weights == pytest.approx(expected)


class TestAssignPowerInverseFrequencyWeights:
    """Exponent weights, globally or within-outcome normalized (plan P0.4)."""

    @pytest.fixture
    def imbalanced(self):
        # Controls: cells a=12, b=3, c=1. Cases: cells a=4, b=9 (c absent).
        outcomes = np.array([0] * 16 + [1] * 13)
        strata = np.array(["a"] * 12 + ["b"] * 3 + ["c"] + ["a"] * 4 + ["b"] * 9)
        return strata, outcomes

    @staticmethod
    def _cell_totals(weights, strata, outcomes, outcome):
        mask = outcomes == outcome
        return {
            cell: weights[mask & (strata == cell)].sum()
            for cell in np.unique(strata[mask])
        }

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
    def test_each_outcome_keeps_its_observed_total(self, imbalanced, alpha):
        strata, outcomes = imbalanced
        weights = loco_cv.assign_power_inverse_frequency_weights(
            strata, alpha, outcomes
        )

        assert np.isfinite(weights).all() and (weights > 0).all()
        for outcome in (0, 1):
            assert weights[outcomes == outcome].sum() == pytest.approx(
                (outcomes == outcome).sum()
            )
        assert weights.sum() == pytest.approx(len(strata))
        weighted_case_fraction = weights[outcomes == 1].sum() / weights.sum()
        assert weighted_case_fraction == pytest.approx(outcomes.mean())

    def test_zero_exponent_gives_unit_weights(self, imbalanced):
        strata, outcomes = imbalanced
        for given in (None, outcomes):
            weights = loco_cv.assign_power_inverse_frequency_weights(strata, 0.0, given)
            np.testing.assert_allclose(weights, 1.0)

    def test_inverse_gives_equal_cell_totals_within_each_outcome(self, imbalanced):
        strata, outcomes = imbalanced
        weights = loco_cv.assign_power_inverse_frequency_weights(strata, 1.0, outcomes)

        assert self._cell_totals(weights, strata, outcomes, 0) == pytest.approx(
            {"a": 16 / 3, "b": 16 / 3, "c": 16 / 3}
        )
        assert self._cell_totals(weights, strata, outcomes, 1) == pytest.approx(
            {"a": 6.5, "b": 6.5}
        )

    def test_sqrt_gives_totals_proportional_to_root_cell_counts(self, imbalanced):
        strata, outcomes = imbalanced
        weights = loco_cv.assign_power_inverse_frequency_weights(strata, 0.5, outcomes)

        for outcome, counts in ((0, {"a": 12, "b": 3, "c": 1}), (1, {"a": 4, "b": 9})):
            totals = self._cell_totals(weights, strata, outcomes, outcome)
            assert set(totals) == set(counts)  # absent cells stay absent
            roots = {cell: np.sqrt(n) for cell, n in counts.items()}
            scale = sum(counts.values()) / sum(roots.values())
            assert totals == pytest.approx({c: r * scale for c, r in roots.items()})

    def test_global_normalization_reproduces_the_existing_schemes(self, imbalanced):
        strata, _ = imbalanced
        np.testing.assert_allclose(
            loco_cv.assign_power_inverse_frequency_weights(strata, 1.0),
            assign_inverse_frequency_weights(strata),
        )
        np.testing.assert_allclose(
            loco_cv.assign_power_inverse_frequency_weights(strata, 0.5),
            assign_sqrt_inverse_frequency_weights(strata),
        )

    def test_differs_from_global_normalization_when_outcomes_are_imbalanced(
        self, imbalanced
    ):
        strata, outcomes = imbalanced
        joint = np.char.add(outcomes.astype(str), strata)
        preserved = loco_cv.assign_power_inverse_frequency_weights(
            strata, 1.0, outcomes
        )
        global_ = assign_inverse_frequency_weights(joint)

        assert global_[outcomes == 1].sum() != pytest.approx((outcomes == 1).sum())
        assert not np.allclose(preserved, global_)

    def test_permuting_rows_preserves_the_participant_weight_mapping(self, imbalanced):
        strata, outcomes = imbalanced
        order = np.random.default_rng(0).permutation(len(strata))
        weights = loco_cv.assign_power_inverse_frequency_weights(strata, 0.5, outcomes)
        permuted = loco_cv.assign_power_inverse_frequency_weights(
            strata[order], 0.5, outcomes[order]
        )
        np.testing.assert_allclose(permuted, weights[order])

    @pytest.mark.parametrize(
        ("alpha", "outcomes", "message"),
        [
            (-0.5, None, "alpha"),
            (np.nan, None, "alpha"),
            (1.0, np.array([0, 1, 2, 1]), "0 and 1"),
            (1.0, np.array([1, 1, 1, 1]), "both outcome classes"),
            (1.0, np.array([0, 1, 1]), "values but strata"),
        ],
    )
    def test_rejects_invalid_inputs(self, alpha, outcomes, message):
        with pytest.raises(ValueError, match=message):
            loco_cv.assign_power_inverse_frequency_weights(
                np.array([0, 0, 1, 1]), alpha, outcomes
            )

    def test_compute_sample_weights_requires_y_for_outcome_preserving_schemes(self):
        with pytest.raises(ValueError, match="requires y"):
            compute_sample_weights(
                np.array([[0, 0], [1, 1]]), scheme="inverse_outcome_preserved"
            )


class TestComputeSampleWeightsScheme:
    @pytest.fixture
    def z_bin(self):
        # Column 0: Sex, Column 1: Age_bin. Strata sizes: (0,0)=4, (1,1)=2.
        return np.array([[0, 0]] * 4 + [[1, 1]] * 2)

    def test_default_scheme_matches_inverse_frequency_weights(self, z_bin):
        result = compute_sample_weights(z_bin)
        expected = assign_inverse_frequency_weights(loco_cv.build_weight_strata(z_bin))
        assert result == pytest.approx(expected)

    def test_sqrt_inverse_scheme_matches_helper_directly(self, z_bin):
        result = compute_sample_weights(z_bin, scheme="sqrt_inverse")
        expected = assign_sqrt_inverse_frequency_weights(
            loco_cv.build_weight_strata(z_bin)
        )
        assert result == pytest.approx(expected)

    def test_unsupported_scheme_raises(self, z_bin):
        with pytest.raises(ValueError, match="Unsupported weighting scheme"):
            compute_sample_weights(z_bin, scheme="not_a_scheme")


class TestComputeEffectiveSampleSize:
    def test_equal_weights_equal_sample_count(self):
        assert compute_effective_sample_size(np.ones(25)) == pytest.approx(25.0)

    def test_matches_hand_computed_kish_formula(self):
        weights = np.array([1.0, 1.0, 1.0, 3.0])
        # (sum(w))^2 / sum(w^2) = 6^2 / 12 = 3.0
        assert compute_effective_sample_size(weights) == pytest.approx(3.0)

    def test_empty_weights_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_effective_sample_size(np.array([]))

    def test_all_zero_weights_raises(self):
        with pytest.raises(ValueError, match="sum of squared weights"):
            compute_effective_sample_size(np.zeros(5))


class TestSummarizeWeightDistribution:
    def test_ess_min_max_without_groups(self):
        weights = np.array([0.5, 1.0, 1.5, 2.0])
        summary = summarize_weight_distribution(weights)
        assert summary["ess"] == pytest.approx(compute_effective_sample_size(weights))
        assert summary["weight_min"] == pytest.approx(0.5)
        assert summary["weight_max"] == pytest.approx(2.0)
        assert "effective_totals" not in summary

    def test_effective_totals_match_group_sums(self):
        weights = np.array([1.0, 1.0, 3.0, 3.0, 3.0])
        groups = np.array(["a", "a", "b", "b", "b"])
        summary = summarize_weight_distribution(weights, group_labels=groups)

        assert summary["effective_totals"]["a"] == {
            "n_observed": 2,
            "weighted_total": pytest.approx(2.0),
        }
        assert summary["effective_totals"]["b"] == {
            "n_observed": 3,
            "weighted_total": pytest.approx(9.0),
        }


class TestSelectStratificationLabels:
    """Feasibility and deterministic fallback for the outer inner-CV split (P0.3).

    A single age bin isolates cohort, sex, and disease as the only varying
    dimensions, so every cell in the joint (cohort x sex x disease),
    disease_age_sex (sex x disease), and disease_cohort (cohort x disease)
    label sets can be controlled directly by the per-(cohort, sex, disease)
    counts passed to ``_make_data``.
    """

    @staticmethod
    def _make_data(cell_counts, age_ranges=(0, 100)):
        cohorts, sexes, diseases, counts = zip(
            *((c, s, d, n) for (c, s, d), n in cell_counts.items()), strict=True
        )
        n_cohorts = max(cohorts) + 1

        rows_cohort, rows_sex, rows_disease = [], [], []
        for c, s, d, n in zip(cohorts, sexes, diseases, counts, strict=True):
            rows_cohort.extend([c] * n)
            rows_sex.extend([s] * n)
            rows_disease.extend([d] * n)

        V = np.eye(n_cohorts)[np.array(rows_cohort)]
        Z_bin = np.column_stack([rows_sex, np.zeros(len(rows_sex), dtype=int)])
        y = np.array(rows_disease)
        return V, y, Z_bin, list(age_ranges)

    def test_joint_is_selected_when_every_cell_meets_n_folds(self):
        cell_counts = {(c, s, d): 2 for c in (0, 1) for s in (0, 1) for d in (0, 1)}
        V, y, Z_bin, age_ranges = self._make_data(cell_counts)

        labels, info = select_stratification_labels(V, y, Z_bin, age_ranges, n_folds=2)

        assert info["level"] == "joint"
        assert info["fallback_reason"] is None
        assert info["min_cell_count"] == 2
        assert info["n_strata"] == 8
        assert len(labels) == len(y)

    def test_falls_back_to_disease_age_sex_when_joint_is_too_sparse(self):
        # Every joint (cohort, sex, disease) cell has 2 or 3 members (< n_folds=3
        # for the size-2 cells), but pooling across cohort brings every
        # (sex, disease) cell to >= 4.
        cell_counts = {
            (0, 0, 0): 2,
            (1, 0, 0): 2,
            (0, 0, 1): 3,
            (1, 0, 1): 3,
            (0, 1, 0): 2,
            (1, 1, 0): 2,
            (0, 1, 1): 2,
            (1, 1, 1): 2,
        }
        V, y, Z_bin, age_ranges = self._make_data(cell_counts)

        _, info = select_stratification_labels(V, y, Z_bin, age_ranges, n_folds=3)

        assert info["level"] == "disease_age_sex"
        assert info["min_cell_count"] == 4
        assert "'joint'" in info["fallback_reason"]
        assert info["attempts"][0] == {
            "level": "joint",
            "n_strata": 8,
            "min_cell_count": 2,
            "feasible": False,
        }

    def test_falls_back_to_disease_cohort_when_disease_age_sex_is_too_sparse(self):
        # Pooling across cohort still leaves sex0's cells at 2 (< 3), but
        # pooling across sex instead brings every (cohort, disease) cell to 3.
        cell_counts = {
            (0, 0, 0): 1,
            (1, 0, 0): 1,
            (0, 0, 1): 1,
            (1, 0, 1): 1,
            (0, 1, 0): 2,
            (1, 1, 0): 2,
            (0, 1, 1): 2,
            (1, 1, 1): 2,
        }
        V, y, Z_bin, age_ranges = self._make_data(cell_counts)

        _, info = select_stratification_labels(V, y, Z_bin, age_ranges, n_folds=3)

        assert info["level"] == "disease_cohort"
        assert info["min_cell_count"] == 3
        assert "'joint'" in info["fallback_reason"]
        assert "'disease_age_sex'" in info["fallback_reason"]

    def test_falls_back_to_disease_only_when_every_richer_level_is_too_sparse(self):
        # A single member per (cohort, sex, disease) cell: pooling over any one
        # dimension only reaches 2 (< n_folds=3); only pooling over both,
        # i.e. disease alone, reaches 4.
        cell_counts = {(c, s, d): 1 for c in (0, 1) for s in (0, 1) for d in (0, 1)}
        V, y, Z_bin, age_ranges = self._make_data(cell_counts)

        labels, info = select_stratification_labels(V, y, Z_bin, age_ranges, n_folds=3)

        assert info["level"] == "disease_only"
        assert info["min_cell_count"] == 4
        assert np.array_equal(labels, y)
        for level in ("joint", "disease_age_sex", "disease_cohort"):
            assert f"'{level}'" in info["fallback_reason"]

    def test_raises_when_even_disease_only_is_too_sparse(self):
        cell_counts = {(0, 0, 0): 1, (0, 0, 1): 1}
        V, y, Z_bin, age_ranges = self._make_data(cell_counts)

        with pytest.raises(ValueError, match="No stratification level supports"):
            select_stratification_labels(V, y, Z_bin, age_ranges, n_folds=5)


class TestValidationSplitStratificationFallback:
    """The fold-training-to-validation split must relax a joint label it cannot honor."""

    WORKBOOK = "ibd_biom_prospective_dataset_baseline.xlsx"

    def test_sparse_diagnostic_comparison_falls_back_instead_of_failing(self):
        from sklearn.model_selection import StratifiedKFold

        from ibd_biom_glycoda.config import DATASETS_DIR
        from ibd_biom_glycoda.data.dataset import load_dataset_excel
        from ibd_biom_glycoda.data.diagnostic_comparisons import (
            get_diagnostic_comparison,
            prepare_diagnostic_comparison_dataset,
        )

        if not (DATASETS_DIR / self.WORKBOOK).exists():
            pytest.skip("baseline workbook not available")
        diagnostic_comparison = get_diagnostic_comparison("cd_vs_uc")
        df_binary, coda_cols = prepare_diagnostic_comparison_dataset(
            load_dataset_excel(self.WORKBOOK, data_dir=DATASETS_DIR),
            diagnostic_comparison,
        )

        levels = []
        for cohort in diagnostic_comparison.cohorts:
            outer = loco_cv.prepare_loco_data_outer(
                df_binary, coda_cols, cohort, seed=0
            )
            labels, _ = select_stratification_labels(
                outer.train.V, outer.train.y, outer.train.Z_bin, outer.age_ranges, 5
            )
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(
                outer.train.X, labels
            )
            for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
                fold = loco_cv.prepare_loco_data_inner(
                    outer, train_idx, val_idx, fold_idx, weight_strategy="none"
                )
                levels.append(fold.validation_stratification_level)
                assert set(fold.splits["train"].participant_id).isdisjoint(
                    fold.splits["val_in"].participant_id
                )

        assert set(levels) <= set(loco_cv.STRATIFICATION_FALLBACK_ORDER)
        assert any(level != "joint" for level in levels)


WORKBOOK = "ibd_biom_prospective_dataset_baseline.xlsx"
LR_ONLY = {"LR": {"C": 0.1, "penalty": "l2", "solver": "saga", "max_iter": 1000}}


@pytest.fixture(scope="module")
def symptomatic_diagnostic_comparison():
    """The primary ``ibd_vs_sc`` diagnostic comparison table and its glycan-peak columns."""
    from ibd_biom_glycoda.config import DATASETS_DIR
    from ibd_biom_glycoda.data.dataset import load_dataset_excel
    from ibd_biom_glycoda.data.diagnostic_comparisons import (
        get_diagnostic_comparison,
        prepare_diagnostic_comparison_dataset,
    )

    if not (DATASETS_DIR / WORKBOOK).exists():
        pytest.skip("baseline workbook not available")
    return prepare_diagnostic_comparison_dataset(
        load_dataset_excel(WORKBOOK, data_dir=DATASETS_DIR),
        get_diagnostic_comparison("ibd_vs_sc"),
    )


class TestWeightStrategyRegistry:
    def test_every_weighted_strategy_names_a_registered_scheme(self):
        for strategy, scheme in loco_cv.WEIGHT_STRATEGIES.items():
            assert scheme is None or scheme in loco_cv.WEIGHT_SCHEMES, strategy

    def test_only_the_unweighted_strategy_has_no_scheme(self):
        unweighted = [
            s for s, scheme in loco_cv.WEIGHT_STRATEGIES.items() if scheme is None
        ]
        assert unweighted == ["none"]

    def test_rejects_an_unknown_strategy(self):
        with pytest.raises(ValueError, match="weight_strategy"):
            loco_cv.validate_weight_strategy("inverse")


@pytest.fixture(scope="module")
def folds(symptomatic_diagnostic_comparison):
    """One UK-held-out inner fold prepared under every weighting strategy."""
    from sklearn.model_selection import StratifiedKFold

    df_binary, coda_cols = symptomatic_diagnostic_comparison
    outer = loco_cv.prepare_loco_data_outer(df_binary, coda_cols, "UK", seed=0)
    train_idx, val_idx = next(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(
            outer.train.X, outer.train.y
        )
    )
    return {
        strategy: loco_cv.prepare_loco_data_inner(
            outer, train_idx, val_idx, 1, weight_strategy=strategy
        )
        for strategy in loco_cv.WEIGHT_STRATEGIES
    }


def _run_nl_lr(symptomatic_diagnostic_comparison, processor=None, **configuration):
    """Hold out NL for one seed with three folds and logistic regression."""
    df_binary, coda_cols = symptomatic_diagnostic_comparison
    _, _, aggregated = loco_cv.process_one_loco_run(
        df=df_binary,
        feature_cols=coda_cols,
        cohort="NL",
        seed=0,
        processor=processor if processor is not None else RobustScaler(),
        model_keys=["LR"],
        model_parameters=LR_ONLY,
        n_folds=3,
        **configuration,
    )
    return aggregated["LR"]


@pytest.fixture(scope="module")
def configuration_runs(symptomatic_diagnostic_comparison):
    return {
        (predictor_set, weight_strategy): _run_nl_lr(
            symptomatic_diagnostic_comparison,
            predictor_set=predictor_set,
            weight_strategy=weight_strategy,
        )
        for predictor_set, weight_strategy in (
            ("gp_demographic", "none"),
            ("gp", "none"),
            ("demographic", "none"),
            ("gp_demographic", "disease_age_sex_sqrt"),
        )
    }


class TestPrepareLocoDataInnerWeighting:
    """Training weights by strategy, on the real primary diagnostic comparison."""

    def test_strategies_share_the_training_participants(self, folds):
        reference = folds["none"].splits["train"].participant_id
        for fold in folds.values():
            np.testing.assert_array_equal(
                fold.splits["train"].participant_id, reference
            )

    def test_unweighted_fit_passes_no_weights_and_reports_unit_weights(self, folds):
        fold = folds["none"]
        summary = fold.weight_summary

        assert fold.sample_weights_train is None
        assert summary["ess"] == pytest.approx(len(fold.splits["train"].y))
        assert summary["weight_min"] == summary["weight_max"] == 1.0

    def test_equalized_weights_give_every_group_the_same_total(self, folds):
        fold = folds["disease_age_sex_equalized"]
        totals = fold.weight_summary["effective_totals"]
        n_train = len(fold.splits["train"].y)

        assert len(totals) == 8
        for group in totals.values():
            assert group["weighted_total"] == pytest.approx(n_train / len(totals))
        assert fold.sample_weights_train.sum() == pytest.approx(n_train)

    def test_sqrt_weights_give_totals_proportional_to_root_group_size(self, folds):
        totals = folds["disease_age_sex_sqrt"].weight_summary["effective_totals"]
        ratios = [
            g["weighted_total"] / np.sqrt(g["n_observed"]) for g in totals.values()
        ]

        assert np.allclose(ratios, ratios[0])

    def test_sqrt_weights_lose_less_effective_sample_size_than_equalized(self, folds):
        ess = {s: fold.weight_summary["ess"] for s, fold in folds.items()}

        assert (
            ess["disease_age_sex_equalized"] < ess["disease_age_sex_sqrt"] < ess["none"]
        )

    @pytest.mark.parametrize(
        ("strategy", "alpha"),
        [
            ("disease_age_sex_equalized_outcome_preserved", 1.0),
            ("disease_age_sex_sqrt_outcome_preserved", 0.5),
        ],
    )
    def test_outcome_preserving_weights_keep_class_totals_and_rebalance_cells(
        self, folds, strategy, alpha
    ):
        fold = folds[strategy]
        weights, y = fold.sample_weights_train, np.asarray(fold.splits["train"].y)
        totals = fold.weight_summary["effective_totals"]

        for outcome in (0, 1):
            assert weights[y == outcome].sum() == pytest.approx((y == outcome).sum())
            cells = {g: t for g, t in totals.items() if g.startswith(f"{outcome}|")}
            ratios = [
                t["weighted_total"] / t["n_observed"] ** (1 - alpha)
                for t in cells.values()
            ]
            assert np.allclose(ratios, ratios[0])
        assert weights.sum() == pytest.approx(len(y))

    def test_existing_strategies_still_change_the_class_totals(self, folds):
        fold = folds["disease_age_sex_equalized"]
        y = np.asarray(fold.splits["train"].y)
        case_total = fold.sample_weights_train[y == 1].sum()

        assert case_total != pytest.approx((y == 1).sum())

    def test_held_out_rows_cannot_change_training_weights(
        self, symptomatic_diagnostic_comparison
    ):
        from sklearn.model_selection import StratifiedKFold

        df_binary, coda_cols = symptomatic_diagnostic_comparison
        strategy = "disease_age_sex_sqrt_outcome_preserved"
        weights = []
        for rewrite_held_out in (False, True):
            outer = loco_cv.prepare_loco_data_outer(df_binary, coda_cols, "UK", seed=0)
            if rewrite_held_out:
                held_out = replace(
                    outer.test_out,
                    y=1 - np.asarray(outer.test_out.y),
                    Z_bin=np.asarray(outer.test_out.Z_bin)[::-1],
                )
                outer = replace(outer, test_out=held_out)
            train_idx, val_idx = next(
                StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(
                    outer.train.X, outer.train.y
                )
            )
            weights.append(
                loco_cv.prepare_loco_data_inner(
                    outer, train_idx, val_idx, 1, weight_strategy=strategy
                ).sample_weights_train
            )
        np.testing.assert_array_equal(*weights)

    def test_weight_normalization_is_recorded_for_every_strategy(self):
        assert loco_cv.WEIGHT_NORMALIZATION == {
            "none": None,
            "disease_age_sex_equalized": "global",
            "disease_age_sex_sqrt": "global",
            "disease_age_sex_equalized_outcome_preserved": "within_outcome",
            "disease_age_sex_sqrt_outcome_preserved": "within_outcome",
        }

    def test_weight_groups_are_outcome_age_group_and_sex(self, folds):
        fold = folds["disease_age_sex_equalized"]
        expected = {
            f"{outcome}|{age_group}|{sex}"
            for outcome, age_group, sex in zip(
                fold.splits["train"].y,
                fold.splits["train"].age_group,
                fold.splits["train"].sex,
                strict=True,
            )
        }

        assert set(fold.weight_summary["effective_totals"]) == expected


class TestProcessOneLocoRunConfigurations:
    """Predictor sets and weighting strategies run on identical splits."""

    def test_records_the_configuration_it_was_fitted_with(self, configuration_runs):
        for (predictor_set, weight_strategy), result in configuration_runs.items():
            assert result["predictor_set"] == predictor_set
            assert result["weight_strategy"] == weight_strategy
            assert len(result["weight_summaries"]) == 3

    def test_every_configuration_shares_participants_and_folds(
        self, configuration_runs
    ):
        reference = configuration_runs[("gp_demographic", "none")]
        for result in configuration_runs.values():
            for split in ("test_in", "test_out"):
                np.testing.assert_array_equal(
                    result[f"participant_id_{split}"],
                    reference[f"participant_id_{split}"],
                )
                np.testing.assert_array_equal(
                    result[f"{split}_fold_id"], reference[f"{split}_fold_id"]
                )

    def test_predictor_sets_and_weighting_change_the_predictions(
        self, configuration_runs
    ):
        reference = configuration_runs[("gp_demographic", "none")]["test_out_pred"]
        for key, result in configuration_runs.items():
            if key != ("gp_demographic", "none"):
                assert not np.allclose(result["test_out_pred"], reference), key

    def test_demographic_predictions_ignore_the_gp_processor(
        self, symptomatic_diagnostic_comparison, configuration_runs
    ):
        from sklearn.preprocessing import FunctionTransformer

        other = _run_nl_lr(
            symptomatic_diagnostic_comparison,
            processor=FunctionTransformer(np.log1p),
            predictor_set="demographic",
            weight_strategy="none",
        )

        np.testing.assert_array_equal(
            other["test_out_pred"],
            configuration_runs[("demographic", "none")]["test_out_pred"],
        )


class TestRunLocoCvConfiguration:
    def test_forwards_predictor_set_and_weight_strategy(self, monkeypatch):
        received = []
        fake = _make_fake_process_one_loco_run([])

        def _recording(*args, **kwargs):
            received.append((kwargs["predictor_set"], kwargs["weight_strategy"]))
            return fake(*args, **kwargs)

        monkeypatch.setattr(loco_cv, "process_one_loco_run", _recording)
        loco_cv.run_loco_cv(
            df=None,
            feature_cols=[],
            loco_test_cohorts=["UK"],
            selected_seeds=[0],
            scaled_procs={"CLR": object()},
            model_keys=["LR"],
            model_parameters={"LR": {}},
            pipeline_keys=["LR+CLR"],
            n_folds=3,
            predictor_set="gp",
            weight_strategy="disease_age_sex_sqrt",
        )

        assert received == [("gp", "disease_age_sex_sqrt")]

    @pytest.mark.parametrize(
        "configuration",
        [{"predictor_set": "age"}, {"weight_strategy": "inverse"}],
    )
    def test_rejects_an_unknown_configuration_before_running(
        self, monkeypatch, configuration
    ):
        calls = []
        monkeypatch.setattr(
            loco_cv, "process_one_loco_run", _make_fake_process_one_loco_run(calls)
        )

        with pytest.raises(ValueError):
            loco_cv.run_loco_cv(
                df=None,
                feature_cols=[],
                loco_test_cohorts=["UK"],
                selected_seeds=[0],
                scaled_procs={"CLR": object()},
                model_keys=["LR"],
                model_parameters={"LR": {}},
                pipeline_keys=["LR+CLR"],
                n_folds=3,
                **configuration,
            )
        assert calls == []
