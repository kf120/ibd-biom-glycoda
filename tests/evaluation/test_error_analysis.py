"""Tests for participant-level error analysis and composition perturbations."""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ibd_biom_glycoda.analysis.association import compute_logratio_balance
from ibd_biom_glycoda.evaluation.error_analysis import (
    _CONFIGURATION_KEY,
    GLYCAN_DIRECTIONS,
    LogRatioDirection,
    _masked_mean_summary,
    build_participant_error_table,
    classify_error_transitions,
    classify_prediction_confidence,
    decompose_group_error_gaps,
    expected_confident_errors,
    feature_conditioned_error_rates,
    glycan_balances,
    perturb_compositions,
    summarize_confident_errors,
    summarize_error_transitions,
)
from ibd_biom_glycoda.evaluation.participant_predictions import (
    build_loco_prediction_components,
    create_participant_bootstrap_plan,
    participant_bootstrap_strata,
    score_binary_metric,
)

GP_COLUMNS = [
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
GALACTOSYLATION, G2_VS_G1, SIALYLATION = GLYCAN_DIRECTIONS


def _compositions(n: int, rng: np.random.Generator, prefix: str = "p") -> pd.DataFrame:
    values = rng.dirichlet(np.full(len(GP_COLUMNS), 4.0), size=n) * 100
    return pd.DataFrame(
        values, index=[f"{prefix}{i}" for i in range(n)], columns=GP_COLUMNS
    )


# ---------------------------------------------------------------------------
# Directions and perturbations
# ---------------------------------------------------------------------------


class TestLogRatioDirection:
    def test_unit_vector_is_zero_sum_unit_norm_and_zero_off_the_groups(self):
        vector = GALACTOSYLATION.unit_vector(GP_COLUMNS)

        assert vector.sum() == pytest.approx(0.0, abs=1e-12)
        assert np.linalg.norm(vector) == pytest.approx(1.0)
        assert vector[GP_COLUMNS.index("GP5_M5")] == 0.0
        assert vector[GP_COLUMNS.index("GP20__")] == 0.0

    def test_balance_is_the_association_log2_balance_in_natural_log_units(self):
        compositions = _compositions(30, np.random.default_rng(0))

        expected = compute_logratio_balance(
            compositions, GALACTOSYLATION.numerator, GALACTOSYLATION.denominator
        ) * np.log(2)

        np.testing.assert_allclose(
            GALACTOSYLATION.balance(compositions), expected, rtol=1e-12
        )

    def test_prespecified_directions_are_mutually_orthogonal(self):
        vectors = np.array(
            [direction.unit_vector(GP_COLUMNS) for direction in GLYCAN_DIRECTIONS]
        )

        np.testing.assert_allclose(
            vectors @ vectors.T, np.eye(len(vectors)), atol=1e-12
        )

    @pytest.mark.parametrize(
        "numerator, denominator, match",
        [
            ((), ("GP1_FA1",), "non-empty"),
            (("GP1_FA1",), ("GP1_FA1",), "overlapping"),
            (("GP1_FA1", "GP1_FA1"), ("GP2_A2",), "repeats"),
        ],
    )
    def test_rejects_invalid_groups(self, numerator, denominator, match):
        with pytest.raises(ValueError, match=match):
            LogRatioDirection("bad", numerator, denominator)

    def test_rejects_peaks_absent_from_the_data(self):
        with pytest.raises(KeyError, match="GP1_FA1"):
            GALACTOSYLATION.unit_vector(GP_COLUMNS[1:])


class TestPerturbCompositions:
    @pytest.fixture
    def compositions(self):
        return _compositions(25, np.random.default_rng(1))

    def test_zero_step_is_the_identity(self, compositions):
        np.testing.assert_allclose(
            perturb_compositions(compositions, GALACTOSYLATION, 0.0),
            compositions,
            rtol=1e-12,
        )

    def test_keeps_positive_rows_with_their_original_totals(self, compositions):
        moved = perturb_compositions(compositions, SIALYLATION, 0.7)

        assert (moved.to_numpy() > 0).all()
        np.testing.assert_allclose(
            moved.sum(axis=1), compositions.sum(axis=1), rtol=1e-12
        )

    def test_moves_its_balance_by_exactly_delta_and_leaves_orthogonal_balances(
        self, compositions
    ):
        moved = perturb_compositions(compositions, GALACTOSYLATION, -0.4)
        before, after = glycan_balances(compositions), glycan_balances(moved)

        np.testing.assert_allclose(
            after[GALACTOSYLATION.name] - before[GALACTOSYLATION.name], -0.4, atol=1e-12
        )
        for direction in (G2_VS_G1, SIALYLATION):
            np.testing.assert_allclose(
                after[direction.name], before[direction.name], atol=1e-12
            )
        # A within-group log-ratio is orthogonal too.
        np.testing.assert_allclose(
            np.log(moved["GP1_FA1"] / moved["GP2_A2"]),
            np.log(compositions["GP1_FA1"] / compositions["GP2_A2"]),
            atol=1e-12,
        )

    def test_rejects_zero_abundance_instead_of_imputing(self, compositions):
        compositions.iloc[0, 0] = 0.0

        with pytest.raises(ValueError, match="strictly positive"):
            perturb_compositions(compositions, GALACTOSYLATION, 0.1)


# ---------------------------------------------------------------------------
# Participant error table
# ---------------------------------------------------------------------------


def _seed_result(
    seed: int, probabilities: np.ndarray, outcomes: np.ndarray, cohort_ids
) -> dict:
    n = len(outcomes)
    age = np.linspace(25, 70, n)
    return {
        "participant_id_test_out": np.asarray(cohort_ids),
        "test_out_true": outcomes,
        "age_test_out": age,
        "age_group_test_out": np.where(age < 40, "<40", ">40"),
        "sex_test_out": np.array(["F", "M"] * (n // 2)),
        "test_out_fold_id": np.ones(n, dtype=int),
        "test_out_pred": np.column_stack([1 - probabilities, probabilities]),
        "seed": seed,
    }


def _raw_results(
    probabilities: dict[str, np.ndarray], outcomes: np.ndarray, ids
) -> dict:
    """One held-out cohort, pipelines keyed as given, two seeds each."""
    return {
        "UK": {
            pipeline: [
                _seed_result(1, values, outcomes, ids),
                _seed_result(2, np.clip(values + 0.02, 0, 1), outcomes, ids),
            ]
            for pipeline, values in probabilities.items()
        }
    }


@pytest.fixture
def toy_components() -> pd.DataFrame:
    outcomes = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    ids = [f"p{i}" for i in range(8)]
    probabilities = {
        "A": np.array([0.90, 0.48, 0.20, 0.70, 0.10, 0.60, 0.48, 0.30]),
        "B": np.array([0.80, 0.70, 0.30, 0.20, 0.20, 0.40, 0.70, 0.10]),
    }
    return build_loco_prediction_components(
        _raw_results(probabilities, outcomes, ids),
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
    )


class TestBuildParticipantErrorTable:
    def test_classifies_with_the_strict_threshold_rule(self):
        outcomes = np.array([1, 1, 0, 0])
        components = build_loco_prediction_components(
            {
                "UK": {
                    "A": [
                        _seed_result(
                            1,
                            np.array([0.5, 0.9, 0.5, 0.1]),
                            outcomes,
                            ["c", "d", "e", "f"],
                        )
                    ]
                }
            },
            diagnostic_comparison="e",
            predictor_set="gp",
            weight_strategy="none",
        )

        table = build_participant_error_table(components).set_index("participant_id")

        # p == t is predicted negative: a false negative for a case, a true negative for a control.
        assert table.loc["c", "error_type"] == "FN"
        assert table.loc["e", "error_type"] == "TN"
        assert table.loc["c", "margin"] == 0.0 and table.loc["c", "on_boundary"]
        assert table.loc["d", "error_type"] == "TP" and table.loc["d", "margin"] > 0
        assert table.loc["f", "error_type"] == "TN" and table.loc["f", "margin"] > 0

    def test_margin_sign_agrees_with_correctness_off_the_boundary(self, toy_components):
        table = build_participant_error_table(toy_components)
        off_boundary = ~table["on_boundary"]

        np.testing.assert_array_equal(
            table.loc[off_boundary, "margin"] > 0, table.loc[off_boundary, "correct"]
        )

    def test_individual_losses_and_errors_reproduce_the_reported_metrics(
        self, toy_components
    ):
        table = build_participant_error_table(toy_components)

        for _, rows in table.groupby("pipeline"):
            y, p = rows["outcome"].to_numpy(), rows["predicted_probability"].to_numpy()
            assert rows["log_loss"].mean() == pytest.approx(
                score_binary_metric(y, p, "LogLoss")
            )
            assert rows["brier"].mean() == pytest.approx(
                score_binary_metric(y, p, "Brier")
            )
            cases = rows["outcome"].eq(1)
            assert rows.loc[cases, "error_type"].eq("FN").mean() == pytest.approx(
                score_binary_metric(y, p, "FNR")
            )

    def test_component_spread_describes_the_fold_and_seed_fits(self, toy_components):
        table = build_participant_error_table(toy_components).set_index(
            ["pipeline", "participant_id"]
        )

        # Seeds differ by +0.02, so the two-component SD is 0.02 / sqrt(2).
        assert table.loc[("A", "p0"), "component_probability_sd"] == pytest.approx(
            0.02 / np.sqrt(2)
        )
        assert table.loc[("A", "p0"), "predicted_probability"] == pytest.approx(0.91)

    def test_joins_compositions_and_balances_by_participant(self, toy_components):
        compositions = _compositions(8, np.random.default_rng(4))

        table = build_participant_error_table(toy_components, compositions)

        row = table.loc[table["participant_id"].eq("p3")].iloc[0]
        assert row["GP1_FA1"] == compositions.loc["p3", "GP1_FA1"]
        assert row[GALACTOSYLATION.name] == pytest.approx(
            GALACTOSYLATION.balance(compositions).loc["p3"]
        )

    def test_rejects_participants_without_a_composition(self, toy_components):
        with pytest.raises(KeyError, match="No composition"):
            build_participant_error_table(
                toy_components, _compositions(7, np.random.default_rng(4))
            )


# ---------------------------------------------------------------------------
# Bootstrap rates
# ---------------------------------------------------------------------------


class TestMaskedMeanSummary:
    @pytest.fixture
    def plan_and_frame(self):
        rng = np.random.default_rng(5)
        frame = pd.DataFrame(
            {
                "participant_id": [f"p{i}" for i in range(40)],
                "source_cohort": ["UK"] * 40,
                "outcome": np.repeat([1, 0], 20),
                "value": rng.integers(0, 2, size=40).astype(float),
            }
        )
        plan = create_participant_bootstrap_plan(
            frame["participant_id"],
            participant_bootstrap_strata(frame),
            n_bootstrap=50,
            random_state=0,
        )
        return plan, plan.align(frame)

    def test_percentile_interval_matches_explicitly_resampled_datasets(
        self, plan_and_frame
    ):
        plan, frame = plan_and_frame
        mask = frame["outcome"].eq(1).to_numpy()
        values = frame["value"].to_numpy()
        replicates = [values[drawn][mask[drawn]].mean() for drawn in plan.indices]

        summary = _masked_mean_summary(values, mask, plan, 0.95, "percentile")

        np.testing.assert_allclose(
            [summary["ci_low"], summary["ci_high"]],
            np.percentile(replicates, [2.5, 97.5]),
        )
        assert summary["bootstrap_standard_error"] == pytest.approx(
            np.std(replicates, ddof=1)
        )

    def test_estimate_lies_inside_its_interval(self, plan_and_frame):
        plan, frame = plan_and_frame
        mask = frame["outcome"].eq(0).to_numpy()

        summary = _masked_mean_summary(
            frame["value"].to_numpy(), mask, plan, 0.95, "bca"
        )

        assert summary["estimate"] == pytest.approx(frame.loc[mask, "value"].mean())
        assert summary["ci_low"] <= summary["estimate"] <= summary["ci_high"]

    def test_an_empty_region_is_not_estimable(self, plan_and_frame):
        plan, frame = plan_and_frame

        summary = _masked_mean_summary(
            frame["value"].to_numpy(),
            np.zeros(len(frame), dtype=bool),
            plan,
            0.95,
            "bca",
        )

        assert np.isnan(summary["estimate"]) and np.isnan(summary["ci_low"])


# ---------------------------------------------------------------------------
# Feature-conditioned errors, transitions, and profiles
# ---------------------------------------------------------------------------


@pytest.fixture
def study_table() -> pd.DataFrame:
    """Two cohorts, two pipelines, 120 participants with a balance-related signal."""
    rng = np.random.default_rng(6)
    frames = []
    compositions = []
    for cohort in ("UK", "NL"):
        n = 60
        ids = [f"{cohort}{i}" for i in range(n)]
        comp = _compositions(n, rng, cohort)
        compositions.append(comp)
        outcomes = np.repeat([1, 0], n // 2)
        score = GALACTOSYLATION.balance(comp).to_numpy()
        logits = {
            "LR+CLR": 1.5 * (outcomes - 0.5) + 2 * score,
            "XB+CLR": 1.0 * (outcomes - 0.5) - score,
        }
        for pipeline, logit in logits.items():
            probability = 1 / (1 + np.exp(-(logit + rng.normal(0, 0.8, n))))
            for seed in (1, 2):
                frames.append(
                    pd.DataFrame(
                        {
                            "participant_id": ids,
                            "diagnostic_comparison": "ibd_vs_sc",
                            "held_out_cohort": cohort,
                            "source_cohort": cohort,
                            "split": "test_out",
                            "outcome": outcomes,
                            "age": np.linspace(20, 75, n),
                            "age_group": np.where(
                                np.linspace(20, 75, n) < 40, "<40", ">40"
                            ),
                            "sex": np.tile(["F", "M"], n // 2),
                            "pipeline": pipeline,
                            "predictor_set": "gp_demographic",
                            "weight_strategy": "none",
                            "training_objective": "erm",
                            "selection_strategy": "frozen",
                            "threshold_strategy": "fixed_0.5",
                            "threshold": 0.5,
                            "deployment_mode": "ready_made",
                            "seed": seed,
                            "fold_id": 1,
                            "predicted_probability": np.clip(
                                probability + 0.01 * seed, 0, 1
                            ),
                        }
                    )
                )
    return build_participant_error_table(
        pd.concat(frames, ignore_index=True), pd.concat(compositions)
    )


class TestFeatureConditionedErrorRates:
    def test_rates_count_cases_for_fnr_and_controls_for_fpr(self, study_table):
        rates = feature_conditioned_error_rates(
            study_table, GALACTOSYLATION.name, n_bins=3, n_bootstrap=50, random_state=0
        )
        row = rates.loc[
            rates["pipeline"].eq("LR+CLR")
            & rates["held_out_cohort"].eq("UK")
            & rates["region"].eq(0)
            & rates["error_rate"].eq("FNR")
        ].iloc[0]
        uk = study_table.loc[
            study_table["pipeline"].eq("LR+CLR")
            & study_table["held_out_cohort"].eq("UK")
        ]
        edges = uk[GALACTOSYLATION.name].quantile([0, 1 / 3]).to_numpy()
        in_region = uk[GALACTOSYLATION.name].between(edges[0], edges[1]) & uk[
            "outcome"
        ].eq(1)

        assert row["n"] == int(in_region.sum())
        assert row["n_errors"] == int((~uk.loc[in_region, "correct"]).sum())
        assert row["estimate"] == pytest.approx(row["n_errors"] / row["n"])
        assert set(rates["outcome_class"]) == {"case", "control"}

    def test_categorical_regions_and_support_flags(self, study_table):
        rates = feature_conditioned_error_rates(
            study_table,
            "sex",
            categorical=True,
            min_per_class=20,
            n_bootstrap=50,
            random_state=0,
        )

        assert set(rates["region"]) == {"F", "M"}
        # 30 per outcome class per cohort with alternating sex: 15 per cell.
        assert rates["n"].eq(15).all()
        assert rates["support_flag"].eq("LOW SUPPORT").all()

    def test_is_deterministic_under_a_fixed_seed(self, study_table):
        first = feature_conditioned_error_rates(
            study_table, "age", n_bootstrap=40, random_state=3
        )
        second = feature_conditioned_error_rates(
            study_table, "age", n_bootstrap=40, random_state=3
        )

        pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Perturbed ensembles on a synthetic LOCO result
# ---------------------------------------------------------------------------


def _clr(values) -> np.ndarray:
    logged = np.log(np.asarray(values, dtype=float))
    return logged - logged.mean(axis=1, keepdims=True)


def _log_pipeline() -> Pipeline:
    return Pipeline([("clr", FunctionTransformer(_clr)), ("scaler", StandardScaler())])


def _synthetic_loco(processor_factory=_log_pipeline, predictor_set="gp_demographic"):
    """Two held-out cohorts, one seed, two folds of logistic regression on log GPs."""
    rng = np.random.default_rng(7)
    cohorts_frames = {
        cohort: _compositions(40, rng, cohort) for cohort in ("UK", "NL", "US")
    }
    compositions = pd.concat(cohorts_frames.values())
    cohorts = pd.Series(
        np.repeat(list(cohorts_frames), 40), index=compositions.index, name="Cohort"
    )
    signal = GALACTOSYLATION.balance(compositions)
    outcomes = pd.Series(
        (signal + rng.normal(0, 0.15, len(signal)) > signal.median()).astype(int),
        index=compositions.index,
    )
    covariates = pd.DataFrame(
        rng.normal(size=(len(compositions), 2)), index=compositions.index
    )

    raw = {}
    for held_out in ("UK", "NL"):
        train_ids = compositions.index[cohorts.ne(held_out)]
        test_ids = compositions.index[cohorts.eq(held_out)]
        X_test, Z_test = compositions.loc[test_ids], covariates.loc[test_ids].to_numpy()
        models, processors, predictions = [], [], []
        for fold in range(2):
            fold_ids = train_ids[fold::2]
            processor = processor_factory().fit(compositions.loc[fold_ids])
            features = np.asarray(processor.transform(compositions.loc[fold_ids]))
            if predictor_set == "gp_demographic":
                features = np.hstack([features, covariates.loc[fold_ids].to_numpy()])
            model = LogisticRegression(C=1.0).fit(features, outcomes.loc[fold_ids])
            test_features = np.asarray(processor.transform(X_test))
            if predictor_set == "gp_demographic":
                test_features = np.hstack([test_features, Z_test])
            models.append(model)
            processors.append(processor)
            predictions.append(model.predict_proba(test_features))
        n = len(test_ids)
        age = np.linspace(20, 75, n)
        raw[held_out] = {
            "LR+Log": [
                {
                    "model": models,
                    "processor": processors,
                    "X_test_out": X_test,
                    "Z_test_out": Z_test,
                    "test_out_pred": np.vstack(predictions),
                    "test_out_fold_id": np.repeat([1, 2], n),
                    "participant_id_test_out": np.tile(test_ids.to_numpy(), 2),
                    "test_out_true": np.tile(outcomes.loc[test_ids].to_numpy(), 2),
                    "age_test_out": np.tile(age, 2),
                    "age_group_test_out": np.tile(np.where(age < 40, "<40", ">40"), 2),
                    "sex_test_out": np.tile(np.array(["F", "M"] * (n // 2)), 2),
                    "predictor_set": predictor_set,
                    "weight_strategy": "none",
                    "seed": 0,
                }
            ]
        }
    return {"raw": raw}, compositions, cohorts


# ---------------------------------------------------------------------------
# Real LOCO fits: the scale-uncertain CLR and XGBoost replay exactly
# ---------------------------------------------------------------------------

WORKBOOK = "ibd_biom_prospective_dataset_baseline.xlsx"


class TestCohortSpecificThresholds:
    """Development-selected thresholds differ by held-out cohort within one configuration."""

    @pytest.fixture
    def per_cohort(self, study_table):
        thresholds = {"UK": 0.35, "NL": 0.6}
        table = study_table.assign(
            threshold=study_table["held_out_cohort"].map(thresholds)
        )
        rebuilt = table.drop(
            columns=[
                "predicted_positive",
                "correct",
                "error_type",
                "margin",
                "on_boundary",
                "log_loss",
                "brier",
            ]
        )
        from ibd_biom_glycoda.evaluation.error_analysis import _classification_columns

        return rebuilt.assign(
            **_classification_columns(
                rebuilt["predicted_probability"].to_numpy(),
                rebuilt["outcome"].to_numpy(dtype=int),
                rebuilt["threshold"].to_numpy(),
            )
        )

    def test_one_plan_covers_every_cohort_of_a_configuration(self, per_cohort):
        diagnostic = per_cohort.loc[per_cohort["pipeline"].eq("LR+CLR")]
        plan = create_participant_bootstrap_plan(
            diagnostic["participant_id"],
            participant_bootstrap_strata(diagnostic),
            n_bootstrap=30,
            random_state=0,
        )

        rates = feature_conditioned_error_rates(
            per_cohort, "sex", categorical=True, plan=plan
        )
        summary = summarize_error_transitions(
            classify_error_transitions(per_cohort, "pipeline", "LR+CLR", "XB+CLR"),
            subgroup_dimensions=("overall",),
            plan=plan,
        )

        assert set(rates["held_out_cohort"]) == {"UK", "NL"}
        assert set(summary["held_out_cohort"]) == {"UK", "NL"}

    def test_each_row_is_classified_at_its_own_cohort_threshold(self, per_cohort):
        uk = per_cohort.loc[per_cohort["held_out_cohort"].eq("UK")]

        np.testing.assert_array_equal(
            uk["predicted_positive"], uk["predicted_probability"] > 0.35
        )


# ---------------------------------------------------------------------------
# Between-group gaps: ranking versus operating point, and standardization
# ---------------------------------------------------------------------------


def _group_table(
    groups: dict[str, tuple], threshold: float, cohort: str = "UK", extra=None
) -> pd.DataFrame:
    """Error table for one configuration from ``{sex: (scores, outcomes)}``."""
    frames = []
    for sex, (scores, outcomes) in groups.items():
        n = len(scores)
        frames.append(
            pd.DataFrame(
                {
                    "participant_id": [f"{cohort}{sex}{i}" for i in range(n)],
                    "diagnostic_comparison": "ibd_vs_sc",
                    "held_out_cohort": cohort,
                    "source_cohort": cohort,
                    "split": "test_out",
                    "outcome": np.asarray(outcomes, dtype=int),
                    "age": 40.0,
                    "age_group": "<40",
                    "sex": sex,
                    "pipeline": "LR+CLR",
                    "predictor_set": "gp_demographic",
                    "weight_strategy": "none",
                    "training_objective": "erm",
                    "selection_strategy": "frozen",
                    "threshold_strategy": "fixed",
                    "threshold": threshold,
                    "deployment_mode": "ready_made",
                    "seed": 1,
                    "fold_id": 1,
                    "predicted_probability": np.asarray(scores, dtype=float),
                }
            )
        )
    table = build_participant_error_table(pd.concat(frames, ignore_index=True))
    if extra is not None:
        table = table.assign(**extra(table))
    return table


def _components(result: pd.DataFrame, error_rate: str = "FNR") -> dict[str, float]:
    rows = result.loc[result["error_rate"].eq(error_rate)]
    return dict(zip(rows["component"], rows["estimate"], strict=True))


def _brute_best(xs, ys, target, highest=True):
    """Extreme y over every segment of the curve through (xs, ys) covering x = target."""
    values = []
    for i in range(len(xs) - 1):
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if min(x0, x1) <= target <= max(x0, x1):
            values += (
                [y0, y1] if x0 == x1 else [y0 + (y1 - y0) * (target - x0) / (x1 - x0)]
            )
    return max(values) if highest else min(values)


class TestDecomposeGroupErrorGaps:
    KNOWN: ClassVar[dict[str, tuple[list[float], list[int]]]] = {
        "F": ([0.9, 0.6, 0.4, 0.2, 0.7, 0.3, 0.1], [1, 1, 1, 1, 0, 0, 0]),
        "M": ([0.9, 0.8, 0.7, 0.6, 0.65, 0.5, 0.1], [1, 1, 1, 1, 0, 0, 0]),
    }

    def test_known_answer(self):
        result = decompose_group_error_gaps(
            _group_table(self.KNOWN, 0.55), n_bootstrap=20
        )

        assert _components(result, "FNR") == pytest.approx(
            {
                "gap": 0.5,
                "ranking": 0.25,
                "operating": 0.25,
                "ranking_reverse": 0.5,
                "operating_reverse": 0.0,
                "rate_first": 0.5,
                "rate_second": 0.0,
            }
        )
        assert _components(result, "FPR") == pytest.approx(
            {
                "gap": 0.0,
                "ranking": 1 / 3,
                "operating": -1 / 3,
                "ranking_reverse": 1 / 3,
                "operating_reverse": -1 / 3,
                "rate_first": 1 / 3,
                "rate_second": 1 / 3,
            }
        )
        row = result.iloc[0]
        assert (row["n_first_cases"], row["n_first_controls"]) == (4, 3)

    @pytest.mark.parametrize("seed", range(12))
    def test_components_add_up_and_match_a_brute_force_roc_reading(self, seed):
        rng = np.random.default_rng(seed)
        groups = {
            sex: (np.round(rng.uniform(size=n), 1), rng.integers(0, 2, size=n))
            for sex, n in (("F", 25), ("M", 30))
        }
        for _, outcomes in groups.values():
            outcomes[:2] = [0, 1]
        threshold = 0.45
        result = decompose_group_error_gaps(
            _group_table(groups, threshold), n_bootstrap=20
        )

        rates, curves = {}, {}
        for sex, (scores, outcomes) in groups.items():
            rates[sex] = (
                (scores[outcomes == 1] > threshold).mean(),
                (scores[outcomes == 0] > threshold).mean(),
            )
            fpr, tpr, _ = roc_curve(outcomes, scores, drop_intermediate=False)
            curves[sex] = (fpr, tpr)
        for error_rate in ("FNR", "FPR"):
            parts = _components(result, error_rate)
            assert parts["ranking"] + parts["operating"] == pytest.approx(parts["gap"])
            assert parts["ranking_reverse"] + parts[
                "operating_reverse"
            ] == pytest.approx(parts["gap"])
        (tpr_m, fpr_m) = rates["M"]
        best_tpr = _brute_best(*curves["F"], fpr_m)
        best_fpr = _brute_best(curves["F"][1], curves["F"][0], tpr_m, highest=False)
        assert _components(result, "FNR")["ranking"] == pytest.approx(tpr_m - best_tpr)
        assert _components(result, "FPR")["ranking"] == pytest.approx(best_fpr - fpr_m)

    def test_identical_rocs_leave_only_the_operating_point(self):
        rng = np.random.default_rng(3)
        scores = rng.uniform(0.05, 0.95, size=60)
        outcomes = rng.integers(0, 2, size=60)
        # Just above a control, so the second group sits at the top of a
        # vertical ROC segment; the first group's scores are a monotone
        # transform, so both groups share one ROC.
        controls = np.sort(scores[outcomes == 0])
        threshold = controls[len(controls) // 2] + 1e-9
        groups = {"F": (scores**2, outcomes), "M": (scores, outcomes)}

        fnr = _components(
            decompose_group_error_gaps(_group_table(groups, threshold), n_bootstrap=20)
        )

        assert fnr["gap"] > 0
        assert fnr["ranking"] == pytest.approx(0.0, abs=1e-12)
        assert fnr["operating"] == pytest.approx(fnr["gap"])

    def test_swapping_groups_maps_the_forward_onto_the_reverse_order(self):
        table = _group_table(self.KNOWN, 0.55)
        forward = _components(decompose_group_error_gaps(table, n_bootstrap=20))
        swapped = _components(
            decompose_group_error_gaps(
                table, first_group="M", second_group="F", n_bootstrap=20
            )
        )

        assert swapped["gap"] == pytest.approx(-forward["gap"])
        assert swapped["ranking"] == pytest.approx(-forward["ranking_reverse"])
        assert swapped["operating"] == pytest.approx(-forward["operating_reverse"])

    def test_interval_matches_explicitly_resampled_datasets(self):
        rng = np.random.default_rng(8)
        groups = {
            sex: (rng.uniform(size=40), np.repeat([1, 0], 20)) for sex in ("F", "M")
        }
        table = _group_table(groups, 0.5)
        plan = create_participant_bootstrap_plan(
            table["participant_id"],
            participant_bootstrap_strata(table),
            n_bootstrap=60,
            random_state=1,
        )
        aligned = plan.align(table)

        result = decompose_group_error_gaps(
            table, plan=plan, interval_method="percentile"
        )

        def fnr_gap(frame):
            cases = frame["outcome"].eq(1)
            missed = cases & (frame["predicted_probability"] <= 0.5)
            female = frame["sex"].eq("F")
            return (
                missed[female].sum() / cases[female].sum()
                - missed[~female].sum() / cases[~female].sum()
            )

        replicates = [fnr_gap(aligned.iloc[drawn]) for drawn in plan.indices]
        gap = result.loc[
            result["error_rate"].eq("FNR") & result["component"].eq("gap")
        ].iloc[0]
        assert gap["bootstrap_standard_error"] == pytest.approx(
            np.std(replicates, ddof=1)
        )
        assert [gap["ci_low"], gap["ci_high"]] == pytest.approx(
            np.percentile(replicates, [2.5, 97.5])
        )

    def test_rejects_invalid_arguments(self):
        table = _group_table(self.KNOWN, 0.55)
        with pytest.raises(ValueError, match="differ"):
            decompose_group_error_gaps(table, first_group="F", second_group="F")
        with pytest.raises(ValueError, match="error_rates"):
            decompose_group_error_gaps(table, error_rates=("PPV",))


# ---------------------------------------------------------------------------
# Confidently wrong predictions
# ---------------------------------------------------------------------------


class TestConfidentErrors:
    def test_labels_errors_by_distance_from_the_threshold(self, toy_components):
        table = build_participant_error_table(toy_components)
        labeled = classify_prediction_confidence(
            table.loc[table["pipeline"].eq("A")]
        ).set_index("participant_id")

        # Ensemble probabilities are the seed values plus 0.01; the threshold is 0.5.
        assert (
            labeled.loc["p2", "confidence_group"] == "confident_error"
        )  # case at 0.21: 1.3 logits below
        assert labeled.loc["p1", "confidence_group"] == "near_error"  # case at 0.49
        assert labeled.loc["p5", "confidence_group"] == "near_error"  # control at 0.61
        assert (
            labeled.loc[["p0", "p3", "p4", "p6", "p7"], "confidence_group"]
            .eq("correct")
            .all()
        )
        assert not labeled.loc[labeled["correct"], "every_component_wrong"].any()

    def test_marks_errors_that_every_component_fit_makes(self):
        outcomes = np.array([1, 1])
        components = build_loco_prediction_components(
            {
                "UK": {
                    "A": [
                        _seed_result(1, np.array([0.45, 0.20]), outcomes, ["a", "b"]),
                        _seed_result(2, np.array([0.55, 0.30]), outcomes, ["a", "b"]),
                    ]
                }
            },
            diagnostic_comparison="e",
            predictor_set="gp",
            weight_strategy="none",
        )
        labeled = classify_prediction_confidence(
            build_participant_error_table(components)
        ).set_index("participant_id")

        # "a" is missed by the ensemble (p = t) although one component detects it.
        assert (
            labeled.loc["a", "error_type"] == "FN"
            and not labeled.loc["a", "every_component_wrong"]
        )
        assert labeled.loc["b", "every_component_wrong"]

    def test_margin_zero_makes_every_off_boundary_error_confident_and_negative_is_rejected(
        self, toy_components
    ):
        table = build_participant_error_table(toy_components)
        labeled = classify_prediction_confidence(table, confident_margin=0.0)
        wrong = ~labeled["correct"] & ~labeled["on_boundary"]
        assert labeled.loc[wrong, "confidence_group"].eq("confident_error").all()
        with pytest.raises(ValueError):
            classify_prediction_confidence(table, confident_margin=-1.0)

    def test_summary_counts_and_extremes_per_outcome_class(self, toy_components):
        table = build_participant_error_table(toy_components)
        summary = summarize_confident_errors(
            table.loc[table["pipeline"].eq("A")]
        ).set_index("outcome_class")

        cases, controls = summary.loc["case"], summary.loc["control"]
        assert (cases["n"], cases["n_errors"], cases["n_confident"]) == (4, 2, 1)
        assert cases["confident_share_of_errors"] == pytest.approx(0.5)
        assert cases["largest_error_margin"] == pytest.approx(-np.log(0.21 / 0.79))
        assert cases["most_extreme_error_probability"] == pytest.approx(0.21)
        assert cases["every_component_wrong_confident"] == 1.0
        assert (controls["n_errors"], controls["n_confident"]) == (1, 0)
        assert controls["most_extreme_error_probability"] == pytest.approx(0.61)
        assert np.isnan(controls["every_component_wrong_confident"])


def _error_frame(probabilities, outcomes, threshold) -> pd.DataFrame:
    logit = np.log(probabilities / (1 - probabilities)) - np.log(
        threshold / (1 - threshold)
    )
    return pd.DataFrame(
        {
            **{column: "x" for column in _CONFIGURATION_KEY},
            "held_out_cohort": "UK",
            "outcome": outcomes,
            "predicted_probability": probabilities,
            "threshold": threshold,
            "margin": (2 * outcomes - 1) * logit,
        }
    )


class TestExpectedConfidentErrors:
    def test_counts_match_the_confidence_labels(self, toy_components):
        table = build_participant_error_table(toy_components)
        table = table.loc[table["pipeline"].eq("A")]

        result = expected_confident_errors(table).set_index("error_type")

        labeled = classify_prediction_confidence(table)
        confident = labeled.loc[
            labeled["confidence_group"].eq("confident_error"), "error_type"
        ]
        assert result.loc["FP", "n_confident"] == confident.eq("FP").sum()
        assert result.loc["FN", "n_confident"] == confident.eq("FN").sum()
        # Around a threshold of 0.5, 0.91 lies above the upper cutoff and
        # 0.21 (a case) and 0.11 (a control) below the lower one.
        assert result.loc["FP", "probability_cutoff"] == pytest.approx(
            1 / (1 + np.exp(-1))
        )
        assert result.loc["FP", "n_beyond_cutoff"] == 1
        assert result.loc["FP", "expected_confident"] == pytest.approx(0.09)
        assert result.loc["FN", "n_beyond_cutoff"] == 2
        assert result.loc["FN", "expected_confident"] == pytest.approx(0.32)

    def test_constant_probabilities_give_the_binomial_range(self):
        probabilities = np.full(60, 0.9)
        frame = _error_frame(probabilities, np.ones(60, dtype=int), threshold=0.3)

        result = expected_confident_errors(frame).set_index("error_type")

        low, high = stats.binom.ppf([0.025, 0.975], 60, 0.1)
        assert result.loc["FP", "n_beyond_cutoff"] == 60
        assert result.loc["FP", "expected_confident"] == pytest.approx(6.0)
        assert (result.loc["FP", "range_low"], result.loc["FP", "range_high"]) == (
            low,
            high,
        )
        assert result.loc["FN", "n_beyond_cutoff"] == 0
        assert (result.loc["FN", "range_low"], result.loc["FN", "range_high"]) == (0, 0)

    def test_range_covers_counts_from_calibrated_probabilities(self):
        rng = np.random.default_rng(11)
        probabilities = rng.uniform(0.75, 0.99, 80)
        frame = _error_frame(probabilities, np.ones(80, dtype=int), threshold=0.5)
        row = expected_confident_errors(frame).set_index("error_type").loc["FP"]

        in_range = probabilities > 1 / (1 + np.exp(-1))
        controls = (rng.random((4_000, in_range.sum())) > probabilities[in_range]).sum(
            axis=1
        )

        covered = (controls >= row["range_low"]) & (controls <= row["range_high"])
        assert covered.mean() >= 0.95
        assert controls.mean() == pytest.approx(row["expected_confident"], rel=0.05)

    def test_rejects_invalid_settings(self, toy_components):
        table = build_participant_error_table(toy_components)
        with pytest.raises(ValueError):
            expected_confident_errors(table, confident_margin=-1.0)
        with pytest.raises(ValueError):
            expected_confident_errors(table, alpha=1.0)
        with pytest.raises(KeyError):
            expected_confident_errors(table.drop(columns="margin"))
