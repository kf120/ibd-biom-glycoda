"""End-to-end tests for participant-assessment orchestration."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.data.diagnostic_comparisons import SCREENING_OPERATING_POINT
from ibd_biom_glycoda.evaluation.assessment import (
    ASSESSMENT_SCHEMA_VERSION,
    AssessmentSpecification,
    ConfigurationComparisonSpec,
    SubgroupContrastSpec,
    SubgroupGapChangeSpec,
    assess_loco_configurations,
    assess_loco_results,
    run_participant_assessment,
)
from ibd_biom_glycoda.evaluation.metrics import (
    MIN_CASES_FOR_SUPPORT,
    MIN_CONTROLS_FOR_SUPPORT,
)
from ibd_biom_glycoda.evaluation.participant_predictions import (
    build_loco_prediction_components,
    score_binary_metrics,
)
from ibd_biom_glycoda.evaluation.subgroup_assessment import (
    evaluate_subgroup_gap_changes,
)


def _seed_result(seed: int, probabilities: np.ndarray) -> dict:
    outcomes = np.tile([0, 1], 4)
    return {
        "participant_id_test_in": np.array([f"i{i}" for i in range(8)]),
        "test_in_true": outcomes,
        "age_test_in": np.array([30, 31, 32, 33, 50, 51, 52, 53]),
        "age_group_test_in": np.array(["<40"] * 4 + [">40"] * 4),
        "sex_test_in": np.array(["F", "F", "M", "M"] * 2),
        "test_in_fold_id": np.tile([1, 1, 2, 2], 2),
        "test_in_pred": np.column_stack([1 - probabilities, probabilities]),
        "V_test_in": np.eye(2)[np.repeat([0, 1], 4)],
        "cohort_locations": ["IT", "US"],
        "participant_id_test_out": np.array([f"p{i}" for i in range(8)]),
        "test_out_true": outcomes,
        "age_test_out": np.array([30, 31, 32, 33, 50, 51, 52, 53]),
        "age_group_test_out": np.array(["<40"] * 4 + [">40"] * 4),
        "sex_test_out": np.array(["F", "F", "M", "M"] * 2),
        "test_out_fold_id": np.ones(8, dtype=int),
        "test_out_pred": np.column_stack([1 - probabilities, probabilities]),
        "seed": seed,
    }


@pytest.fixture
def raw_results() -> dict:
    strong = np.array([0.1, 0.9, 0.2, 0.8, 0.4, 0.6, 0.3, 0.7])
    weak = np.array([0.4, 0.6] * 4)
    return {
        "UK": {
            "A": [_seed_result(1, strong), _seed_result(2, strong + 0.01)],
            "B": [_seed_result(1, weak), _seed_result(2, weak + 0.01)],
        }
    }


@pytest.fixture
def components(raw_results) -> pd.DataFrame:
    return build_loco_prediction_components(
        raw_results,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
    )


@pytest.fixture
def specification() -> AssessmentSpecification:
    return AssessmentSpecification(
        metrics=("Brier",),
        configuration_comparisons=(
            ConfigurationComparisonSpec(
                comparison_column="pipeline",
                reference_value="A",
                candidate_values=("B",),
            ),
        ),
        subgroup_contrasts=(
            SubgroupContrastSpec(
                subgroup_dimension="age",
                first_group="<40",
                second_group=">40",
            ),
        ),
        n_bootstrap=20,
        bootstrap_random_state=7,
    )


def test_orchestrator_is_invariant_to_component_row_order(components, specification):
    first = run_participant_assessment(components, specification)
    second = run_participant_assessment(
        components.sample(frac=1, random_state=11), specification
    )

    prediction_order = ["pipeline", "participant_id"]
    pd.testing.assert_frame_equal(
        first.predictions.sort_values(prediction_order).reset_index(drop=True),
        second.predictions.sort_values(prediction_order).reset_index(drop=True),
    )
    subgroup_order = ["pipeline", "subgroup_dimension", "subgroup", "metric"]
    pd.testing.assert_frame_equal(
        first.subgroup_performance.sort_values(subgroup_order).reset_index(drop=True),
        second.subgroup_performance.sort_values(subgroup_order).reset_index(drop=True),
    )


def test_raw_loco_convenience_matches_component_orchestrator(
    raw_results, components, specification
):
    expected = run_participant_assessment(components, specification)
    observed = assess_loco_results(
        raw_results,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        specification=specification,
    )

    pd.testing.assert_frame_equal(observed.predictions, expected.predictions)
    pd.testing.assert_frame_equal(
        observed.configuration_comparisons,
        expected.configuration_comparisons,
    )


def test_orchestrator_materializes_ensemble_generalization_gaps(
    raw_results, specification
):
    result = assess_loco_results(
        raw_results,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        specification=specification,
        splits=("test_in", "test_out"),
    )

    assert set(result.predictions["split"]) == {"test_in", "test_out"}
    assert not result.generalization_gaps.empty
    assert set(result.generalization_gaps["metric"]) == {"AUROC", "LogLoss"}
    assert set(result.generalization_gaps["subgroup_dimension"]) == {
        "overall",
        "age_sex",
    }
    assert result.provenance.evaluation_splits == ("test_in", "test_out")

    parallel = assess_loco_results(
        raw_results,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        specification=replace(specification, n_jobs=2),
        splits=("test_in", "test_out"),
    )
    pd.testing.assert_frame_equal(
        parallel.generalization_gaps,
        result.generalization_gaps,
    )


def test_orchestrator_fails_when_declared_subgroup_is_absent(components):
    specification = AssessmentSpecification(
        metrics=("Brier",),
        subgroup_contrasts=(
            SubgroupContrastSpec(
                subgroup_dimension="age",
                first_group="<20",
                second_group=">40",
            ),
        ),
        n_bootstrap=10,
    )

    with pytest.raises(KeyError, match="absent from 'age'"):
        run_participant_assessment(components, specification)


def test_specification_rejects_scientifically_incompatible_comparison():
    with pytest.raises(KeyError, match="comparison_column"):
        ConfigurationComparisonSpec(
            comparison_column="diagnostic_comparison",
            reference_value="ibd_vs_sc",
        )


def test_specification_rejects_a_bare_metric_string():
    with pytest.raises(TypeError, match="metrics must be a sequence"):
        AssessmentSpecification(metrics="Brier")


def test_optional_comparison_artifacts_are_empty_when_not_declared(components):
    specification = AssessmentSpecification(
        metrics=("Brier",),
        n_bootstrap=10,
    )

    result = run_participant_assessment(components, specification)

    assert result.subgroup_gaps.empty
    assert result.configuration_comparisons.empty
    assert result.subgroup_gap_changes.empty


def test_parallel_assessment_matches_sequential_result(components, specification):
    serial_specification = replace(
        specification,
        metrics=(
            "AUROC",
            "Brier",
            "CalibrationIntercept",
            "CalibrationSlope",
            "Sensitivity",
            "Specificity",
            "MeanScoreCases",
            "MeanScoreControls",
        ),
        n_bootstrap=5,
    )
    sequential = run_participant_assessment(components, serial_specification)
    parallel = run_participant_assessment(
        components,
        replace(serial_specification, n_jobs=2),
    )

    table_names = (
        "predictions",
        "subgroup_performance",
        "subgroup_gaps",
        "generalization_gaps",
        "configuration_comparisons",
    )
    for table_name in table_names:
        pd.testing.assert_frame_equal(
            getattr(parallel, table_name),
            getattr(sequential, table_name),
        )
    assert parallel.provenance.n_jobs == 2


def test_specification_rejects_zero_parallel_workers():
    with pytest.raises(ValueError, match="n_jobs must not be zero"):
        AssessmentSpecification(n_jobs=0)


def _labeled(raw_results: dict, **labels) -> dict:
    """Copy ``raw_results`` with fit-time configuration labels recorded."""
    return {
        cohort: {
            pipeline: [{**seed_result, **labels} for seed_result in seed_results]
            for pipeline, seed_results in pipelines.items()
        }
        for cohort, pipelines in raw_results.items()
    }


def _with_probabilities(raw_results: dict, probabilities: np.ndarray) -> dict:
    """Copy ``raw_results`` with every held-out prediction replaced."""
    return {
        cohort: {
            pipeline: [
                {
                    **seed_result,
                    "test_out_pred": np.column_stack(
                        [1 - probabilities, probabilities]
                    ),
                }
                for seed_result in seed_results
            ]
            for pipeline, seed_results in pipelines.items()
        }
        for cohort, pipelines in raw_results.items()
    }


class TestAssessLocoConfigurations:
    """Several LOCO runs assessed together and compared on shared participants."""

    @staticmethod
    def _runs(raw_results):
        demographic = _with_probabilities(raw_results, np.array([0.45, 0.55] * 4))
        return {
            ("gp_demographic", "none"): _labeled(
                raw_results, predictor_set="gp_demographic", weight_strategy="none"
            ),
            ("demographic", "none"): _labeled(
                demographic, predictor_set="demographic", weight_strategy="none"
            ),
        }

    @staticmethod
    def _specification():
        return AssessmentSpecification(
            metrics=("AUROC", "Brier"),
            configuration_comparisons=(
                ConfigurationComparisonSpec(
                    comparison_column="predictor_set",
                    reference_value="demographic",
                ),
            ),
            n_bootstrap=20,
            bootstrap_random_state=7,
        )

    def test_paired_difference_is_candidate_minus_reference_per_pipeline(
        self, raw_results
    ):
        result = assess_loco_configurations(
            self._runs(raw_results),
            diagnostic_comparison="ibd_vs_sc",
            specification=self._specification(),
        )

        assert set(result.predictions["predictor_set"]) == {
            "gp_demographic",
            "demographic",
        }
        comparisons = result.configuration_comparisons
        assert set(comparisons["pipeline"]) == {"A", "B"}
        assert (comparisons["n_participants_paired"] == 8).all()
        overall = result.subgroup_performance.loc[
            result.subgroup_performance["subgroup_dimension"].eq("overall")
        ].set_index(["pipeline", "predictor_set", "metric"])["estimate"]
        for row in comparisons.itertuples():
            expected = (
                overall[(row.pipeline, "gp_demographic", row.metric)]
                - overall[(row.pipeline, "demographic", row.metric)]
            )
            assert row.estimate_candidate_minus_reference == pytest.approx(expected)

    def test_matches_assessing_concatenated_components(self, raw_results):
        runs = self._runs(raw_results)
        specification = self._specification()
        components = pd.concat(
            [
                build_loco_prediction_components(
                    results,
                    diagnostic_comparison="ibd_vs_sc",
                    predictor_set=predictor_set,
                    weight_strategy=weight_strategy,
                )
                for (predictor_set, weight_strategy), results in runs.items()
            ],
            ignore_index=True,
        )

        expected = run_participant_assessment(components, specification)
        observed = assess_loco_configurations(
            runs, diagnostic_comparison="ibd_vs_sc", specification=specification
        )

        pd.testing.assert_frame_equal(
            observed.configuration_comparisons, expected.configuration_comparisons
        )

    def test_rejects_a_key_that_contradicts_the_recorded_fit(self, raw_results):
        runs = {
            ("demographic", "none"): _labeled(
                raw_results, predictor_set="gp", weight_strategy="none"
            )
        }

        with pytest.raises(ValueError, match="fitted with predictor_set='gp'"):
            assess_loco_configurations(runs, diagnostic_comparison="ibd_vs_sc")

    def test_rejects_a_mislabeled_weight_strategy(self, raw_results):
        runs = {
            ("gp", "none"): _labeled(
                raw_results, predictor_set="gp", weight_strategy="disease_age_sex_sqrt"
            )
        }

        with pytest.raises(ValueError, match="weight_strategy"):
            assess_loco_configurations(runs, diagnostic_comparison="ibd_vs_sc")

    @pytest.mark.parametrize(
        ("runs", "error"),
        [({}, ValueError), ({"gp": {}}, TypeError)],
    )
    def test_rejects_empty_or_malformed_input(self, runs, error):
        with pytest.raises(error):
            assess_loco_configurations(runs, diagnostic_comparison="ibd_vs_sc")


def test_covariate_auroc_gap_is_an_assessment_metric():
    specification = AssessmentSpecification(metrics=("AUROC", "CovariateAUROCGap"))
    assert "CovariateAUROCGap" in specification.metrics


def test_screening_thresholds_are_selected_on_development_and_applied_to_held_out(
    raw_results, specification
):
    result = assess_loco_results(
        raw_results,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        specification=specification,
        operating_point=SCREENING_OPERATING_POINT,
    )

    thresholds = result.operating_thresholds.set_index("pipeline")["threshold"]
    applied = result.predictions.groupby("pipeline")["threshold"].unique()
    assert set(result.predictions["split"]) == {"test_out"}
    assert result.provenance.threshold_strategies == ("sensitivity_0.90_development",)
    for pipeline, values in applied.items():
        assert list(values) == [thresholds[pipeline]]
    assert result.operating_thresholds["development_sensitivity"].ge(0.90).all()
    comparison = result.configuration_comparisons.iloc[0]
    assert {
        comparison["threshold_candidate"],
        comparison["threshold_reference"],
    } == set(thresholds)


def test_a_fixed_threshold_leaves_no_operating_threshold_table(
    raw_results, specification
):
    result = assess_loco_results(
        raw_results,
        diagnostic_comparison="ibd_vs_sc",
        predictor_set="gp_demographic",
        weight_strategy="none",
        specification=specification,
    )

    assert result.operating_thresholds.empty
    assert result.provenance.threshold_strategies == ("fixed_0.5",)


def test_screening_and_fixed_thresholds_are_mutually_exclusive(raw_results):
    with pytest.raises(ValueError, match="not both"):
        assess_loco_results(
            raw_results,
            diagnostic_comparison="ibd_vs_sc",
            predictor_set="gp_demographic",
            weight_strategy="none",
            threshold=0.3,
            operating_point=SCREENING_OPERATING_POINT,
        )


def test_per_run_threshold_selection_matches_selection_on_all_runs(
    raw_results, specification
):
    """Selecting run by run (to bound memory) must not change any threshold."""
    from ibd_biom_glycoda.evaluation.participant_predictions import (
        apply_development_thresholds,
    )

    runs = {("gp_demographic", "none"): raw_results, ("gp", "none"): raw_results}
    result = assess_loco_configurations(
        runs,
        diagnostic_comparison="ibd_vs_sc",
        specification=specification,
        operating_point=SCREENING_OPERATING_POINT,
    )
    pooled = pd.concat(
        [
            build_loco_prediction_components(
                raw_results,
                diagnostic_comparison="ibd_vs_sc",
                predictor_set=predictor_set,
                weight_strategy=weight_strategy,
                splits=("test_in", "test_out"),
            )
            for predictor_set, weight_strategy in runs
        ],
        ignore_index=True,
    )
    _, expected = apply_development_thresholds(pooled, SCREENING_OPERATING_POINT)

    key = ["predictor_set", "pipeline", "held_out_cohort"]
    pd.testing.assert_frame_equal(
        result.operating_thresholds.sort_values(key).reset_index(drop=True),
        expected.sort_values(key).reset_index(drop=True),
    )


class TestSubgroupGapChangeSpec:
    """Gap changes requested through the assessment specification."""

    @staticmethod
    def _gap_change(**contrast_metrics):
        return SubgroupGapChangeSpec(
            comparison=ConfigurationComparisonSpec(
                comparison_column="pipeline",
                reference_value="A",
                metrics=("Brier", "AUROC"),
            ),
            contrasts=(
                SubgroupContrastSpec("age", "<40", ">40", **contrast_metrics),
                SubgroupContrastSpec("sex", "F", "M"),
            ),
        )

    def test_matches_a_direct_paired_evaluation(self, components, specification):
        specification = replace(
            specification, subgroup_gap_changes=(self._gap_change(),)
        )
        result = run_participant_assessment(components, specification)

        expected = evaluate_subgroup_gap_changes(
            result.predictions,
            comparison_column="pipeline",
            reference_value="A",
            contrasts=[("age", "<40", ">40"), ("sex", "F", "M")],
            metrics=("Brier", "AUROC"),
            n_bootstrap=specification.n_bootstrap,
            random_state=specification.bootstrap_random_state,
        )
        pd.testing.assert_frame_equal(result.subgroup_gap_changes, expected)

    def test_contrast_metrics_override_comparison_metrics(
        self, components, specification
    ):
        specification = replace(
            specification,
            subgroup_gap_changes=(self._gap_change(metrics=("Brier",)),),
        )
        result = run_participant_assessment(components, specification)
        metrics = result.subgroup_gap_changes.groupby("subgroup_dimension")["metric"]

        assert set(metrics.get_group("age")) == {"Brier"}
        assert set(metrics.get_group("sex")) == {"Brier", "AUROC"}

    def test_rejects_invalid_declarations(self):
        with pytest.raises(ValueError, match="contrasts must not be empty"):
            SubgroupGapChangeSpec(
                comparison=ConfigurationComparisonSpec("pipeline", "A"), contrasts=()
            )
        with pytest.raises(TypeError, match="SubgroupGapChangeSpec"):
            AssessmentSpecification(subgroup_gap_changes=("pipeline",))


def test_orchestrator_materializes_every_declared_stage(components, specification):
    result = run_participant_assessment(components, specification)

    assert len(result.prediction_components) == 32
    assert len(result.predictions) == 16
    assert len(result.subgroup_performance) == 20
    assert len(result.subgroup_gaps) == 2
    assert result.generalization_gaps.empty
    assert len(result.configuration_comparisons) == 1
    fingerprints = set(result.subgroup_performance["bootstrap_plan_fingerprint"])
    fingerprints.update(result.subgroup_gaps["bootstrap_plan_fingerprint"])
    fingerprints.update(result.configuration_comparisons["bootstrap_plan_fingerprint"])
    assert len(fingerprints) == 1
    assert result.provenance.schema_version == ASSESSMENT_SCHEMA_VERSION
    assert result.provenance.n_analysis_configurations == 2
    # Provenance must record the thresholds that actually set support_flag.
    assert result.provenance.min_cases_for_support == MIN_CASES_FOR_SUPPORT
    assert result.provenance.min_controls_for_support == MIN_CONTROLS_FOR_SUPPORT
    assert result.provenance.n_bootstrap == 20
    provenance = result.provenance.to_dict()
    assert provenance["bootstrap_method"] == "cohort_outcome_stratified_participant"
    assert provenance["bootstrap_standard_error_method"] == "bootstrap_replicate_sd"
    assert provenance["evaluation_splits"] == ("test_out",)
    assert provenance["specification"]["metrics"] == ("Brier",)
    assert (
        provenance["specification"]["subgroup_contrasts"][0]["subgroup_dimension"]
        == "age"
    )

    # Independent check of each gap's point estimate: score each age group directly.
    for pipeline, configuration in result.predictions.groupby("pipeline", sort=False):
        brier = {
            group: score_binary_metrics(
                rows["outcome"].to_numpy(),
                rows["predicted_probability"].to_numpy(),
                ["Brier"],
            )["Brier"]
            for group, rows in configuration.groupby("age_group")
        }
        observed = result.subgroup_gaps.loc[
            result.subgroup_gaps["pipeline"].eq(pipeline)
        ].iloc[0]
        assert observed["estimate_first_minus_second"] == pytest.approx(
            brier["<40"] - brier[">40"]
        )
