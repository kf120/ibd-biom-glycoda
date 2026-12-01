"""Smoke tests: every shared participant-assessment figure renders from real assessment output."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.data.diagnostic_comparisons import get_diagnostic_comparison
from ibd_biom_glycoda.evaluation.subgroup_assessment import (
    evaluate_configuration_comparisons,
    evaluate_subgroup_uncertainty,
)
from ibd_biom_glycoda.plotting.participant_assessment import (
    plot_calibration_and_risk,
    plot_cohort_metric_intervals,
    plot_configuration_differences,
    plot_generalization_gaps,
    plot_subgroup_intervals,
)

COHORTS = ["UK", "NL"]
PALETTE = {"UK": "tab:blue", "NL": "tab:orange"}
METRICS = [
    "AUROC",
    "LogLoss",
    "Sensitivity",
    "CalibrationIntercept",
    "CalibrationSlope",
]


@pytest.fixture(scope="module")
def assessed() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    frames = []
    for cohort in COHORTS:
        n = 120
        z = rng.normal(0.0, 1.5, n)
        probabilities = 1.0 / (1.0 + np.exp(-z))
        age = rng.integers(18, 80, n)
        frames.append(
            pd.DataFrame(
                {
                    "participant_id": [f"{cohort}{i:03d}" for i in range(n)],
                    "diagnostic_comparison": "ibd_vs_sc",
                    "held_out_cohort": cohort,
                    "source_cohort": cohort,
                    "split": "test_out",
                    "outcome": rng.binomial(1, probabilities),
                    "age": age,
                    "age_group": np.where(age < 40, "<40", ">40"),
                    "sex": rng.choice(["F", "M"], n),
                    "pipeline": "LR+CLR",
                    "predictor_set": "gp_demographic",
                    "weight_strategy": "none",
                    "training_objective": "erm",
                    "selection_strategy": "frozen",
                    "threshold_strategy": "fixed_0.5",
                    "threshold": 0.5,
                    "deployment_mode": "ready_made",
                    "predicted_probability": probabilities,
                    "n_component_predictions": 5,
                }
            )
        )
    predictions = pd.concat(frames, ignore_index=True)
    performance = evaluate_subgroup_uncertainty(
        predictions, metrics=METRICS, n_bootstrap=30, random_state=1
    )
    return predictions, performance


def test_every_figure_renders(assessed):
    predictions, performance = assessed
    overall = performance.loc[performance["subgroup_dimension"].eq("cohort")].assign(
        subgroup_dimension="overall"
    )
    diagnostic_comparison = get_diagnostic_comparison("ibd_vs_sc")
    figures = [
        plot_cohort_metric_intervals(
            overall, ["AUROC", "LogLoss"], ["LR+CLR"], COHORTS, PALETTE
        ),
        plot_calibration_and_risk(
            predictions,
            overall,
            "LR+CLR",
            COHORTS,
            PALETTE,
            diagnostic_comparison.outcome_labels(),
            diagnostic_comparison.outcome_colors({}),
        ),
        plot_subgroup_intervals(
            performance,
            "LR+CLR",
            ["AUROC"],
            ["<40 | F", "<40 | M", ">40 | F", ">40 | M"],
            COHORTS,
            PALETTE,
        ),
    ]
    for fig, _ in figures:
        assert fig.axes
        plt.close(fig)


@pytest.fixture(scope="module")
def predictor_set_comparisons(assessed) -> pd.DataFrame:
    predictions, _ = assessed
    rng = np.random.default_rng(3)
    demographic = predictions.assign(
        predictor_set="demographic",
        predicted_probability=rng.uniform(0.2, 0.8, len(predictions)),
    )
    return evaluate_configuration_comparisons(
        pd.concat([predictions, demographic], ignore_index=True),
        comparison_column="predictor_set",
        reference_value="demographic",
        metrics=["AUROC", "LogLoss"],
        n_bootstrap=20,
        random_state=1,
    )


def test_configuration_difference_figure_renders(predictor_set_comparisons):
    fig, axes = plot_configuration_differences(
        predictor_set_comparisons, ["AUROC", "LogLoss"], ["LR+CLR"], COHORTS, PALETTE
    )

    assert len(axes) == 2
    assert fig.get_supxlabel() == "Glycans + age, sex minus Age, sex"
    plt.close(fig)


def test_configuration_difference_figure_can_put_diagnostic_comparisons_on_rows(
    predictor_set_comparisons,
):
    # The second diagnostic comparison lacks NL, as ibd_vs_sc lacks Italy.
    by_diagnostic_comparison = pd.concat(
        [
            predictor_set_comparisons,
            predictor_set_comparisons.loc[
                predictor_set_comparisons["held_out_cohort"].eq("UK")
            ].assign(diagnostic_comparison="ibd_vs_hc"),
        ],
        ignore_index=True,
    )

    fig, axes = plot_configuration_differences(
        by_diagnostic_comparison,
        ["AUROC"],
        ["ibd_vs_sc", "ibd_vs_hc"],
        COHORTS,
        PALETTE,
        row_column="diagnostic_comparison",
    )

    assert [label.get_text() for label in axes[0].get_yticklabels()] == [
        "IBD vs SC",
        "IBD vs HC",
    ]
    plt.close(fig)


def test_configuration_difference_figure_rejects_mixed_contrasts(
    predictor_set_comparisons,
):
    mixed = pd.concat(
        [
            predictor_set_comparisons,
            predictor_set_comparisons.assign(reference_value="gp"),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="one contrast"):
        plot_configuration_differences(mixed, ["AUROC"], ["LR+CLR"], COHORTS, PALETTE)


def test_configuration_difference_figure_rejects_unfiltered_rows(
    predictor_set_comparisons,
):
    duplicated = pd.concat(
        [
            predictor_set_comparisons,
            predictor_set_comparisons.assign(weight_strategy="disease_age_sex_sqrt"),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="one comparison row"):
        plot_configuration_differences(
            duplicated, ["AUROC"], ["LR+CLR"], COHORTS, PALETTE
        )


def test_generalization_gap_figure_shows_every_cohort_and_no_code_names():
    gaps = pd.DataFrame(
        [
            {
                "subgroup_dimension": "overall",
                "held_out_cohort": cohort,
                "pipeline": f"{model}+{processor}",
                "metric": metric,
                "generalization_gap": gap,
                "ci_low": gap - 0.05,
                "ci_high": gap + 0.05,
            }
            for cohort, gap in (("UK", 0.02), ("NL", -0.04))
            for model in ("LR", "XB")
            for processor in ("Raw", "CLR")
            for metric in ("AUROC", "LogLoss")
        ]
    )

    fig, axes = plot_generalization_gaps(
        gaps, ["LR", "XB"], ["Raw", "CLR"], "held_out_cohort", COHORTS, PALETTE
    )

    assert [ax.get_title() for ax in axes] == ["LR", "XB"]
    texts = [t.get_text() for t in axes[-1].get_legend().get_texts()]
    assert texts == ["UK", "NL", "TA", "CLR", "Average"]
    assert not any(
        "_" in text for ax in axes for text in (ax.get_xlabel(), ax.get_ylabel())
    )
    plt.close(fig)
