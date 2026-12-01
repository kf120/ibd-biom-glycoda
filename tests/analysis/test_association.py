"""Claim-driven verification for compositional association methodology."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.analysis.association import (
    adjust_bh,
    compare_association_representations,
    compute_logratio_balance,
    fit_association_models,
    prepare_association_representations,
)


@pytest.fixture
def model_frame() -> pd.DataFrame:
    """Balanced synthetic design with known disease effects."""
    rng = np.random.default_rng(2026)
    rows = []
    cohort_effects = {"UK": 0.0, "US": 0.2, "IT": -0.1, "NL": 0.1}
    disease_effects = {"HC": 0.0, "SC": 0.1, "CD": 0.8, "UC": 0.5}
    for cohort in cohort_effects:
        for disease in disease_effects:
            for sex in ("F", "M"):
                for _ in range(8):
                    age = rng.normal(0.0, 12.0)
                    mean = cohort_effects[cohort] + disease_effects[disease]
                    rows.append(
                        {
                            "Age": age,
                            "Sex": sex,
                            "Cohort": cohort,
                            "DISEASE": disease,
                            "GP1": mean + 0.03 * age + rng.normal(0.0, 0.35),
                            "GP2": -0.5 * mean + rng.normal(0.0, 0.35),
                            "balance": mean + 0.02 * age + rng.normal(0.0, 0.3),
                        }
                    )
    frame = pd.DataFrame(rows)
    frame["DISEASE"] = pd.Categorical(
        frame["DISEASE"], ["HC", "SC", "CD", "UC"], ordered=True
    )
    frame["Sex"] = frame["Sex"].astype("category")
    frame["Cohort"] = frame["Cohort"].astype("category")
    return frame


def test_prepare_association_representations_matches_manual_clr() -> None:
    frame = pd.DataFrame(
        {
            "Age": [30, 40, 50, 60],
            "Sex": ["F", "M", "F", "M"],
            "Cohort": ["UK", "US", "IT", "NL"],
            "DISEASE": ["HC", "SC", "CD", "UC"],
            "GP1": [20.0, 10.0, 25.0, 40.0],
            "GP2": [30.0, 40.0, 25.0, 30.0],
            "GP3": [50.0, 50.0, 50.0, 30.0],
        },
        index=["a", "b", "c", "d"],
    )

    representations = prepare_association_representations(
        frame, ["GP1", "GP2", "GP3"], random_state=7
    )

    logged = np.log2(frame[["GP1", "GP2", "GP3"]].to_numpy())
    expected = logged - logged.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(representations.clr[["GP1", "GP2", "GP3"]], expected)
    pd.testing.assert_index_equal(representations.percentage.index, frame.index)
    np.testing.assert_allclose(
        representations.clr[["GP1", "GP2", "GP3"]].sum(axis=1), 0.0, atol=1e-12
    )


def test_prepare_association_representations_rejects_non_closed_data() -> None:
    frame = pd.DataFrame(
        {
            "Age": [40],
            "Sex": ["F"],
            "Cohort": ["UK"],
            "DISEASE": ["HC"],
            "GP1": [20.0],
            "GP2": [70.0],
        }
    )
    with pytest.raises(ValueError, match="sum to 100"):
        prepare_association_representations(frame, ["GP1", "GP2"])


def test_bh_never_changes_family_size() -> None:
    p_values = np.array([0.001, 0.02, 0.2, 0.8])
    adjusted, rejected = adjust_bh(p_values)

    assert adjusted.shape == p_values.shape
    assert rejected.shape == p_values.shape
    assert np.all(adjusted >= p_values)
    assert np.all((adjusted >= 0) & (adjusted <= 1))


def test_bh_matches_hand_calculation() -> None:
    p_values = np.array([0.04, 0.001, 0.03, 0.5])
    adjusted, rejected = adjust_bh(p_values)

    np.testing.assert_allclose(adjusted, [0.04 * 4 / 3, 0.004, 0.04 * 4 / 3, 0.5])
    np.testing.assert_array_equal(rejected, [False, True, False, False])


def test_fit_and_compare_associations_use_matched_terms(
    model_frame: pd.DataFrame,
) -> None:
    percentage = fit_association_models(model_frame, ["GP1", "GP2"])
    clr = fit_association_models(
        model_frame.assign(GP1=model_frame["GP1"] * 0.8), ["GP1", "GP2"]
    )

    summary, details = compare_association_representations(percentage.terms, clr.terms)

    assert len(summary) == 3
    assert len(details) == 6
    assert set(summary["Peaks"]) == {2}
    assert details[["glycan", "param"]].duplicated().sum() == 0
    assert percentage.terms["q_bh"].notna().all()


def test_logratio_balance_has_known_value_and_is_scale_invariant() -> None:
    frame = pd.DataFrame({"g0a": [4.0, 8.0], "g0b": [4.0, 8.0], "g1": [1.0, 2.0]})
    balance = compute_logratio_balance(frame, ["g0a", "g0b"], ["g1"])
    scaled = frame.mul([3.0, 7.0], axis=0)
    scaled_balance = compute_logratio_balance(scaled, ["g0a", "g0b"], ["g1"])

    expected = 2 * np.sqrt(2 / 3)
    np.testing.assert_allclose(balance, expected)
    np.testing.assert_allclose(balance, scaled_balance)


def test_logratio_balance_rejects_overlapping_peak_sets() -> None:
    frame = pd.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(ValueError, match="disjoint"):
        compute_logratio_balance(frame, ["a"], ["a", "b"])
