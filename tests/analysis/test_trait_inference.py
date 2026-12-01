"""Claim-driven verification of the disease-by-sex-by-age balance inference."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

from ibd_biom_glycoda.analysis.association import (
    check_residual_variance,
    check_term_collinearity,
)
from ibd_biom_glycoda.analysis.trait_inference import (
    SPECIFICATIONS,
    TERM_FAMILIES,
    assess_balance_model_assumptions,
    build_balance_model_design,
    disease_association_columns,
    disease_effect_stability,
    fit_balance_models,
    jointly_test_disease_associations,
    jointly_test_term_families,
    representation_concordance,
    restricted_cubic_spline,
    robust_wald_statistic,
    simple_disease_effects,
    specification_sensitivity,
    summarize_claims,
    wild_bootstrap_wald_test,
)

DISEASE_TERM = "C(DISEASE, Treatment('HC'))"
SEX_TERM = "C(Sex, Treatment('F'))"


def _frame(
    n_per_cell: int = 20,
    *,
    seed: int = 11,
    sex_effect_in_cd: float = 0.0,
    us_cd_shift: float = 0.0,
    age_center: float = 40.0,
) -> pd.DataFrame:
    """Synthetic participants; CD shifts both balances, optionally more in women.

    Residual SD doubles in IBD, so the null data are heteroscedastic.
    ``us_cd_shift`` adds a site-specific CD effect in the US.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for cohort in ("UK", "US", "IT", "NL"):
        for disease in ("HC", "SC", "CD", "UC"):
            for sex in ("F", "M"):
                for _ in range(n_per_cell):
                    age = rng.uniform(20.0, 75.0)
                    noise = 0.4 if disease in ("HC", "SC") else 0.8
                    shift = {"HC": 0.0, "SC": 0.1, "CD": 0.6, "UC": 0.4}[disease]
                    if disease == "CD" and sex == "F":
                        shift += sex_effect_in_cd
                    if disease == "CD" and cohort == "US":
                        shift += us_cd_shift
                    common = rng.normal(0.0, noise)
                    rows.append(
                        {
                            "Age": age - age_center,
                            "Sex": sex,
                            "DISEASE": disease,
                            "Cohort": cohort,
                            # Nonlinear shared age shape and correlated balances.
                            "b1": shift
                            + 0.02 * age
                            - 0.0004 * (age - 45) ** 2
                            + common,
                            "b2": -0.5 * shift + 0.5 * common + rng.normal(0.0, noise),
                        }
                    )
    return pd.DataFrame(rows)


# --- Spline ------------------------------------------------------------------


def test_spline_is_zero_below_first_knot_and_linear_beyond_last() -> None:
    knots = [-15.0, 0.0, 10.0, 25.0]
    below = np.linspace(-40.0, -15.0, 20)
    above = np.linspace(25.0, 80.0, 50)
    assert restricted_cubic_spline(below, knots).shape == (20, 2)
    np.testing.assert_allclose(restricted_cubic_spline(below, knots), 0.0, atol=1e-12)
    second_differences = np.diff(restricted_cubic_spline(above, knots), n=2, axis=0)
    np.testing.assert_allclose(second_differences, 0.0, atol=1e-9)


def test_spline_is_twice_continuously_differentiable_at_knots() -> None:
    knots = [-15.0, 0.0, 10.0, 25.0]
    h = 1e-3
    for knot in knots:
        values = restricted_cubic_spline(
            np.array([knot - 2 * h, knot - h, knot, knot + h, knot + 2 * h]), knots
        )
        left_second = (values[2] - 2 * values[1] + values[0]) / h**2
        right_second = (values[4] - 2 * values[3] + values[2]) / h**2
        np.testing.assert_allclose(left_second, right_second, atol=1e-2)


def test_spline_rejects_bad_knots() -> None:
    with pytest.raises(ValueError):
        restricted_cubic_spline(np.zeros(3), [0.0, 1.0])
    with pytest.raises(ValueError):
        restricted_cubic_spline(np.zeros(3), [0.0, 2.0, 1.0])


# --- Robust Wald -------------------------------------------------------------


def test_single_response_wald_matches_statsmodels_hc3() -> None:
    model = build_balance_model_design(_frame(), ["b1"])
    fit = fit_balance_models(model)["b1"]
    terms = TERM_FAMILIES["sex_modification_of_disease"]
    names = [
        name for name in fit.params.index if any(_belongs(name, term) for term in terms)
    ]
    restriction = np.zeros((len(names), len(fit.params)))
    for row, name in enumerate(names):
        restriction[row, fit.params.index.get_loc(name)] = 1.0
    expected = float(np.squeeze(fit.wald_test(restriction, scalar=True).statistic))
    tested = [fit.params.index.get_loc(name) for name in names]
    statistic, df = robust_wald_statistic(
        model.design.to_numpy(), model.frame["b1"].to_numpy(), tested
    )
    assert df == len(names) == 6
    assert statistic == pytest.approx(expected, rel=1e-8)


def _belongs(name: str, term: str) -> bool:
    """Whether a coefficient name is a column of the given Patsy term."""
    factors = name.split(":")
    term_factors = term.split(":")
    return len(factors) == len(term_factors) and all(
        f == t or f.startswith(t + "[")
        for f, t in zip(factors, term_factors, strict=True)
    )


def test_multi_response_wald_matches_explicit_stacked_sandwich() -> None:
    rng = np.random.default_rng(5)
    n, p, m = 60, 4, 2
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    y = rng.normal(size=(n, m)) * (1 + np.abs(x[:, [1]]))
    tested = [2, 3]
    statistic, df = robust_wald_statistic(x, y, tested)

    # Direct formula: theta = vec(L B); Cov = sum_i (I_m kron L A x_i)(e_i e_i')(...)'.
    a = np.linalg.inv(x.T @ x)
    beta = a @ x.T @ y
    h = np.einsum("ij,jk,ik->i", x, a, x)
    e = (y - x @ beta) / (1 - h)[:, None]
    L = np.eye(p)[tested]
    theta = (L @ beta).reshape(-1)
    covariance = np.zeros((len(tested) * m, len(tested) * m))
    for i in range(n):
        w = L @ a @ x[i]
        score = np.outer(w, e[i]).reshape(-1)
        covariance += np.outer(score, score)
    expected = theta @ np.linalg.solve(covariance, theta)
    assert df == len(tested) * m
    assert statistic == pytest.approx(expected, rel=1e-10)


def test_multi_response_wald_is_invariant_to_recombining_responses() -> None:
    model = build_balance_model_design(_frame(), ["b1", "b2"])
    x = model.design.to_numpy()
    y = model.frame[["b1", "b2"]].to_numpy()
    tested = list(range(x.shape[1]))[-6:-3]
    mixing = np.array([[0.6, -0.8], [0.8, 0.6]]) @ np.diag([2.0, 0.5])
    first, _ = robust_wald_statistic(x, y, tested)
    second, _ = robust_wald_statistic(x, y @ mixing, tested)
    assert first == pytest.approx(second, rel=1e-9)


# --- Wild bootstrap ----------------------------------------------------------


def test_wild_bootstrap_is_reproducible_and_bounded() -> None:
    model = build_balance_model_design(_frame(), ["b1"])
    x, y = model.design.to_numpy(), model.frame["b1"].to_numpy()
    first = wild_bootstrap_wald_test(x, y, [5, 6], n_bootstrap=49, random_state=3)
    second = wild_bootstrap_wald_test(x, y, [5, 6], n_bootstrap=49, random_state=3)
    assert first == second
    assert 1 / 50 <= first["p_bootstrap"] <= 1.0


def test_wild_bootstrap_holds_size_under_heteroscedastic_null() -> None:
    rng = np.random.default_rng(2024)
    n, n_datasets, n_bootstrap = 120, 300, 199
    group = rng.integers(0, 2, size=n)
    age = rng.uniform(-20, 30, size=n)
    x = np.column_stack(
        [np.ones(n), group, age, group * age, rng.integers(0, 2, size=n)]
    )
    rejections = 0
    for _ in range(n_datasets):
        # The tested column (index 4) has no effect; variance depends on group.
        y = (
            0.5 * group
            + 0.02 * age
            + rng.normal(size=n) * np.where(group == 1, 2.0, 0.5)
        )
        result = wild_bootstrap_wald_test(
            x, y, [4], n_bootstrap=n_bootstrap, random_state=int(rng.integers(1 << 31))
        )
        rejections += result["p_bootstrap"] <= 0.05
    rate = rejections / n_datasets
    # Nominal 0.05; three binomial standard errors either side.
    assert 0.05 - 3 * 0.0126 <= rate <= 0.05 + 3 * 0.0126


def test_wild_bootstrap_detects_planted_sex_modification() -> None:
    model = build_balance_model_design(_frame(sex_effect_in_cd=0.8), ["b1"])
    table = jointly_test_term_families(model, {"one": ("b1",)}, n_bootstrap=199)
    row = table.loc[
        table["term_family"].eq("sex_modification_of_disease")
        & table["balance_family"].eq("one")
    ].iloc[0]
    assert row["p_bootstrap"] <= 0.01


# --- Design semantics --------------------------------------------------------


def test_tested_families_and_simple_effects_do_not_depend_on_age_centering() -> None:
    results = {}
    for center in (40.0, 55.0):
        model = build_balance_model_design(
            _frame(age_center=center), ["b1", "b2"], age_center=center
        )
        x, y = model.design.to_numpy(), model.frame[["b1", "b2"]].to_numpy()
        statistics = {
            family: robust_wald_statistic(x, y, _columns(model, terms))[0]
            for family, terms in TERM_FAMILIES.items()
        }
        effects = simple_disease_effects(
            model, fit_balance_models(model), ages=[35.0, 55.0]
        )
        results[center] = (statistics, effects)
    for family in TERM_FAMILIES:
        assert results[40.0][0][family] == pytest.approx(
            results[55.0][0][family], rel=1e-8
        )
    pd.testing.assert_frame_equal(results[40.0][1], results[55.0][1], rtol=1e-7)


def _columns(model, terms):
    slices = model.design.design_info.term_name_slices
    return [i for term in terms for i in range(slices[term].start, slices[term].stop)]


def test_design_rejects_unexpected_levels_and_missing_columns() -> None:
    frame = _frame(n_per_cell=3)
    with pytest.raises(KeyError):
        build_balance_model_design(frame, ["absent"])
    frame.loc[0, "DISEASE"] = "IBD-U"
    with pytest.raises(ValueError, match="Unexpected levels"):
        build_balance_model_design(frame, ["b1"])


def test_women_simple_effect_matches_hand_built_contrast() -> None:
    model = build_balance_model_design(_frame(), ["b1"], cohort_by_disease=False)
    fit = fit_balance_models(model)["b1"]
    age = 50.0
    contrast = pd.Series(0.0, index=fit.params.index)
    contrast[f"{DISEASE_TERM}[T.CD]"] = 1.0
    contrast[f"{DISEASE_TERM}[T.CD]:Age"] = age - model.age_center
    expected = fit.t_test(contrast.to_numpy()[None, :])
    effects = simple_disease_effects(model, {"b1": fit}, ages=[age], diseases=("CD",))
    women = effects.loc[effects["contrast"].eq("women")].iloc[0]
    assert women["estimate"] == pytest.approx(
        float(np.squeeze(expected.effect)), rel=1e-10
    )
    assert women["se"] == pytest.approx(float(np.squeeze(expected.sd)), rel=1e-10)


def test_cohort_weighted_simple_effect_matches_hand_built_contrast() -> None:
    frame = _frame()
    # Unbalanced cohorts make the weights unequal and non-trivial.
    frame = frame.drop(
        frame.index[frame["Cohort"].eq("NL") & frame["DISEASE"].eq("CD")][:30]
    )
    model = build_balance_model_design(frame, ["b1"])
    fit = fit_balance_models(model)["b1"]
    age = 50.0
    in_groups = frame.loc[frame["DISEASE"].isin(["CD", "HC"])]
    weights = in_groups["Cohort"].value_counts(normalize=True)
    contrast = pd.Series(0.0, index=fit.params.index)
    contrast[f"{DISEASE_TERM}[T.CD]"] = 1.0
    contrast[f"{DISEASE_TERM}[T.CD]:Age"] = age - model.age_center
    for cohort in ("IT", "NL", "US"):
        contrast[f"cohort_{cohort}_x_CD"] = weights[cohort]
    expected = fit.t_test(contrast.to_numpy()[None, :])
    effects = simple_disease_effects(model, {"b1": fit}, ages=[age], diseases=("CD",))
    women = effects.loc[effects["contrast"].eq("women")].iloc[0]
    assert women["estimate"] == pytest.approx(
        float(np.squeeze(expected.effect)), rel=1e-10
    )
    assert women["se"] == pytest.approx(float(np.squeeze(expected.sd)), rel=1e-10)


def test_cohort_by_disease_skips_empty_cells_and_stays_full_rank() -> None:
    frame = _frame()
    frame = frame.loc[~(frame["Cohort"].eq("IT") & frame["DISEASE"].eq("SC"))]
    model = build_balance_model_design(frame, ["b1"])
    assert ("IT", "SC") not in model.cohort_disease_cells
    assert len(model.cohort_disease_cells) == 8
    assert all(
        model.design[column].sum() > 0 for column in model.cohort_disease_columns
    )
    effects = simple_disease_effects(
        model, fit_balance_models(model), ages=[45.0], diseases=("SC",)
    )
    assert "IT" not in effects["cohort_weights"].iloc[0]


def test_cohort_heterogeneity_check_detects_a_site_specific_disease_shift() -> None:
    null_model = build_balance_model_design(_frame(), ["b1"])
    shifted_model = build_balance_model_design(_frame(us_cd_shift=1.0), ["b1"])
    null = assess_balance_model_assumptions(
        null_model, fit_balance_models(null_model), n_bootstrap=199
    )
    shifted = assess_balance_model_assumptions(
        shifted_model, fit_balance_models(shifted_model), n_bootstrap=199
    )
    assert null["cohort_heterogeneity"].iloc[0]["p_bootstrap"] > 0.05
    assert shifted["cohort_heterogeneity"].iloc[0]["p_bootstrap"] <= 0.01


def test_simple_effects_recover_a_planted_sex_difference() -> None:
    model = build_balance_model_design(
        _frame(n_per_cell=60, sex_effect_in_cd=0.5), ["b1"]
    )
    effects = simple_disease_effects(
        model, fit_balance_models(model), ages=[45.0], diseases=("CD",)
    )
    difference = effects.loc[effects["contrast"].eq("women_minus_men")].iloc[0]
    assert difference["ci_low"] <= 0.5 <= difference["ci_high"]


def test_simple_effects_refuse_ages_outside_support() -> None:
    model = build_balance_model_design(_frame(), ["b1"])
    with pytest.raises(ValueError, match="outside the supported range"):
        simple_disease_effects(model, fit_balance_models(model), ages=[18.0])


def test_family_table_corrects_only_balance_families() -> None:
    model = build_balance_model_design(_frame(), ["b1", "b2"])
    table = jointly_test_term_families(model, {"pair": ("b1", "b2")}, n_bootstrap=19)
    omnibus = table["balance_family"].eq("all_balances")
    assert table.loc[omnibus, "q_bh"].isna().all()
    assert table.loc[~omnibus, "q_bh"].notna().all()
    assert set(table.loc[~omnibus, "df"]) == {12, 6}


# --- Diagnostics -------------------------------------------------------------


def test_gvif_equals_vif_for_single_column_terms_and_condition_ignores_units() -> None:
    model = build_balance_model_design(_frame(), ["b1"])
    fit = fit_balance_models(model)["b1"]
    collinearity, condition = check_term_collinearity(fit)
    exog = fit.model.exog
    for term in ("Age", "age_spline_1", "age_spline_2"):
        column = list(fit.model.exog_names).index(term)
        vif = variance_inflation_factor(exog, column)
        assert collinearity.set_index("term").loc[term, "GVIF"] == pytest.approx(
            vif, rel=1e-6
        )

    # Age in days instead of years rescales every age-bearing column: the raw
    # condition number changes, the equilibrated one must not.
    in_days = model.frame.assign(Age=model.frame["Age"] * 365.25)
    refit = smf.ols(f"b1 ~ {model.formula_rhs}", data=in_days).fit()
    _, condition_in_days = check_term_collinearity(refit)
    assert condition_in_days == pytest.approx(condition, rel=1e-8)
    assert np.linalg.cond(refit.model.exog) > 10 * np.linalg.cond(exog)


def test_residual_variance_flags_planted_heteroscedasticity() -> None:
    model = build_balance_model_design(_frame(n_per_cell=40), ["b1"])
    fits = fit_balance_models(model)
    groups = pd.DataFrame(
        {"ibd": model.frame["DISEASE"].isin(["CD", "UC"])}, index=model.frame.index
    )
    table = check_residual_variance(fits, groups).iloc[0]
    assert table["breusch_pagan_p"] < 1e-6
    assert table["sd_ratio_ibd"] == pytest.approx(2.0, rel=0.2)


def test_assumption_report_has_every_section() -> None:
    model = build_balance_model_design(_frame(), ["b1", "b2"])
    report = assess_balance_model_assumptions(
        model, fit_balance_models(model), n_bootstrap=19
    )
    assert set(report) == {
        "ols",
        "variance",
        "collinearity",
        "condition_number",
        "age_support",
        "cohort_heterogeneity",
    }
    assert len(report["cohort_heterogeneity"]) == 2
    assert len(report["ols"]) == len(report["variance"]) == 2
    assert len(report["age_support"]) == 8


# --- Disease association, stability, and sensitivity -------------------------


def test_disease_association_columns_cover_every_term_involving_that_disease() -> None:
    model = build_balance_model_design(_frame(), ["b1"])
    names = model.design.columns[disease_association_columns(model, "CD")]
    assert len(names) == 7  # main, x sex, x age, x sex x age, three cohort shifts
    assert all("[T.CD]" in name or name.endswith("_x_CD") for name in names)
    assert not any("UC" in name or "SC" in name for name in names)


def test_joint_disease_test_detects_a_planted_effect_and_corrects_within_disease() -> (
    None
):
    frame = _frame()
    frame.loc[frame["DISEASE"].eq("SC"), ["b1", "b2"]] -= (
        0.1  # remove the SC shift: a true null
    )
    model = build_balance_model_design(frame, ["b1", "b2"])
    table = jointly_test_disease_associations(
        model,
        {"one": ("b1",), "pair": ("b1", "b2")},
        diseases=("SC", "CD"),
        n_bootstrap=199,
    ).set_index(["disease", "family"])
    assert table.loc[("CD", "pair"), "p_bootstrap"] <= 0.01
    assert table.loc[("CD", "pair"), "df"] == 14
    assert table.loc[("SC", "one"), "p_bootstrap"] > 0.05
    assert table["q_bh"].notna().all()


def test_both_sexes_effect_is_the_average_of_women_and_men() -> None:
    model = build_balance_model_design(_frame(), ["b1"])
    effects = simple_disease_effects(
        model, fit_balance_models(model), ages=[45.0], diseases=("CD",)
    )
    by_contrast = effects.set_index("contrast")["estimate"]
    assert by_contrast["both_sexes"] == pytest.approx(
        (by_contrast["women"] + by_contrast["men"]) / 2
    )


def test_design_drops_absent_diseases_and_handles_any_cohort_set() -> None:
    frame = _frame()
    no_sc = build_balance_model_design(frame.loc[frame["DISEASE"].ne("SC")], ["b1"])
    assert not any("SC" in name for name in no_sc.design.columns)
    without_uk = build_balance_model_design(frame.loc[frame["Cohort"].ne("UK")], ["b1"])
    assert (
        "Treatment('US')" in without_uk.formula_rhs
    )  # largest after ties broken by name
    # Without the UK, a cohort lacking a disease must not become the reference:
    # its absent disease's main effect would be the sum of the other cohorts' shifts.
    lacking = frame.loc[
        frame["Cohort"].ne("UK")
        & ~(frame["Cohort"].eq("US") & frame["DISEASE"].eq("SC"))
    ]
    lacking = lacking.loc[~(lacking["Cohort"].eq("IT") & lacking["DISEASE"].eq("SC"))]
    model = build_balance_model_design(lacking, ["b1"])
    assert "Treatment('NL')" in model.formula_rhs
    single = build_balance_model_design(frame.loc[frame["Cohort"].eq("US")], ["b1"])
    assert "Cohort" not in single.formula_rhs and not single.cohort_disease_cells


def test_specification_options_change_only_their_own_terms() -> None:
    frame = _frame()
    quadratic = build_balance_model_design(frame, ["b1"], age_shape="quadratic")
    assert (
        "I(Age ** 2)" in quadratic.formula_rhs
        and "age_spline_1" not in quadratic.formula_rhs
    )
    simple_disease_effects(
        quadratic, fit_balance_models(quadratic), ages=[45.0], diseases=("CD",)
    )
    pooled_sex = build_balance_model_design(frame, ["b1"], sex_modification=False)
    effects = simple_disease_effects(
        pooled_sex, fit_balance_models(pooled_sex), ages=[45.0], diseases=("CD",)
    )
    by_contrast = effects.set_index("contrast")["estimate"]
    assert by_contrast["women"] == pytest.approx(by_contrast["men"])
    with pytest.raises(ValueError):
        build_balance_model_design(frame, ["b1"], age_shape="cubic")


def test_stability_reports_pooled_within_and_leave_one_out_fits() -> None:
    table = disease_effect_stability(_frame(n_per_cell=30), ["b1"], diseases=("CD",))
    counts = table.groupby("analysis").size()
    assert counts.to_dict() == {"leave_one_out": 4, "pooled": 1, "within_cohort": 4}
    estimated = table.loc[table["status"].eq("estimated")]
    # A strong common CD shift keeps its direction everywhere.
    assert estimated["same_direction"].astype(bool).all()


def test_sensitivity_covers_every_specification() -> None:
    table = specification_sensitivity(_frame(), ["b1"], diseases=("CD",))
    assert set(table["specification"]) == set(SPECIFICATIONS)
    assert (
        table.loc[table["specification"].eq("primary"), "same_direction"]
        .astype(bool)
        .all()
    )


def test_representation_concordance_compares_discoveries_and_directions() -> None:
    tests = {
        "balance": pd.DataFrame(
            {"disease": ["CD", "CD"], "family": ["f1", "f2"], "q_bh": [0.01, 0.5]}
        ),
        "percentage": pd.DataFrame(
            {"disease": ["CD", "CD"], "family": ["f1", "f2"], "q_bh": [0.2, 0.6]}
        ),
    }

    def effects(values):
        return pd.DataFrame(
            {
                "contrast": "both_sexes",
                "disease": "CD",
                "age": 45.0,
                "balance": list(values),
                "estimate": list(values.values()),
            }
        )

    table = representation_concordance(
        tests,
        {
            "balance": effects({"a": 1.0, "b": -0.2}),
            "percentage": effects({"a_pct": 3.0, "b_pct": 0.1}),
        },
        {
            "balance": {"f1": ("a",), "f2": ("b",)},
            "percentage": {"f1": ("a_pct",), "f2": ("b_pct",)},
        },
        age=45.0,
    ).set_index("family")
    assert (
        not table.loc["f1", "discovery_agrees"] and table.loc["f1", "direction_agrees"]
    )
    assert (
        table.loc["f2", "discovery_agrees"] and not table.loc["f2", "direction_agrees"]
    )
    with pytest.raises(ValueError):
        representation_concordance({"only": tests["balance"]}, {}, {}, age=45.0)


def test_claim_status_follows_the_declared_rule() -> None:
    tests = pd.DataFrame(
        {
            "disease": "CD",
            "family": ["clean", "flips", "misfit", "null"],
            "q_bh": [0.01, 0.01, 0.01, 0.4],
        }
    )
    families = {"clean": ("a",), "flips": ("b",), "misfit": ("c",), "null": ("d",)}
    stability = pd.DataFrame(
        {
            "analysis": ["pooled"] + ["within_cohort"] * 4,
            "status": "estimated",
            "disease": "CD",
            "response": ["a", "a", "b", "c", "d"],
            "same_direction": [np.nan, 1.0, 0.0, 1.0, 1.0],
        }
    )
    sensitivity = pd.DataFrame(
        {
            "disease": "CD",
            "response": ["a", "b", "c", "d"],
            "same_direction": [True, True, True, True],
        }
    )
    claims = summarize_claims(
        tests,
        families,
        reset_failures=["c"],
        stability=stability,
        sensitivity=sensitivity,
    ).set_index("family")
    assert claims.loc["clean", "status"] == "robust"
    assert claims.loc["flips", "status"] == "discovery, not robust"
    assert claims.loc["flips", "failed_checks"] == "cohorts_agree"
    assert claims.loc["misfit", "status"] == "descriptive only"
    assert claims.loc["null", "status"] == "no association"


def test_heterogeneous_strata_override_the_pooled_claim() -> None:
    tests = pd.DataFrame(
        {
            "disease": "CD",
            "family": ["matched", "single", "matched_null"],
            "q_bh": [0.01, 0.01, 0.4],
        }
    )
    families = {"matched": ("a",), "single": ("b",), "matched_null": ("c",)}
    stability = pd.DataFrame(
        {
            "analysis": "within_cohort",
            "status": "estimated",
            "disease": "CD",
            "response": ["a", "b", "c"],
            "same_direction": 1.0,
        }
    )
    sensitivity = pd.DataFrame(
        {"disease": "CD", "response": ["a", "b", "c"], "same_direction": True}
    )
    heterogeneity = pd.DataFrame(
        {
            "disease": "CD",
            "family": ["matched", "matched_null"],
            "q_bh": [0.001, 0.001],
        }
    )
    claims = summarize_claims(
        tests,
        families,
        reset_failures=[],
        stability=stability,
        sensitivity=sensitivity,
        heterogeneity=heterogeneity,
    ).set_index("family")
    assert claims.loc["matched", "status"] == "heterogeneous across strata"
    assert (
        claims.loc["matched_null", "status"] == "heterogeneous across strata"
    )  # a pooled null hides it
    assert claims.loc["single", "status"] == "robust"
    assert np.isnan(claims.loc["single", "strata_q"])
