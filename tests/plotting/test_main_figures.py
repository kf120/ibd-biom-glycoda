"""Smoke tests: manuscript panels render from tables shaped like the saved outputs."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.data.glycan_traits import (
    PEAK_ANNOTATIONS,
    TRAIT_BALANCES,
)
from ibd_biom_glycoda.plotting import main_figures as panels

COLORS = {
    **{c: "tab:blue" for c in ("UK", "US", "IT", "NL")},
    **{d: "tab:red" for d in ("HC", "SC", "CD", "UC")},
}


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_balance_definitions_mark_every_balance_peak(ax):
    panels.panel_balance_definitions(ax, [s.column for s in PEAK_ANNOTATIONS])

    signs = {t.get_text() for t in ax.texts}
    assert signs == {"+", "−"}
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        b.label for b in TRAIT_BALANCES
    ]
    assert not any("_" in t.get_text() for t in ax.get_xticklabels())


def test_trait_shifts_draw_one_row_per_balance(ax):
    names = [b.name for b in TRAIT_BALANCES]
    effects = pd.DataFrame(
        [
            {
                "balance": n,
                "disease": d,
                "contrast": "both_sexes",
                "age": 45.0,
                "estimate": 0.1,
                "ci_low": 0.0,
                "ci_high": 0.2,
            }
            for n in names
            for d in ("SC", "CD", "UC")
        ]
    )
    stability = pd.DataFrame(
        [
            {
                "analysis": "within_cohort",
                "status": "estimated",
                "disease": "CD",
                "response": names[0],
                "estimate": 0.12,
            }
        ]
    )

    panels.panel_trait_shifts(ax, effects, stability, COLORS)

    assert len(ax.get_yticklabels()) == len(names)
    assert ax.get_legend() is not None


def test_gap_decomposition_shows_three_parts_per_cohort(ax):
    gaps = pd.DataFrame(
        [
            {
                "pipeline": "LR+CLR",
                "predictor_set": "gp_demographic",
                "weight_strategy": "none",
                "group_column": "sex",
                "error_rate": "FNR",
                "component": component,
                "held_out_cohort": cohort,
                "estimate": value,
                "ci_low": value - 0.05,
                "ci_high": value + 0.05,
            }
            for cohort in ("UK", "US")
            for component, value in (
                ("gap", 0.15),
                ("ranking", 0.05),
                ("operating", 0.10),
            )
        ]
    )

    panels.panel_gap_decomposition(ax, gaps, ["UK", "US"])

    assert len(ax.patches) == 6
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "Total difference",
        "Ranking",
        "Operating point",
    ]


def test_short_peak_names_drop_codes():
    assert panels._short_peak("GP8_FA2_6_G1") == "FA2[6]G1"
    assert panels._short_peak("GP20__") == "GP20"
    assert panels._short_peak("GP14_FA2G2") == "FA2G2"


def test_group_selection_heatmap_has_two_columns_per_cohort(ax):
    selection = pd.DataFrame(
        [
            {"group": g, "held_out_cohort": c, "p_numerator": p, "p_denominator": 1 - p}
            for g, p in (("G0", 0.98), ("M5", 0.1))
            for c in ("UK", "US")
        ]
    )

    panels.panel_group_selection(ax, selection, ["UK", "US"])

    assert len(ax.get_xticklabels()) == 4
    assert np.isclose(ax.collections[0].get_array().reshape(2, 4)[0, 0], 0.98)
