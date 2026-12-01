"""Tests for data transformations and glycomotif caching."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.analysis.pipelines import make_preprocessors
from ibd_biom_glycoda.config import DATASETS_DIR
from ibd_biom_glycoda.data import transformations as tf
from ibd_biom_glycoda.data.dataset import load_dataset_excel, prepare_ibd_dataset
from ibd_biom_glycoda.data.glycan_traits import (
    PEAK_COLUMNS,
    TRAIT_BALANCES,
    trait_balance_frame,
)
from ibd_biom_glycoda.data.transformations import (
    CLRProcessor,
    GlyCompareProcessor,
    TraitBalanceProcessor,
    clear_glycompare_excel_cache,
    load_glycompare_data,
)


@pytest.fixture(autouse=True)
def _clear_glycompare_cache():
    clear_glycompare_excel_cache()
    yield
    clear_glycompare_excel_cache()


@pytest.fixture
def toy_df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.uniform(1, 10, size=(6, 4)),
        columns=["GP1", "GP2", "GP3", "GP4"],
        index=[f"s{i}" for i in range(6)],
    )


class TestCLRProcessorFit:
    def test_random_state_interface_matches_legacy_seed(self, toy_df):
        by_random_state = tf.apply_clr_transformation(
            toy_df,
            gamma=0.0,
            random_state=17,
        )
        by_seed = tf.apply_clr_transformation(toy_df, gamma=0.0, seed=17)

        pd.testing.assert_frame_equal(by_random_state, by_seed)

    def test_fit_does_not_run_a_clr_pass(self, monkeypatch, toy_df):
        def _boom(*args, **kwargs):
            raise AssertionError("fit() should not run a CLR pass")

        monkeypatch.setattr(tf, "apply_clr_transformation", _boom)

        CLRProcessor(gamma=0.1, seed=42).fit(toy_df)  # must not raise

    def test_fit_sets_feature_names_out_from_input_columns(self, toy_df):
        processor = CLRProcessor(gamma=0.1, seed=42).fit(toy_df)
        assert list(processor.get_feature_names_out()) == list(toy_df.columns)

    def test_fit_accepts_plain_ndarray(self):
        X = np.random.default_rng(0).uniform(1, 10, size=(5, 3))
        processor = CLRProcessor(gamma=0.1, seed=42).fit(X)
        # get_feature_names_out() casts to dtype=str (pre-existing behavior).
        assert list(processor.get_feature_names_out()) == ["0", "1", "2"]

    def test_fit_does_not_mutate_global_numpy_rng_state(self, toy_df):
        np.random.seed(123)
        expected_next_draw = np.random.uniform()

        np.random.seed(123)
        CLRProcessor(gamma=0.1, seed=42).fit(toy_df)
        actual_next_draw = np.random.uniform()

        assert actual_next_draw == expected_next_draw

    def test_fit_does_not_touch_glwstats_rng(self, toy_df):
        rng_before = tf.glwstats.rng
        CLRProcessor(gamma=0.1, seed=42).fit(toy_df)
        assert tf.glwstats.rng is rng_before

    def test_transform_output_is_independent_of_whether_fit_was_called(self, toy_df):
        """Transform output is independent of prior fitting."""
        fitted = CLRProcessor(gamma=0.1, seed=42).fit(toy_df)
        out_after_fit = fitted.transform(toy_df)

        unfitted = CLRProcessor(gamma=0.1, seed=42)  # fit() never called
        out_without_fit = unfitted.transform(toy_df)

        np.testing.assert_array_equal(out_after_fit, out_without_fit)

    def test_transform_matches_direct_reference_computation(self, toy_df):
        """Transform matches the direct CLR computation."""
        seed, gamma = 42, 0.1
        tf.glwstats.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        expected = tf.apply_clr_transformation(
            toy_df,
            group1=toy_df.index.tolist(),
            group2=None,
            gamma=gamma,
            custom_scale=None,
            seed=seed,
        ).values

        result = CLRProcessor(gamma=gamma, seed=seed).fit(toy_df).transform(toy_df)

        np.testing.assert_array_equal(result, expected)


class TestGlyCompareExcelCache:
    @pytest.fixture
    def load_dataset_excel_calls(self, monkeypatch):
        calls = []

        def _fake_load(fname, data_dir=None, index_col=None):
            calls.append((str(fname), data_dir))
            if "abd" in str(fname):
                return pd.DataFrame(
                    {"A": [1.0, 2.0], "B": [3.0, 4.0]}, index=["s0", "s1"]
                )
            return pd.DataFrame({"Name": ["A", "B"], "IUPAC": ["Glycan-A", "Glycan-B"]})

        import ibd_biom_glycoda.data.dataset as dataset_module

        monkeypatch.setattr(dataset_module, "load_dataset_excel", _fake_load)
        return calls

    @pytest.fixture
    def orig_df(self):
        return pd.DataFrame(
            {"GP1": [1.0, 2.0], "other_col": ["x", "y"]}, index=["s0", "s1"]
        )

    def test_repeated_calls_with_same_filenames_hit_cache(
        self, load_dataset_excel_calls, orig_df
    ):
        for _ in range(3):
            load_glycompare_data(
                orig_df, ["GP1"], "abd.xlsx", "annot.xlsx", data_dir="data"
            )

        # Two files, loaded once each, regardless of 3 repeated calls.
        assert len(load_dataset_excel_calls) == 2

    def test_different_filenames_are_not_cached_together(
        self, load_dataset_excel_calls, orig_df
    ):
        load_glycompare_data(
            orig_df, ["GP1"], "abd.xlsx", "annot.xlsx", data_dir="data"
        )
        load_glycompare_data(
            orig_df, ["GP1"], "abd2.xlsx", "annot2.xlsx", data_dir="data"
        )

        assert len(load_dataset_excel_calls) == 4

    def test_clear_cache_forces_reload(self, load_dataset_excel_calls, orig_df):
        load_glycompare_data(
            orig_df, ["GP1"], "abd.xlsx", "annot.xlsx", data_dir="data"
        )
        clear_glycompare_excel_cache()
        load_glycompare_data(
            orig_df, ["GP1"], "abd.xlsx", "annot.xlsx", data_dir="data"
        )

        assert len(load_dataset_excel_calls) == 4

    def test_returned_frame_is_an_independent_copy(
        self, load_dataset_excel_calls, orig_df
    ):
        _, X1 = load_glycompare_data(
            orig_df, ["GP1"], "abd.xlsx", "annot.xlsx", data_dir="data"
        )
        X1.iloc[0, 0] = 999.0

        _, X2 = load_glycompare_data(
            orig_df, ["GP1"], "abd.xlsx", "annot.xlsx", data_dir="data"
        )

        assert X2.iloc[0, 0] != 999.0
        assert len(load_dataset_excel_calls) == 2  # still a cache hit

    def test_fresh_processor_instance_reuses_cache(
        self, load_dataset_excel_calls, orig_df
    ):
        """Simulates loco_cv._safe_clone: every LOCO task gets a fresh
        GlyCompareProcessor instance (X_glycomotif_full reset to None by
        __init__), so without the module-level cache each one's first
        fit() would re-read the Excel files from disk."""
        kwargs = dict(
            orig_df=orig_df,
            coda_cols=["GP1"],
            abd_fname="abd.xlsx",
            annot_fname="annot.xlsx",
            data_dir="data",
        )

        first = GlyCompareProcessor(**kwargs)
        first.fit(None)
        assert len(load_dataset_excel_calls) == 2

        second = GlyCompareProcessor(**kwargs)  # fresh instance
        assert second.X_glycomotif_full is None
        second.fit(None)

        assert len(load_dataset_excel_calls) == 2  # no new disk reads


class TestGlyCompareAlignment:
    """Glycomotif rows are matched to participants by ID, not by row position."""

    ANNOT = pd.DataFrame({"Name": ["A", "B"], "IUPAC": ["Glycan-A", "Glycan-B"]})

    @pytest.fixture
    def orig_df(self):
        return pd.DataFrame(
            {"GP1": [1.0, 2.0, 3.0], "other_col": ["x", "y", "z"]},
            index=pd.Index(["s0", "s1", "s2"], name="Imperial_ID"),
        )

    @pytest.fixture
    def abundance(self):
        # Each value encodes its participant, so a misaligned row is visible.
        return pd.DataFrame(
            {"A": [0.0, 10.0, 20.0], "B": [0.5, 10.5, 20.5]}, index=["s0", "s1", "s2"]
        )

    @pytest.fixture
    def workbook(self, monkeypatch):
        """Serve the abundance frame set on this fixture as the workbook."""
        served = {}

        def _fake_load(fname, data_dir=None, index_col=None):
            if "abd" in str(fname):
                assert index_col == 0, "the ID column must be read as the index"
                return served["abd"]
            return self.ANNOT

        import ibd_biom_glycoda.data.dataset as dataset_module

        monkeypatch.setattr(dataset_module, "load_dataset_excel", _fake_load)
        return served

    def _load(self, orig_df):
        return load_glycompare_data(
            orig_df, ["GP1"], "abd.xlsx", "annot.xlsx", data_dir="data"
        )

    def test_rows_follow_participant_ids(self, workbook, orig_df, abundance):
        workbook["abd"] = abundance.iloc[::-1]

        _, X = self._load(orig_df)

        assert list(X.index) == ["s0", "s1", "s2"]
        assert X.index.name == "Imperial_ID"
        assert list(X.columns) == ["Glycan-A", "Glycan-B"]
        np.testing.assert_array_equal(X["Glycan-A"], [0.0, 10.0, 20.0])

    def test_workbook_row_order_does_not_change_the_result(
        self, workbook, orig_df, abundance
    ):
        workbook["abd"] = abundance
        _, ordered = self._load(orig_df)
        clear_glycompare_excel_cache()
        workbook["abd"] = abundance.iloc[[2, 0, 1]]
        _, shuffled = self._load(orig_df)

        pd.testing.assert_frame_equal(ordered, shuffled)

    def test_participants_absent_from_orig_df_are_ignored(
        self, workbook, orig_df, abundance
    ):
        workbook["abd"] = abundance
        _, X = self._load(orig_df.loc[["s2", "s0"]])

        assert list(X.index) == ["s2", "s0"]
        np.testing.assert_array_equal(X["Glycan-A"], [20.0, 0.0])

    def test_missing_participant_raises(self, workbook, orig_df, abundance):
        workbook["abd"] = abundance.drop(index="s1")

        with pytest.raises(KeyError, match="1 participants are missing"):
            self._load(orig_df)

    def test_duplicate_workbook_id_raises(self, workbook, orig_df, abundance):
        workbook["abd"] = pd.concat([abundance, abundance.loc[["s1"]]])

        with pytest.raises(ValueError, match="repeats participant IDs"):
            self._load(orig_df)


GLYCOMOTIF_WORKBOOK = DATASETS_DIR / "glycomotif_abd_df.xlsx"
BASELINE_WORKBOOK = DATASETS_DIR / "ibd_biom_prospective_dataset_baseline.xlsx"


@pytest.mark.skipif(
    not (GLYCOMOTIF_WORKBOOK.exists() and BASELINE_WORKBOOK.exists()),
    reason="baseline or glycomotif workbook not available",
)
def test_glycomotif_workbook_covers_every_participant_once():
    """The real workbook holds exactly the analyzed participants, each once."""
    raw = load_dataset_excel(BASELINE_WORKBOOK.name, data_dir=DATASETS_DIR)
    df_full, coda_cols = prepare_ibd_dataset(raw, binary=True)

    _, X = load_glycompare_data(
        df_full,
        coda_cols,
        GLYCOMOTIF_WORKBOOK.name,
        "glycomotif_annot_df.xlsx",
        data_dir=DATASETS_DIR,
    )
    workbook_ids = load_dataset_excel(
        GLYCOMOTIF_WORKBOOK.name, data_dir=DATASETS_DIR, index_col=0
    ).index

    assert workbook_ids.is_unique
    assert set(workbook_ids) == set(df_full.index)
    assert X.index.equals(df_full.index)
    assert X.notna().all().all()


# --- Trait balance processor --------------------------------------------


def _peak_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = np.exp(rng.normal(size=(n, len(PEAK_COLUMNS))))
    return pd.DataFrame(
        100 * raw / raw.sum(axis=1, keepdims=True), columns=list(PEAK_COLUMNS.values())
    )


def test_balance_processor_returns_the_trait_balances() -> None:
    frame = _peak_frame(30, 0)
    processor = TraitBalanceProcessor().fit(frame)
    np.testing.assert_allclose(
        processor.transform(frame), trait_balance_frame(frame).to_numpy()
    )
    assert list(processor.get_feature_names_out()) == [b.name for b in TRAIT_BALANCES]


def test_balance_processor_learns_nothing_from_its_fit_data() -> None:
    held_out = _peak_frame(10, 1)
    first = TraitBalanceProcessor().fit(_peak_frame(50, 2)).transform(held_out)
    second = TraitBalanceProcessor().fit(_peak_frame(80, 3)).transform(held_out)
    np.testing.assert_array_equal(first, second)


def test_balance_processor_rejects_arrays_without_peak_identity() -> None:
    with pytest.raises(TypeError):
        TraitBalanceProcessor().fit(_peak_frame(5, 0).to_numpy())


def test_balance_processor_works_inside_the_scaled_pipeline() -> None:
    frame = _peak_frame(40, 4)
    pipeline = make_preprocessors({"Traits": TraitBalanceProcessor()}, ["Traits"])[
        "Traits"
    ]
    transformed = pipeline.fit(frame).transform(frame)
    assert transformed.shape == (40, len(TRAIT_BALANCES))
    np.testing.assert_allclose(np.median(transformed, axis=0), 0.0, atol=1e-12)


def test_centered_logratio_is_the_log_ratio_to_the_geometric_mean() -> None:
    frame = _peak_frame(30, 5)
    clr = tf.centered_logratios(frame)
    geometric_mean = np.exp(np.log(frame).mean(axis=1))
    np.testing.assert_allclose(clr, np.log(frame.div(geometric_mean, axis=0)))
    np.testing.assert_allclose(clr.sum(axis=1), 0.0, atol=1e-12)
    # Closure: rescaling each row leaves the log-ratios unchanged.
    rescaled = frame.mul(np.arange(1, 31), axis=0)
    np.testing.assert_allclose(tf.centered_logratios(rescaled), clr, atol=1e-12)
    assert clr.index.equals(frame.index) and clr.columns.equals(frame.columns)


def test_centered_logratio_keeps_the_input_type_and_double_centers_on_request() -> None:
    frame = _peak_frame(30, 6)
    array = tf.centered_logratios(frame.to_numpy())
    assert isinstance(array, np.ndarray)
    np.testing.assert_array_equal(array, tf.centered_logratios(frame).to_numpy())
    double = tf.centered_logratios(frame, double_centered=True)
    np.testing.assert_allclose(double.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(double.sum(axis=1), 0.0, atol=1e-12)


@pytest.mark.parametrize("bad_value", [0.0, -1.0, np.nan, np.inf])
def test_centered_logratio_rejects_parts_that_are_not_positive(bad_value) -> None:
    frame = _peak_frame(5, 7)
    frame.iloc[0, 0] = bad_value
    with pytest.raises(ValueError, match="strictly positive"):
        tf.centered_logratios(frame)
