"""Tests for participant identity across LOCO split boundaries."""

import numpy as np
import pandas as pd
import pytest

from ibd_biom_glycoda.analysis.loco_cv import split_train_validation
from ibd_biom_glycoda.data.dataset import prepare_loco_data
from ibd_biom_glycoda.data.splits import SplitData


def _numbered_split(n):
    positions = np.arange(n)
    return SplitData(
        X=pd.DataFrame(
            {"source_position": positions}, index=[f"p{i}" for i in positions]
        ),
        Z=np.column_stack([positions % 2, positions.astype(float)]),
        Z_bin=np.column_stack([positions % 2, positions // 10]),
        y=np.tile([0, 1], n // 2),
        V=np.eye(2)[positions % 2],
        participant_id=np.array([f"p{i}" for i in positions]),
        age=positions.astype(float),
        age_group=np.where(positions < n // 2, "<40", ">40"),
        sex=np.where(positions % 2 == 0, "M", "F"),
    )


def test_split_positions_preserve_source_identity():
    split = _numbered_split(20)

    train, validation = split_train_validation(split, test_size=0.25, random_state=7)

    assert (len(train), len(validation)) == (15, 5)
    assert set(train.participant_id).isdisjoint(validation.participant_id)
    for part in (train, validation):
        source = part.X["source_position"].to_numpy()
        np.testing.assert_array_equal(part.X.index, split.participant_id[source])
        for field in ("Z", "Z_bin", "y", "V", "participant_id", "age", "sex"):
            np.testing.assert_array_equal(
                getattr(part, field), getattr(split, field)[source]
            )


def test_take_keeps_every_field_aligned_in_the_requested_order():
    split = _numbered_split(10)

    taken = split.take([7, 2, 5])

    np.testing.assert_array_equal(taken.X["source_position"], [7, 2, 5])
    np.testing.assert_array_equal(taken.participant_id, ["p7", "p2", "p5"])
    np.testing.assert_array_equal(taken.Z[:, 1], [7.0, 2.0, 5.0])
    assert len(taken) == 3


def test_split_data_rejects_fields_of_different_lengths():
    split = _numbered_split(10)

    with pytest.raises(ValueError, match="differ in length"):
        SplitData(**{**vars(split), "sex": split.sex[:-1]})


def test_prepare_loco_data_rejects_duplicate_participant_ids():
    frame = pd.DataFrame(
        {"Cohort": ["UK", "US"]},
        index=pd.Index(["duplicate", "duplicate"], name="Imperial_ID"),
    )

    with pytest.raises(ValueError, match="unique participant IDs"):
        prepare_loco_data(frame, coda_cols=[], loco_test_cohort="UK")
