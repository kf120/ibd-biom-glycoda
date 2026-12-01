"""Participant-aligned data for the splits of one LOCO fold."""

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from ibd_biom_glycoda.utils.helpers import get_safe_index

__all__ = ["LOCO_SPLITS", "SplitData"]

LOCO_SPLITS = ("train", "val_in", "test_in", "test_out")
"""Fold training, validation, out-of-fold, and held-out-cohort splits."""


@dataclass(frozen=True)
class SplitData:
    """Model inputs and evaluation metadata for one split, aligned row by row.

    Attributes
    ----------
    X
        Raw GP abundances; a DataFrame indexed by participant in LOCO runs.
    Z
        Scaled covariates [sex, age], as passed to the estimators.
    Z_bin
        Binned covariates [sex, age bin].
    y
        Outcome labels.
    V
        One-hot cohort indicators.
    participant_id, age, age_group, sex
        Unscaled evaluation metadata.

    Raises
    ------
    ValueError
        If the fields do not all have the same number of rows.
    """

    X: pd.DataFrame | np.ndarray
    Z: np.ndarray
    Z_bin: np.ndarray
    y: np.ndarray
    V: np.ndarray
    participant_id: np.ndarray
    age: np.ndarray
    age_group: np.ndarray
    sex: np.ndarray

    def __post_init__(self) -> None:
        lengths = {field.name: len(getattr(self, field.name)) for field in fields(self)}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"SplitData fields differ in length: {lengths}.")

    def __len__(self) -> int:
        return len(self.y)

    def take(self, positions: Sequence[int] | np.ndarray) -> "SplitData":
        """Return the rows at ``positions``, in that order."""
        return SplitData(
            **{
                field.name: get_safe_index(getattr(self, field.name), positions)
                for field in fields(self)
            }
        )
