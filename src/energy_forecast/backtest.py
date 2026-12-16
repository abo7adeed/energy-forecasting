"""Rolling-origin (expanding-window) backtest splits.

Every fold is defined on the *target* time axis: a forecast row belongs to the
window that contains the hour it predicts. Training rows are those whose target
hour is before the calibration window, so a fold can never see the future it is
scored on. ``tests/test_backtest.py`` checks the three windows are disjoint and
that the test windows tile the last part of the series exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    """One expanding-window split, all bounds on the target-time axis."""

    number: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp  # inclusive
    calib_start: pd.Timestamp  # first hour of the conformal calibration window
    calib_end: pd.Timestamp  # inclusive, the hour before test_start
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # inclusive

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"fold {self.number}: train {self.train_start:%Y-%m-%d}..{self.train_end:%Y-%m-%d}"
            f" | calib {self.calib_start:%Y-%m-%d}..{self.calib_end:%Y-%m-%d}"
            f" | test {self.test_start:%Y-%m-%d}..{self.test_end:%Y-%m-%d}"
        )


def rolling_origin_folds(
    index: pd.DatetimeIndex,
    n_folds: int = 6,
    test_days: int = 28,
    calib_days: int = 14,
    min_train_days: int = 300,
) -> list[Fold]:
    """Expanding-window folds, the last test window ending at the end of the data."""
    index = pd.DatetimeIndex(index).sort_values()
    test_len = int(test_days * 24)
    calib_len = int(calib_days * 24)

    folds: list[Fold] = []
    for k in range(n_folds):
        test_stop = len(index) - (n_folds - 1 - k) * test_len  # exclusive
        test_start_pos = test_stop - test_len
        calib_start_pos = test_start_pos - calib_len
        if calib_start_pos - min_train_days * 24 < 0:
            raise ValueError(
                "not enough history for this many folds: reduce n_folds or test_days"
            )
        folds.append(
            Fold(
                number=k,
                train_start=index[0],
                train_end=index[calib_start_pos - 1],
                calib_start=index[calib_start_pos],
                calib_end=index[test_start_pos - 1],
                test_start=index[test_start_pos],
                test_end=index[test_stop - 1],
            )
        )
    return folds


def fold_masks(target_time: pd.Series, fold: Fold) -> dict[str, pd.Series]:
    """Boolean masks for the train / calibration / test windows of one fold."""
    return {
        "train": target_time < fold.calib_start,
        "calib": (target_time >= fold.calib_start) & (target_time < fold.test_start),
        "test": (target_time >= fold.test_start) & (target_time <= fold.test_end),
    }
