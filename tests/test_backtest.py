"""Tests for the backtest splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_forecast.backtest import fold_masks, rolling_origin_folds
from energy_forecast.features import build_design_matrix


@pytest.fixture()
def index() -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=24 * 500, freq="1h", tz="UTC")


def test_windows_are_ordered_and_never_overlap(index: pd.DatetimeIndex) -> None:
    folds = rolling_origin_folds(index, n_folds=6, test_days=28, calib_days=14)
    for fold in folds:
        assert fold.train_start < fold.train_end < fold.calib_start
        assert fold.calib_start <= fold.calib_end < fold.test_start
        assert fold.test_start <= fold.test_end


def test_test_windows_tile_the_end_of_the_series_exactly_once(index: pd.DatetimeIndex) -> None:
    folds = rolling_origin_folds(index, n_folds=6, test_days=28, calib_days=14)
    covered: list[pd.Timestamp] = []
    for fold in folds:
        window = pd.date_range(fold.test_start, fold.test_end, freq="1h", tz="UTC")
        assert len(window) == 28 * 24
        covered.extend(window)
    assert len(covered) == len(set(covered)), "test windows overlap"
    assert min(covered) == index[-28 * 24 * 6]
    assert max(covered) == index[-1]


def test_training_window_expands_and_keeps_a_minimum_history(index: pd.DatetimeIndex) -> None:
    folds = rolling_origin_folds(index, n_folds=6, test_days=28, calib_days=14, min_train_days=300)
    train_ends = [fold.train_end for fold in folds]
    assert train_ends == sorted(train_ends)
    for fold in folds:
        hours = (fold.train_end - fold.train_start) / pd.Timedelta(hours=1)
        assert hours >= 300 * 24


def test_no_training_target_reaches_into_the_test_window(index: pd.DatetimeIndex) -> None:
    """The whole point: a training row may not predict an hour that is scored."""
    values = pd.Series(np.arange(len(index), dtype=float), index=index)
    features, target, target_time = build_design_matrix(values, horizons=(24,))[24]
    folds = rolling_origin_folds(index, n_folds=3, test_days=28, calib_days=14)

    for fold in folds:
        masks = fold_masks(target_time, fold)
        assert masks["train"].any() and masks["test"].any()
        assert target_time[masks["train"]].max() < fold.calib_start
        assert target_time[masks["test"]].min() == fold.test_start
        assert target_time[masks["test"]].max() == fold.test_end
        assert not (masks["train"] & masks["test"]).any()
        assert not (masks["calib"] & masks["test"]).any()


def test_not_enough_history_is_an_error() -> None:
    short = pd.date_range("2025-01-01", periods=24 * 100, freq="1h", tz="UTC")
    with pytest.raises(ValueError):
        rolling_origin_folds(short, n_folds=6, test_days=28, calib_days=14, min_train_days=300)
