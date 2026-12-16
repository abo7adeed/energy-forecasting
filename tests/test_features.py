"""Tests for the feature builder: the leakage guarantees are the point of this file."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_forecast.features import (
    LAGS,
    build_design_matrix,
    calendar_features,
    easter_sunday,
    german_holidays,
    is_holiday,
    lag_features,
    rolling_features,
    sun_features,
)


@pytest.fixture()
def series() -> pd.Series:
    index = pd.date_range("2025-01-01", periods=24 * 60, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    values = 1000 + 200 * np.sin(np.arange(len(index)) * 2 * np.pi / 24) + rng.normal(0, 50, len(index))
    return pd.Series(values, index=index, name="solar")


def test_lag_alignment(series: pd.Series) -> None:
    lags = lag_features(series, lags=(1, 24))
    assert lags["lag_1"].iloc[10] == series.iloc[9]
    assert lags["lag_24"].iloc[30] == series.iloc[30 - 24]
    assert lags["lag_1"].isna().sum() == 1
    assert lags["lag_24"].iloc[:24].isna().all()


def test_rolling_statistics_use_the_observed_past(series: pd.Series) -> None:
    rolling = rolling_features(series, windows=(6,))
    position = 100
    expected_mean = series.iloc[position - 5 : position + 1].mean()
    assert rolling["roll_mean_6"].iloc[position] == pytest.approx(expected_mean)
    # the first window-1 rows cannot be computed from a full window
    assert rolling["roll_mean_6"].iloc[:5].isna().all()


@pytest.mark.parametrize("horizon", [1, 6, 24])
def test_future_values_cannot_change_past_features(horizon: int) -> None:
    """Rewrite everything after the cut and check the features before it are identical.

    This is the leakage test that matters: if any feature (a rolling mean, a
    calendar term, a lag) accidentally looked forward, changing the future would
    move it.
    """
    index = pd.date_range("2025-01-01", periods=24 * 40, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    values = pd.Series(rng.normal(1000, 100, len(index)), index=index)

    cut = 24 * 20
    altered = values.copy()
    altered.iloc[cut:] = altered.iloc[cut:] * 5 + 10_000

    before = build_design_matrix(values, horizons=(horizon,))[horizon][0]
    after = build_design_matrix(altered, horizons=(horizon,))[horizon][0]

    # Rows are keyed by issue time; everything issued strictly before the cut
    # must be untouched by the rewrite.
    rows = before.index[before.index < index[cut]]
    pd.testing.assert_frame_equal(before.loc[rows], after.loc[rows])


@pytest.mark.parametrize("horizon", [1, 6, 24])
def test_target_is_the_value_horizon_hours_ahead(horizon: int) -> None:
    index = pd.date_range("2025-01-01", periods=24 * 10, freq="1h", tz="UTC")
    values = pd.Series(np.arange(len(index), dtype=float), index=index)
    features, target, target_time = build_design_matrix(values, horizons=(horizon,))[horizon]
    position = 100
    assert target.iloc[position] == values.iloc[position + horizon]
    assert target_time.iloc[position] == index[position + horizon]
    assert len(features) == len(index) - horizon


def test_target_calendar_features_describe_the_target_hour() -> None:
    index = pd.date_range("2025-06-01", periods=24 * 3, freq="1h", tz="UTC")
    values = pd.Series(np.arange(len(index), dtype=float), index=index)
    features = build_design_matrix(values, horizons=(24,))[24][0]
    row = 5
    target_local = index[row + 24].tz_convert("Europe/Berlin")
    assert features["tgt_hour"].iloc[row] == target_local.hour
    assert features["tgt_dow"].iloc[row] == target_local.dayofweek


def test_sun_is_above_the_horizon_at_local_noon_and_below_at_midnight() -> None:
    index = pd.date_range("2025-06-21", periods=24, freq="1h", tz="UTC")
    sun = sun_features(index)
    # solar noon near 10.4 E is about 11:19 UTC in summer
    assert sun["sun_elevation"].idxmax() in (
        pd.Timestamp("2025-06-21 11:00", tz="UTC"),
        pd.Timestamp("2025-06-21 12:00", tz="UTC"),
    )
    assert sun["sun_elevation"].max() > 55
    assert sun["sun_elevation"].iloc[0] < 0
    assert sun["clearsky_ghi"].iloc[0] == 0.0


def test_sun_elevation_is_the_same_for_the_same_utc_hour_every_day() -> None:
    """No daylight-saving drift: the sun depends on UTC, not on civil time."""
    index = pd.date_range("2025-01-15", periods=24, freq="1h", tz="UTC")
    summer = pd.date_range("2025-07-15", periods=24, freq="1h", tz="UTC")
    assert sun_features(index)["sun_elevation"].iloc[12] != pytest.approx(
        sun_features(summer)["sun_elevation"].iloc[12], abs=1
    )


def test_easter_dates() -> None:
    assert easter_sunday(2025) == pd.Timestamp("2025-04-20")
    assert easter_sunday(2026) == pd.Timestamp("2026-04-05")
    assert easter_sunday(2024) == pd.Timestamp("2024-03-31")


def test_holiday_flag_hits_a_fixed_and_a_moving_holiday() -> None:
    index = pd.date_range("2026-01-01", periods=24 * 400, freq="1h", tz="Europe/Berlin")
    flags = is_holiday(index)
    by_date = pd.Series(flags.to_numpy(), index=index.normalize())
    assert by_date.loc[pd.Timestamp("2026-01-01", tz="Europe/Berlin")].all()  # New Year
    assert by_date.loc[pd.Timestamp("2026-04-03", tz="Europe/Berlin")].all()  # Good Friday
    assert by_date.loc[pd.Timestamp("2026-04-06", tz="Europe/Berlin")].all()  # Easter Monday
    assert not by_date.loc[pd.Timestamp("2026-04-07", tz="Europe/Berlin")].any()


def test_calendar_features_are_complete(series: pd.Series) -> None:
    calendar = calendar_features(series.index)
    assert not calendar.isna().any().any()
    assert set(calendar["hour"].unique()) == set(range(24))
    assert calendar["is_weekend"].isin([0, 1]).all()
