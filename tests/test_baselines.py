"""Tests for the naive baselines every model result is scored against."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecast.baselines import (
    hour_of_week_climatology,
    naive,
    naive_24h,
    naive_168h,
)


def _hourly(start: str, periods: int, tz: str = "UTC") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=periods, freq="h", tz=tz)


def test_naive_24h_copies_the_same_hour_yesterday() -> None:
    index = _hourly("2024-01-01", 72)
    y = pd.Series(np.arange(len(index), dtype=float), index=index)
    target = index[-24:]

    forecast = naive_24h(y, pd.Series(target))

    assert list(forecast.index) == list(range(len(target)))
    np.testing.assert_allclose(forecast.to_numpy(), y.reindex(target - pd.Timedelta(hours=24)).to_numpy())


def test_naive_168h_copies_the_same_hour_last_week() -> None:
    index = _hourly("2024-01-01", 24 * 8)
    y = pd.Series(np.arange(len(index), dtype=float), index=index)
    target = index[-24:]

    forecast = naive_168h(y, pd.Series(target))

    np.testing.assert_allclose(forecast.to_numpy(), y.reindex(target - pd.Timedelta(hours=168)).to_numpy())


def test_naive_is_nan_where_history_is_missing() -> None:
    index = _hourly("2024-01-01", 24)
    y = pd.Series(np.arange(len(index), dtype=float), index=index)

    forecast = naive(y, pd.Series(index), lag_hours=24)

    assert forecast.isna().all()


def test_climatology_averages_the_matching_weekday_and_hour() -> None:
    index = _hourly("2024-01-01", 24 * 14)  # two whole weeks
    y = pd.Series(np.arange(len(index), dtype=float), index=index)
    target = index[-24:]

    climatology = hour_of_week_climatology(y, pd.Series(index), pd.Series(target))

    # Every weekday-hour slot appears twice in the training window, 168h apart.
    week_ago = y.reindex(target - pd.Timedelta(hours=168)).to_numpy()
    np.testing.assert_allclose(climatology.to_numpy(), (week_ago + y.reindex(target).to_numpy()) / 2)


def test_climatology_uses_local_time_not_the_input_timezone() -> None:
    # 23:00 UTC is already the next day in Berlin, so the slot keys only line up
    # if the baseline converts to the local timezone before grouping.
    utc_index = _hourly("2024-01-01 23:00", 24 * 14, tz="UTC")
    values = pd.Series(np.arange(len(utc_index), dtype=float), index=utc_index)
    target = utc_index[-24:]

    from_utc = hour_of_week_climatology(values, pd.Series(utc_index), pd.Series(target))
    berlin = "Europe/Berlin"
    from_berlin = hour_of_week_climatology(
        values,
        pd.Series(utc_index.tz_convert(berlin)),
        pd.Series(target.tz_convert(berlin)),
    )

    assert not from_utc.isna().any()
    np.testing.assert_allclose(from_utc.to_numpy(), from_berlin.to_numpy())
