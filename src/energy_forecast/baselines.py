"""Naive baselines the model has to beat.

A forecast is only worth something if it beats what the grid operator already
has for free, so every result table carries these three:

* ``naive_24h``  - same hour yesterday (persistence of the daily cycle)
* ``naive_168h`` - same hour last week (persistence of the weekly cycle)
* ``climatology`` - the average for this weekday and hour in the training data
"""

from __future__ import annotations

import pandas as pd

from .features import LOCAL_TZ


def naive(y: pd.Series, target_time: pd.Series, lag_hours: int) -> pd.Series:
    """Value observed ``lag_hours`` before each target hour."""
    lookup = y.reindex(pd.DatetimeIndex(target_time) - pd.Timedelta(hours=lag_hours))
    return pd.Series(lookup.to_numpy(), index=target_time.index)


def naive_24h(y: pd.Series, target_time: pd.Series) -> pd.Series:
    return naive(y, target_time, 24)


def naive_168h(y: pd.Series, target_time: pd.Series) -> pd.Series:
    return naive(y, target_time, 168)


def hour_of_week_climatology(
    train_values: pd.Series, train_target_time: pd.Series, target_time: pd.Series
) -> pd.Series:
    """Mean of the training values for the same weekday-and-hour slot."""
    train_local = pd.DatetimeIndex(train_target_time).tz_convert(LOCAL_TZ)
    train_keys = pd.MultiIndex.from_arrays(
        [train_local.dayofweek, train_local.hour], names=["dow", "hour"]
    )
    table = pd.Series(train_values.to_numpy(), index=train_keys).groupby(level=[0, 1]).mean()

    local = pd.DatetimeIndex(target_time).tz_convert(LOCAL_TZ)
    target_keys = pd.MultiIndex.from_arrays([local.dayofweek, local.hour], names=["dow", "hour"])
    return pd.Series(table.reindex(target_keys).to_numpy(), index=target_time.index)
