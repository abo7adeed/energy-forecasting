"""Anomaly screening on the hourly generation and load series.

Two layers, because they answer different questions:

1. **Rules** - what an operator would check first on SCADA data: missing hours,
   negative generation, generation while the sun is down, a sensor stuck at one
   value, and a value far from what the same hour of the week normally does
   (measured against the recent spread, not one spread for the whole series).
2. **IsolationForest** - a multivariate check on the same hourly features, used
   as a second opinion rather than as the only detector, because a tree ensemble
   flags "unusual" points without saying why.

Both layers are deliberately causal: the "expected" value for hour t is built
from the previous four weeks only, so a detector run over a growing series never
changes its verdict about the past.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import LOCAL_TZ, sun_features


def _hour_of_week(index: pd.DatetimeIndex) -> np.ndarray:
    local = index.tz_convert(LOCAL_TZ) if index.tz is not None else index
    return np.asarray(local.dayofweek) * 24 + np.asarray(local.hour)


def robust_expected(y: pd.Series, weeks: int = 4) -> pd.Series:
    """Median of the same hour-of-week over the previous ``weeks`` weeks (causal)."""
    keyed = pd.DataFrame({"value": y.to_numpy(), "slot": _hour_of_week(y.index)})
    expected = np.full(len(keyed), np.nan)
    for _, group in keyed.groupby("slot", sort=False):
        expected[group.index.to_numpy()] = (
            group["value"].shift(1).rolling(weeks, min_periods=2).median().to_numpy()
        )
    return pd.Series(expected, index=y.index)


def local_scale(deviation: pd.Series, window_hours: int = 24 * 28) -> pd.Series:
    """Robust spread of recent deviations (median absolute deviation, causal).

    A single global spread is wrong for a series whose variability itself moves
    with the season, which is exactly what generation does.
    """
    return 1.4826 * deviation.abs().shift(1).rolling(
        window_hours, min_periods=24 * 7
    ).median()


def detect_anomalies(
    y: pd.Series,
    name: str,
    sun_elevation: pd.Series | None = None,
    clearsky_ghi: pd.Series | None = None,
    mad_factor: float = 4.0,
    flatline_hours: int = 6,
    min_flatline_sun_elevation: float = 5.0,
    daytime_ghi: float = 300.0,
) -> pd.DataFrame:
    """Return one row per flagged hour with the rule that flagged it."""
    y = y.astype(float)
    events: list[dict] = []

    def add(mask, rule: str, expected: pd.Series | None = None) -> None:
        for position in np.flatnonzero(np.asarray(mask)):
            events.append(
                {
                    "target": name,
                    "timestamp_utc": y.index[position],
                    "rule": rule,
                    "value": float(y.iloc[position]),
                    "expected": (
                        float(expected.iloc[position]) if expected is not None else np.nan
                    ),
                }
            )

    # 1. missing hours
    full = pd.date_range(y.index.min(), y.index.max(), freq="1h", tz=y.index.tz)
    add(~y.index.isin(full) | y.isna(), "missing")

    # 2. physically impossible values
    add(y < -1.0, "negative")

    # 3. solar generation while the sun is below the horizon
    if name == "solar" and sun_elevation is not None:
        # -5 degrees, not 0: there is real diffuse light during civil twilight
        add((sun_elevation < -5.0) & (y > max(50.0, 0.005 * float(y.max()))), "generation_at_night")

    # 4. stuck sensor: the same value for flatline_hours in a row
    flat = y.diff().abs().le(1e-9)
    stuck = flat.rolling(flatline_hours, min_periods=flatline_hours).sum().ge(flatline_hours - 1)
    stuck = stuck & (y != 0)  # a solar farm at zero all night is normal, not stuck
    if sun_elevation is not None:
        stuck = stuck & (sun_elevation > min_flatline_sun_elevation)
    add(stuck, "flatline")

    # 5. far from the same hour-of-week over the previous four weeks, measured
    #    against the recent spread of that deviation rather than a global one.
    #    For solar this rule only looks at hours with real irradiance: at low sun
    #    the expected value swings by a factor of two within a fortnight, so the
    #    rule would just flag every winter morning.
    expected = robust_expected(y)
    deviation = y - expected
    scale = local_scale(deviation)
    mask = (deviation.abs() > mad_factor * scale) & scale.gt(0)
    if clearsky_ghi is not None and name == "solar":
        # Solar also has to be off by a *relative* margin: in spring the
        # four-week-old expectation is wrong by a third at midday just because
        # the days are longer, and that is not an anomaly.
        mask = mask & (clearsky_ghi > daytime_ghi) & (deviation.abs() > 0.7 * expected.abs())
    add(mask.fillna(False), "seasonal_deviation", expected)

    rules = pd.DataFrame(events)
    if rules.empty:
        rules = pd.DataFrame(columns=["target", "timestamp_utc", "rule", "value", "expected"])
    return rules


def isolation_forest_flags(
    y: pd.Series, contamination: float = 0.005, random_state: int = 42
) -> pd.Series:
    """Multivariate second opinion on the same hours."""
    local = y.index.tz_convert(LOCAL_TZ)
    expected = robust_expected(y)
    features = pd.DataFrame(
        {
            "value": y.to_numpy(),
            "deviation": (y - expected).to_numpy(),
            "hour": np.asarray(local.hour),
            "dow": np.asarray(local.dayofweek),
            "roll_std_24": y.rolling(24, min_periods=24).std().to_numpy(),
        },
        index=y.index,
    ).dropna()
    model = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=random_state
    )
    labels = model.fit_predict(features)
    flags = pd.Series(False, index=y.index)
    flags.loc[features.index] = labels == -1
    return flags
