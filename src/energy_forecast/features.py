"""Time-aware feature engineering.

The rule this module enforces: every feature of a forecast issued at hour ``t``
for target hour ``t + h`` is computed from data at or before ``t``, or from
quantities that are known in advance for ``t + h`` (calendar, public holidays,
sun position). Nothing after ``t`` is used, so the design matrix cannot leak the
future. ``tests/test_features.py`` checks this by rewriting the future and
confirming the features do not move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# How far back we look. 1-3 h capture persistence, 24 h the daily cycle,
# 168 h the weekly cycle.
LAGS = (1, 2, 3, 23, 24, 25, 47, 48, 49, 167, 168, 169)
ROLLING_WINDOWS = (6, 24, 168)

LOCAL_TZ = "Europe/Berlin"
LATITUDE = 51.2  # approximate centre of Germany
LONGITUDE = 10.4


def lag_features(y: pd.Series, lags=LAGS) -> pd.DataFrame:
    """Past values of the target. Row t holds y[t-1], y[t-2], ... only."""
    return pd.DataFrame({f"lag_{k}": y.shift(k) for k in lags}, index=y.index)


def rolling_features(y: pd.Series, windows=ROLLING_WINDOWS) -> pd.DataFrame:
    """Rolling statistics of the observed past, ending at t (so they include y[t])."""
    out: dict[str, pd.Series] = {}
    for window in windows:
        rolling = y.rolling(window, min_periods=window)
        out[f"roll_mean_{window}"] = rolling.mean()
        out[f"roll_std_{window}"] = rolling.std()
    out["roll_max_24"] = y.rolling(24, min_periods=24).max()
    out["roll_min_24"] = y.rolling(24, min_periods=24).min()
    return pd.DataFrame(out, index=y.index)


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar of each timestamp, in German local time."""
    local = index.tz_convert(LOCAL_TZ) if index.tz is not None else index
    hour = np.asarray(local.hour)
    dow = np.asarray(local.dayofweek)
    frame = pd.DataFrame(
        {
            "hour": hour,
            "dow": dow,
            "month": np.asarray(local.month),
            "is_weekend": (dow >= 5).astype(int),
            "is_holiday": is_holiday(local).to_numpy().astype(int),
        },
        index=index,
    )
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24)
    frame["doy_sin"] = np.sin(2 * np.pi * np.asarray(local.dayofyear) / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * np.asarray(local.dayofyear) / 365.25)
    return frame


def sun_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Sun elevation and a clear-sky irradiance proxy for each timestamp.

    Computed from the clock and a single latitude/longitude, so it is known
    arbitrarily far ahead. Uses UTC + longitude/15 (local mean solar time)
    rather than civil time, so daylight saving cannot shift the sun.
    """
    utc = index.tz_convert("UTC") if index.tz is not None else index
    solar_hour = (utc.hour.to_numpy() + utc.minute.to_numpy() / 60.0 + LONGITUDE / 15.0) % 24
    day_of_year = utc.dayofyear.to_numpy()

    gamma = 2 * np.pi / 365.0 * (day_of_year - 1 + (solar_hour - 12) / 24)
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.001480 * np.sin(3 * gamma)
    )
    hour_angle = np.radians(15.0 * (solar_hour - 12))
    cos_zenith = (
        np.sin(np.radians(LATITUDE)) * np.sin(declination)
        + np.cos(np.radians(LATITUDE)) * np.cos(declination) * np.cos(hour_angle)
    )
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    elevation = 90.0 - np.degrees(np.arccos(cos_zenith))

    # Haurwitz clear-sky global horizontal irradiance (W/m2). A smooth proxy for
    # "how much sun there would be if the sky were clean"; the model learns the
    # cloud/seasonal correction from history.
    safe_cos = np.maximum(cos_zenith, 1e-3)
    clear_sky = np.where(cos_zenith > 0, 1098.0 * safe_cos * np.exp(-0.059 / safe_cos), 0.0)

    return pd.DataFrame(
        {"sun_elevation": elevation, "clearsky_ghi": clear_sky}, index=index
    )


def base_features(y: pd.Series) -> pd.DataFrame:
    """Everything known at the issue time t: history, calendar of t, sun at t."""
    index = y.index
    return pd.concat(
        [lag_features(y), rolling_features(y), calendar_features(index), sun_features(index)],
        axis=1,
    )


def build_design_matrix(
    y: pd.Series, horizons=(1, 6, 12, 24)
) -> dict[int, tuple[pd.DataFrame, pd.Series, pd.Series]]:
    """Build one design matrix per forecast horizon.

    For horizon h, row t contains features known at t, the calendar and sun of
    the target hour t+h, the target value y[t+h], and the target timestamp.
    Rows whose target falls past the end of the series are dropped.
    """
    index = y.index
    known_ahead = pd.concat([calendar_features(index), sun_features(index)], axis=1)
    base = base_features(y)

    designs: dict[int, tuple[pd.DataFrame, pd.Series, pd.Series]] = {}
    for horizon in horizons:
        ahead = known_ahead.shift(-horizon).add_prefix("tgt_")
        features = pd.concat([base, ahead], axis=1)
        target = y.shift(-horizon).rename("y")
        target_time = pd.Series(index, index=index).shift(-horizon)

        keep = target_time.notna()
        designs[horizon] = (
            features.loc[keep],
            target.loc[keep],
            target_time.loc[keep],
        )
    return designs


# --------------------------------------------------------------------------- #
# German public holidays
# --------------------------------------------------------------------------- #

def easter_sunday(year: int) -> pd.Timestamp:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


def german_holidays(year: int) -> set[pd.Timestamp]:
    """Nationwide German public holidays (the nine that every state shares)."""
    easter = easter_sunday(year)
    fixed = [
        pd.Timestamp(year=year, month=1, day=1),
        pd.Timestamp(year=year, month=5, day=1),
        pd.Timestamp(year=year, month=10, day=3),
        pd.Timestamp(year=year, month=12, day=25),
        pd.Timestamp(year=year, month=12, day=26),
    ]
    moving = [
        easter - pd.Timedelta(days=2),  # Good Friday
        easter + pd.Timedelta(days=1),  # Easter Monday
        easter + pd.Timedelta(days=39),  # Ascension
        easter + pd.Timedelta(days=50),  # Whit Monday
    ]
    return set(fixed + moving)


def is_holiday(local_index: pd.DatetimeIndex) -> pd.Series:
    """True on a nationwide German public holiday (local date)."""
    local = pd.DatetimeIndex(local_index)
    dates = (local.tz_localize(None) if local.tz is not None else local).normalize()
    holiday_dates: set[pd.Timestamp] = set()
    for year in range(dates.year.min(), dates.year.max() + 1):
        holiday_dates |= german_holidays(year)
    return pd.Series(dates.isin(list(holiday_dates)), index=local_index)
