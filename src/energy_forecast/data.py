"""Load and sanity-check the hourly series."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGETS = ("solar", "wind", "load")
LOCAL_TZ = "Europe/Berlin"


def load_hourly(path: str | Path) -> pd.DataFrame:
    """Read data/processed/de_hourly.csv and return an hourly UTC-indexed frame.

    Columns: solar, wind_onshore, wind_offshore, load (MW, hourly means),
    plus wind = wind_onshore + wind_offshore.
    """
    frame = pd.read_csv(path, parse_dates=["timestamp_utc"])
    frame = frame.set_index("timestamp_utc").sort_index()
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")

    if frame.index.has_duplicates:
        raise ValueError("duplicate timestamps in the input file")
    expected = pd.date_range(frame.index.min(), frame.index.max(), freq="1h", tz="UTC")
    if len(expected) != len(frame):
        raise ValueError(f"{len(expected) - len(frame)} missing hours in the input file")

    frame["wind"] = frame["wind_onshore"] + frame["wind_offshore"]
    return frame[["solar", "wind", "load"]]


def local_time(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Convert a UTC index to German local time (for calendar features only)."""
    return index.tz_convert(LOCAL_TZ)
