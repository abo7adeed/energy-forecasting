"""Download hourly solar, wind and load data for Germany from the Energy-Charts API.

Source : Energy-Charts (Fraunhofer ISE), https://api.energy-charts.info
Licence: CC BY 4.0, attribution "energy-charts.info". The API states the licence
         in every response; this script refuses to keep a response whose licence
         field is not CC BY 4.0, so a silent change of terms fails the download
         instead of ending up in the repo.

The raw 15-minute series are averaged to hourly means and written to
data/processed/de_hourly.csv, which is the file every other script reads.

Usage:
    python scripts/download_data.py --start 2024-12-01 --end 2026-12-15
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.energy-charts.info/v2/public_power"
COUNTRY = "de"
SERIES = ["solar", "wind_onshore", "wind_offshore", "load"]
EXPECTED_LICENCE = "CC BY 4.0"
ROOT = Path(__file__).resolve().parents[1]


def fetch(start: str, end: str, retries: int = 3) -> dict:
    query = urllib.parse.urlencode({"country": COUNTRY, "start": start, "end": end})
    url = f"{API}?{query}"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = json.load(response)
            licence = str(payload.get("license", ""))
            if not licence.startswith(EXPECTED_LICENCE):
                raise RuntimeError(f"unexpected licence {licence!r} for {url}")
            return payload
        except Exception as error:  # noqa: BLE001 - retry on any transport error
            last_error = error
            print(f"  attempt {attempt + 1} failed: {error}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}") from last_error


def chunk_ranges(start: str, end: str) -> list[tuple[str, str]]:
    """One request per calendar year, so a failure only costs one year."""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    ranges = []
    cursor = start_ts
    while cursor <= end_ts:
        stop = min(pd.Timestamp(year=cursor.year, month=12, day=31), end_ts)
        ranges.append((cursor.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")))
        cursor = stop + pd.Timedelta(days=1)
    return ranges


def payload_to_frame(payload: dict) -> pd.DataFrame:
    rows = payload["data"]
    timestamps = pd.to_datetime([row["timestamp"] for row in rows], utc=True)
    frame = pd.DataFrame(
        {name: [row["values"].get(name) for row in rows] for name in SERIES},
        index=timestamps,
    )
    return frame.astype("float64")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-12-01")
    parser.add_argument("--end", default="2026-12-15")
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--out", default=str(ROOT / "data" / "processed" / "de_hourly.csv"))
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for chunk_start, chunk_end in chunk_ranges(args.start, args.end):
        cache = raw_dir / f"public_power_de_{chunk_start}_{chunk_end}.json"
        if cache.exists():
            print(f"cached  {cache.name}")
            payload = json.loads(cache.read_text())
        else:
            print(f"fetch   {chunk_start} .. {chunk_end}")
            payload = fetch(chunk_start, chunk_end)
            cache.write_text(json.dumps(payload))
        print(f"  {payload['available_from']} .. {payload['available_until']} "
              f"({payload['resolution']}, licence: {payload['license']})")
        frames.append(payload_to_frame(payload))

    quarter_hourly = pd.concat(frames).sort_index()
    quarter_hourly = quarter_hourly[~quarter_hourly.index.duplicated(keep="first")]

    # 15-minute means -> hourly means. The index is UTC, so DST creates no gaps.
    hourly = quarter_hourly.resample("1h").mean()
    hourly = hourly.loc[(hourly.index >= pd.Timestamp(args.start, tz="UTC"))
                        & (hourly.index < pd.Timestamp(args.end, tz="UTC")
                           + pd.Timedelta(days=1))]
    hourly.index.name = "timestamp_utc"
    hourly = hourly[["solar", "wind_onshore", "wind_offshore", "load"]]

    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h", tz="UTC")
    missing = full_index.difference(hourly.index)
    nans = hourly.isna().sum().to_dict()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hourly.round(3).to_csv(out, float_format="%.3f")

    print()
    print(f"wrote {out}")
    print(f"rows {len(hourly)}  {hourly.index.min()} .. {hourly.index.max()}")
    print(f"missing hours: {len(missing)}  NaN per column: {nans}")
    print(hourly.describe().round(1).to_string())


if __name__ == "__main__":
    main()
