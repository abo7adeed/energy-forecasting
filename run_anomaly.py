"""Screen the hourly series for anomalies and write the flagged hours.

    python run_anomaly.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from energy_forecast.anomaly import detect_anomalies, isolation_forest_flags  # noqa: E402
from energy_forecast.data import load_hourly  # noqa: E402
from energy_forecast.features import sun_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/de_hourly.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--mad-factor", type=float, default=4.0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    frame = load_hourly(args.data)
    sun = sun_features(frame.index)
    elevation, clearsky = sun["sun_elevation"], sun["clearsky_ghi"]

    all_events = []
    summary_rows = []
    for target in frame.columns:
        events = detect_anomalies(
            frame[target],
            target,
            sun_elevation=elevation,
            clearsky_ghi=clearsky,
            mad_factor=args.mad_factor,
        )
        forest = isolation_forest_flags(frame[target])
        flagged_hours = set(events["timestamp_utc"]) if not events.empty else set()
        forest_hours = set(frame.index[forest])
        overlap = len(flagged_hours & forest_hours)

        summary_rows.append(
            {
                "target": target,
                "rule_flags": len(flagged_hours),
                "isolation_forest_flags": len(forest_hours),
                "agreement": overlap,
                "hours": len(frame),
            }
        )
        all_events.append(events)

        fig, ax = plt.subplots(figsize=(11, 3.6))
        ax.plot(frame.index, frame[target], color="#888888", lw=0.5, label="hourly value")
        if not events.empty:
            flagged = frame[target].reindex(pd.DatetimeIndex(events["timestamp_utc"]))
            ax.scatter(flagged.index, flagged.to_numpy(), color="crimson", s=12, zorder=3,
                       label=f"rule-based flags ({len(flagged)})")
        if forest_hours:
            values = frame[target].reindex(sorted(forest_hours))
            ax.scatter(values.index, values.to_numpy(), facecolors="none", edgecolors="#1f77b4",
                       s=26, zorder=2, label=f"IsolationForest ({len(forest_hours)})")
        ax.set_title(f"{target.capitalize()}: anomaly screening, {frame.index.min():%Y-%m} to {frame.index.max():%Y-%m}")
        ax.set_ylabel("MW")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.grid(alpha=0.2)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / f"fig_anomalies_{target}.png", dpi=140)
        plt.close(fig)

    events = pd.concat(all_events, ignore_index=True)
    events.to_csv(out_dir / "anomalies.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "anomaly_summary.csv", index=False)
    print(summary.to_string(index=False))
    print()
    print(events["rule"].value_counts().to_string() if not events.empty else "no rule flags")
    print(f"\nwrote {out_dir / 'anomalies.csv'}")


if __name__ == "__main__":
    main()
