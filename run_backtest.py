"""Run the rolling-origin backtest and write metrics, predictions and figures.

    python run_backtest.py                 # full run, ~2-4 minutes
    python run_backtest.py --targets solar # one target while iterating
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from energy_forecast import baselines, metrics, models  # noqa: E402
from energy_forecast.backtest import fold_masks, rolling_origin_folds  # noqa: E402
from energy_forecast.data import load_hourly  # noqa: E402
from energy_forecast.features import build_design_matrix  # noqa: E402

HORIZONS = (1, 6, 24)
PRIMARY_HORIZON = 24
ALPHA = 0.2  # 80% prediction intervals
NAIVE_LABELS = {"naive_24h": "same hour yesterday", "naive_168h": "same hour last week"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/de_hourly.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--targets", nargs="+", default=["solar", "wind", "load"])
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--test-days", type=int, default=28)
    parser.add_argument("--calib-days", type=int, default=14)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    return parser.parse_args()


def evaluate(
    frame: pd.DataFrame, targets: list[str], horizons: list[int], args
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Backtest every target and horizon; return (fold metrics, interval metrics, predictions)."""
    fold_rows: list[dict] = []
    interval_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []

    for target in targets:
        y = frame[target]
        designs = build_design_matrix(y, horizons=horizons)

        for horizon in horizons:
            features, values, target_time = designs[horizon]
            usable = features.notna().all(axis=1)
            features, values, target_time = features[usable], values[usable], target_time[usable]

            folds = rolling_origin_folds(
                frame.index, n_folds=args.folds, test_days=args.test_days,
                calib_days=args.calib_days,
            )
            for fold in folds:
                masks = fold_masks(target_time, fold)
                train_x, train_y = features[masks["train"]], values[masks["train"]]
                test_x, test_y = features[masks["test"]], values[masks["test"]]
                calib_x, calib_y = features[masks["calib"]], values[masks["calib"]]
                test_time = target_time[masks["test"]]

                model = models.fit_point(train_x, train_y)
                point = model.predict(test_x)

                row = {
                    "target": target,
                    "horizon_h": horizon,
                    "fold": fold.number,
                    "test_start": fold.test_start,
                    "test_end": fold.test_end,
                    "n_test": len(test_y),
                    "mae_model": metrics.mae(test_y, point),
                    "rmse_model": metrics.rmse(test_y, point),
                    "wape_model": metrics.wape(test_y, point),
                }

                naive_predictions = {
                    "naive_24h": baselines.naive_24h(y, test_time).to_numpy(),
                    "naive_168h": baselines.naive_168h(y, test_time).to_numpy(),
                }
                for name, prediction in naive_predictions.items():
                    row[f"mae_{name}"] = metrics.mae(test_y, prediction)
                    row[f"skill_vs_{name}"] = metrics.skill_score(
                        row["mae_model"], row[f"mae_{name}"]
                    )

                climatology = baselines.hour_of_week_climatology(
                    train_y, target_time[masks["train"]], test_time
                ).to_numpy()
                row["mae_climatology"] = metrics.mae(test_y, climatology)
                row["skill_vs_climatology"] = metrics.skill_score(
                    row["mae_model"], row["mae_climatology"]
                )

                if horizon == PRIMARY_HORIZON:
                    lower_model = models.fit_quantile(train_x, train_y, args.alpha / 2)
                    upper_model = models.fit_quantile(train_x, train_y, 1 - args.alpha / 2)
                    raw_lower = lower_model.predict(test_x)
                    raw_upper = upper_model.predict(test_x)
                    calib_lower = lower_model.predict(calib_x)
                    calib_upper = upper_model.predict(calib_x)

                    q_hat = models.conformal_quantile(
                        models.cqr_scores(calib_y, calib_lower, calib_upper), args.alpha
                    )
                    cqr_lower, cqr_upper = models.apply_cqr(raw_lower, raw_upper, q_hat)

                    interval_rows.append(
                        {
                            "target": target,
                            "fold": fold.number,
                            "q_hat": q_hat,
                            "coverage_raw": metrics.interval_coverage(test_y, raw_lower, raw_upper),
                            "coverage_cqr": metrics.interval_coverage(test_y, cqr_lower, cqr_upper),
                            "width_raw": metrics.interval_width(raw_lower, raw_upper),
                            "width_cqr": metrics.interval_width(cqr_lower, cqr_upper),
                            "winkler_raw": metrics.winkler_score(
                                test_y, raw_lower, raw_upper, args.alpha
                            ),
                            "winkler_cqr": metrics.winkler_score(
                                test_y, cqr_lower, cqr_upper, args.alpha
                            ),
                            "mae_point": row["mae_model"],
                        }
                    )

                    prediction_frames.append(
                        pd.DataFrame(
                            {
                                "target": target,
                                "fold": fold.number,
                                "target_time": test_time.to_numpy(),
                                "actual": test_y.to_numpy(),
                                "point": point,
                                "lower_raw": raw_lower,
                                "upper_raw": raw_upper,
                                "lower_cqr": cqr_lower,
                                "upper_cqr": cqr_upper,
                                "naive_24h": naive_predictions["naive_24h"],
                                "naive_168h": naive_predictions["naive_168h"],
                            }
                        )
                    )

                fold_rows.append(row)
                print(
                    f"{target:6s} h={horizon:2d} fold {fold.number} "
                    f"MAE {row['mae_model']:8.1f}  "
                    f"naive24 {row['mae_naive_24h']:8.1f}  "
                    f"skill {row['skill_vs_naive_24h']:+.1%}",
                    flush=True,
                )

    predictions = (
        pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    )
    return pd.DataFrame(fold_rows), pd.DataFrame(interval_rows), predictions


def summarise(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of the per-fold metrics, per target and horizon."""
    grouped = fold_metrics.groupby(["target", "horizon_h"])
    summary = grouped.agg(
        n_folds=("fold", "count"),
        n_test=("n_test", "sum"),
        mae_model=("mae_model", "mean"),
        mae_model_std=("mae_model", "std"),
        rmse_model=("rmse_model", "mean"),
        wape_model=("wape_model", "mean"),
        mae_naive_24h=("mae_naive_24h", "mean"),
        mae_naive_168h=("mae_naive_168h", "mean"),
        mae_climatology=("mae_climatology", "mean"),
        skill_vs_naive_24h=("skill_vs_naive_24h", "mean"),
        skill_vs_naive_168h=("skill_vs_naive_168h", "mean"),
        skill_vs_climatology=("skill_vs_climatology", "mean"),
    ).reset_index()
    return summary


def plot_forecast_example(predictions: pd.DataFrame, out_dir: Path) -> None:
    """One recent test window per target: actual, point forecast, 80% band."""
    for target in predictions["target"].unique():
        subset = predictions[predictions["target"] == target]
        last_fold = subset["fold"].max()
        window = subset[subset["fold"] == last_fold].copy()
        window["target_time"] = pd.to_datetime(window["target_time"], utc=True)
        window = window.sort_values("target_time").tail(24 * 14)

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(window["target_time"], window["actual"], color="black", lw=1.4, label="actual")
        ax.plot(window["target_time"], window["point"], color="#1f77b4", lw=1.2,
                label="LightGBM point forecast (24 h ahead)")
        ax.fill_between(window["target_time"], window["lower_cqr"], window["upper_cqr"],
                        color="#1f77b4", alpha=0.2, label="80% interval (conformalized quantiles)")
        ax.set_title(f"{target.capitalize()}: day-ahead forecast, last backtest window")
        ax.set_ylabel("MW")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_forecast_{target}.png", dpi=140)
        plt.close(fig)


def plot_mae_comparison(summary: pd.DataFrame, out_dir: Path) -> None:
    day_ahead = summary[summary["horizon_h"] == PRIMARY_HORIZON]
    targets = list(day_ahead["target"])
    series = {
        "LightGBM": day_ahead["mae_model"].to_numpy(),
        "same hour yesterday": day_ahead["mae_naive_24h"].to_numpy(),
        "same hour last week": day_ahead["mae_naive_168h"].to_numpy(),
        "weekday-hour average": day_ahead["mae_climatology"].to_numpy(),
    }
    x = np.arange(len(targets))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4))
    for position, (label, values) in enumerate(series.items()):
        ax.bar(x + (position - 1.5) * width, values, width, label=label)
    ax.set_xticks(x, [t.capitalize() for t in targets])
    ax.set_ylabel("MAE, day-ahead (MW)")
    ax.set_title("Day-ahead MAE: model vs naive baselines (mean over folds)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_mae_comparison.png", dpi=140)
    plt.close(fig)


def plot_horizon_sweep(summary: pd.DataFrame, out_dir: Path) -> None:
    targets = list(summary["target"].unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 3.8), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, target in zip(axes, targets):
        subset = summary[summary["target"] == target].sort_values("horizon_h")
        ax.plot(subset["horizon_h"], subset["mae_model"], marker="o", label="LightGBM")
        ax.plot(subset["horizon_h"], subset["mae_naive_24h"], marker="s", ls="--",
                label="same hour yesterday")
        ax.plot(subset["horizon_h"], subset["mae_naive_168h"], marker="^", ls=":",
                label="same hour last week")
        ax.set_title(target.capitalize())
        ax.set_xlabel("horizon (hours)")
        ax.set_xticks(list(subset["horizon_h"]))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("MAE (MW)")
    axes[-1].legend(fontsize=7, frameon=False)
    fig.suptitle("Error against forecast horizon", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_horizon_sweep.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_intervals(intervals: pd.DataFrame, alpha: float, out_dir: Path) -> None:
    summary = intervals.groupby("target").agg(
        coverage_raw=("coverage_raw", "mean"),
        coverage_cqr=("coverage_cqr", "mean"),
        width_raw=("width_raw", "mean"),
        width_cqr=("width_cqr", "mean"),
    ).reset_index()
    targets = list(summary["target"])
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(x - 0.2, summary["coverage_raw"], 0.4, label="raw quantile interval")
    ax.bar(x + 0.2, summary["coverage_cqr"], 0.4, label="conformalized (CQR)")
    ax.axhline(1 - alpha, color="black", ls="--", lw=1, label=f"target {1 - alpha:.0%}")
    ax.set_xticks(x, [t.capitalize() for t in targets])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("empirical coverage")
    ax.set_title("80% interval coverage on held-out folds")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_interval_coverage.png", dpi=140)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    frame = load_hourly(args.data)
    print(f"data: {len(frame)} hours, {frame.index.min():%Y-%m-%d} .. {frame.index.max():%Y-%m-%d}")

    fold_metrics, intervals, predictions = evaluate(frame, args.targets, args.horizons, args)
    summary = summarise(fold_metrics)

    fold_metrics.to_csv(out_dir / "metrics_by_fold.csv", index=False)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    if not intervals.empty:
        intervals.to_csv(out_dir / "intervals_by_fold.csv", index=False)
        intervals.groupby("target").mean(numeric_only=True).reset_index().to_csv(
            out_dir / "intervals_summary.csv", index=False
        )
    if not predictions.empty:
        predictions.to_csv(out_dir / "predictions_h24.csv", index=False)

    figures = out_dir / "figures"
    plot_mae_comparison(summary, figures)
    plot_horizon_sweep(summary, figures)
    if not predictions.empty:
        plot_forecast_example(predictions, figures)
    if not intervals.empty:
        plot_intervals(intervals, args.alpha, figures)

    display = summary[[
        "target", "horizon_h", "mae_model", "mae_naive_24h", "mae_naive_168h",
        "mae_climatology", "skill_vs_naive_24h", "skill_vs_naive_168h", "skill_vs_climatology",
    ]].copy()
    for column in display.columns[display.columns.str.startswith(("mae_", "skill_"))]:
        display[column] = display[column].round(3)
    print()
    print(display.to_string(index=False))
    if not intervals.empty:
        print()
        print(intervals.groupby("target").agg(
            coverage_raw=("coverage_raw", "mean"),
            coverage_cqr=("coverage_cqr", "mean"),
            width_raw=("width_raw", "mean"),
            width_cqr=("width_cqr", "mean"),
            winkler_raw=("winkler_raw", "mean"),
            winkler_cqr=("winkler_cqr", "mean"),
        ).round(3).to_string())
    print(f"\nwrote metrics and figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
