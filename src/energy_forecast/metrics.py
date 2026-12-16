"""Forecast error metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error: sum|error| / sum(actual).

    Used instead of MAPE because solar is zero all night: MAPE divides by zero
    and explodes on small morning values.
    """
    actual = np.asarray(y_true, dtype=float)
    return float(np.sum(np.abs(actual - np.asarray(y_pred))) / np.sum(actual))


def skill_score(model_error: float, baseline_error: float) -> float:
    """1 - model/baseline. Positive means the model beats the baseline."""
    return float(1.0 - model_error / baseline_error)


def summarise(y_true, y_pred, name: str = "model") -> dict[str, float]:
    return {
        "model": name,
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "wape": wape(y_true, y_pred),
    }


def interval_coverage(y_true, lower, upper) -> float:
    actual = np.asarray(y_true)
    return float(np.mean((actual >= np.asarray(lower)) & (actual <= np.asarray(upper))))


def interval_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def winkler_score(y_true, lower, upper, alpha: float) -> float:
    """Mean interval score (Gneiting & Raftery): width plus a penalty for misses.

    Lower is better. Penalises wide intervals and missed coverage in one number,
    which is why it is used to compare interval methods instead of width alone.
    """
    actual = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    width = upper - lower
    penalty_low = (2.0 / alpha) * np.clip(lower - actual, 0, None)
    penalty_high = (2.0 / alpha) * np.clip(actual - upper, 0, None)
    return float(np.mean(width + penalty_low + penalty_high))


def fold_metrics_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
