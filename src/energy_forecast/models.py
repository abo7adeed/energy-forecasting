"""LightGBM models: point forecasts, quantile forecasts, and conformal calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

# Small and deliberately boring: 300 trees is enough for ~15k hourly rows and
# keeps the whole backtest under two minutes on one CPU core.
BASE_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    deterministic=True,
    force_col_wise=True,
    verbose=-1,
)


def fit_point(features: pd.DataFrame, target: pd.Series, **overrides) -> LGBMRegressor:
    """Least-squares LightGBM: the point forecast."""
    model = LGBMRegressor(objective="l2", **{**BASE_PARAMS, **overrides})
    model.fit(features, target)
    return model


def fit_quantile(
    features: pd.DataFrame, target: pd.Series, alpha: float, **overrides
) -> LGBMRegressor:
    """Pinball-loss LightGBM for one quantile (e.g. alpha=0.1 gives the 10% line)."""
    model = LGBMRegressor(
        objective="quantile", alpha=alpha, **{**BASE_PARAMS, **overrides}
    )
    model.fit(features, target)
    return model


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal correction, finite-sample version (Vovk; Romano et al.).

    ``scores`` are non-conformity scores from a calibration window that the
    models never saw. The returned value widens both interval ends by enough
    that, on average, a fraction 1-alpha of future points fall inside.
    """
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    if n == 0:
        raise ValueError("empty calibration set")
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def cqr_scores(y: pd.Series, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Conformity score for conformalized quantile regression.

    Positive when the truth falls outside the raw quantile interval, negative
    (up to the interval half-width) when it falls inside.
    """
    actual = np.asarray(y, dtype=float)
    return np.maximum(np.asarray(lower) - actual, actual - np.asarray(upper))


def apply_cqr(
    lower: np.ndarray, upper: np.ndarray, q_hat: float, floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Widen the raw quantile interval by q_hat, then clip at a physical floor."""
    return (
        np.clip(np.asarray(lower) - q_hat, floor, None),
        np.clip(np.asarray(upper) + q_hat, floor, None),
    )
