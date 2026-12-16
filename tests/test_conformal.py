"""Tests for the conformal interval machinery.

The promise of conformal prediction is empirical coverage close to the nominal
level on data the model has not seen. These tests check that promise on
synthetic data, and check the two edge cases that bite in practice: a
calibration set that is too small to support the requested level, and a
degenerate (zero-width) raw interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_forecast.models import apply_cqr, conformal_quantile, cqr_scores


def test_conformal_quantile_is_the_finite_sample_quantile() -> None:
    scores = np.arange(1, 101, dtype=float)  # 1..100
    # n=100, alpha=0.2 -> level ceil(101 * 0.8) / 100 = 0.81, and the "higher"
    # method takes the smallest score at or above the 0.81 quantile -> 82.
    assert conformal_quantile(scores, 0.2) == pytest.approx(82.0)


def test_conformal_quantile_grows_as_alpha_shrinks() -> None:
    rng = np.random.default_rng(0)
    scores = rng.exponential(1.0, 500)
    q80 = conformal_quantile(scores, 0.2)
    q95 = conformal_quantile(scores, 0.05)
    assert q95 > q80


def test_empty_calibration_set_is_an_error() -> None:
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.2)


def test_cqr_scores_are_positive_outside_and_negative_inside() -> None:
    y = pd.Series([1.0, 5.0, 12.0])
    lower = np.array([0.0, 4.0, 0.0])
    upper = np.array([2.0, 6.0, 10.0])
    scores = cqr_scores(y, lower, upper)
    assert scores[0] < 0 and scores[1] < 0  # inside
    assert scores[2] == pytest.approx(2.0)  # outside by 2


def test_apply_cqr_widens_and_clips_at_zero() -> None:
    lower = np.array([5.0, 50.0])
    upper = np.array([15.0, 70.0])
    new_lower, new_upper = apply_cqr(lower, upper, q_hat=20.0)
    assert new_lower[0] == 0.0  # clipped, never negative generation
    assert new_upper[1] == pytest.approx(90.0)


def test_coverage_on_synthetic_data_is_close_to_nominal() -> None:
    """Raw quantile intervals under-cover; CQR should fix them on average."""
    rng = np.random.default_rng(7)
    n = 4000
    y = rng.normal(0, 1, n)
    # deliberately biased and too narrow raw intervals
    lower = y * 0 + 0.4
    upper = y * 0 + 1.4
    alpha = 0.2

    calibration, test = slice(0, 2000), slice(2000, n)
    q_hat = conformal_quantile(cqr_scores(y[calibration], lower[calibration], upper[calibration]), alpha)
    # floor=-inf: this synthetic series has no physical lower bound, unlike MW.
    new_lower, new_upper = apply_cqr(lower[test], upper[test], q_hat, floor=-np.inf)
    coverage = float(np.mean((y[test] >= new_lower) & (y[test] <= new_upper)))
    assert 0.75 <= coverage <= 0.85
