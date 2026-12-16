"""Tests for the error metrics."""

from __future__ import annotations

import numpy as np
import pytest

from energy_forecast.metrics import (
    interval_coverage,
    interval_width,
    mae,
    rmse,
    skill_score,
    wape,
    winkler_score,
)


def test_mae_and_rmse_on_known_values() -> None:
    actual = np.array([0.0, 10.0, 20.0])
    predicted = np.array([0.0, 12.0, 16.0])
    assert mae(actual, predicted) == pytest.approx(2.0)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(20 / 3))


def test_wape_is_scale_free_and_handles_zeros() -> None:
    actual = np.array([0.0, 0.0, 100.0])
    predicted = np.array([0.0, 0.0, 90.0])
    assert wape(actual, predicted) == pytest.approx(0.1)
    # MAPE would be infinite here; WAPE is defined.
    assert np.isfinite(wape(actual, predicted))


def test_skill_score_sign() -> None:
    assert skill_score(50.0, 100.0) == pytest.approx(0.5)
    assert skill_score(150.0, 100.0) == pytest.approx(-0.5)


def test_interval_coverage_and_width() -> None:
    actual = np.array([1.0, 5.0, 10.0])
    lower = np.array([0.0, 0.0, 0.0])
    upper = np.array([2.0, 4.0, 20.0])
    assert interval_coverage(actual, lower, upper) == pytest.approx(2 / 3)
    assert interval_width(lower, upper) == pytest.approx(np.mean([2.0, 4.0, 20.0]))


def test_winkler_score_rewards_narrow_covered_intervals() -> None:
    actual = np.array([5.0, 5.0])
    tight = winkler_score(actual, np.array([4.0, 4.0]), np.array([6.0, 6.0]), alpha=0.2)
    wide = winkler_score(actual, np.array([0.0, 0.0]), np.array([10.0, 10.0]), alpha=0.2)
    missed = winkler_score(actual, np.array([6.0, 6.0]), np.array([7.0, 7.0]), alpha=0.2)
    assert tight < wide
    assert tight < missed
