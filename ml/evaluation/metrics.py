"""Scores for predicted distributions."""

from __future__ import annotations

import numpy as np


def pinball_loss(
    y_true: np.ndarray, quantile_preds: np.ndarray, quantiles: tuple[float, ...]
) -> float:
    """Mean pinball loss over games and the whole quantile grid.

    For each quantile q, under-prediction is charged q per point and
    over-prediction (1 - q) per point -- the proper scoring rule for quantiles,
    minimised in expectation by the true quantile. One number for comparability;
    per-quantile values are a diagnostic, not a headline.
    """
    y = y_true.reshape(-1, 1)
    q = np.asarray(quantiles).reshape(1, -1)
    diff = y - quantile_preds
    return float(np.mean(np.where(diff >= 0, q * diff, (q - 1) * diff)))


def interval_coverage(
    y_true: np.ndarray,
    quantile_preds: np.ndarray,
    quantiles: tuple[float, ...],
    lower: float,
    upper: float,
) -> float:
    """Share of held-out outcomes inside the [lower, upper] predicted interval.

    Inclusive bounds: box-stat targets are integers, and an outcome sitting exactly
    on a predicted quantile is covered by it, not outside it.
    """
    lo = quantile_preds[:, quantiles.index(lower)]
    hi = quantile_preds[:, quantiles.index(upper)]
    return float(((y_true >= lo) & (y_true <= hi)).mean())


def expected_calibration_error(prob: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    """Average |predicted - observed| over equal-width probability bins, weighted by
    bin size. 0.01 means a stated 60% happens about 59-61% of the time."""
    prob, hit = np.asarray(prob, dtype="float64"), np.asarray(hit, dtype="float64")
    index = np.clip((prob * bins).astype(int), 0, bins - 1)
    count = np.bincount(index, minlength=bins)
    gap = np.abs(
        np.bincount(index, weights=prob, minlength=bins)
        - np.bincount(index, weights=hit, minlength=bins)
    )
    return float(gap.sum() / count.sum())
