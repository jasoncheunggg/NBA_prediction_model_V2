"""Turning predicted quantiles into P(stat > line).

Salvaged from the old project's team models; only the parts that do not depend on them.
A point estimate cannot answer "what is the chance he goes over 24.5", so each stat is
predicted as a grid of quantiles and the line is read off the implied CDF.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

#: Fitted quantiles, strictly increasing. q10-q90 is the range the page shows.
QUANTILE_GRID: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def predict_quantiles(
    model: Any, x: pd.DataFrame, deltas: tuple[float, ...] | None = None
) -> np.ndarray:
    """Predicted quantiles, one row per game, recalibrated and non-crossing.

    `deltas` are the artifact's per-level conformal shifts (see
    `conformal_deltas`); pass `artifact.get("quantile_deltas")` so served
    predictions carry the recalibration they were validated with. None means no
    adjustment -- pre-Week-8 artifacts and unit tests.

    The row-wise sort is a structural guard, not a correction of expected
    behaviour: MultiQuantile rarely crosses and the deltas shift whole columns,
    but "rarely" is not "never", and every consumer of these values
    (interpolation, coverage) silently misbehaves on a crossed pair.
    """
    predictions = np.asarray(model.predict(x), dtype="float64")
    if predictions.ndim == 1:  # single-row input
        predictions = predictions.reshape(1, -1)
    if deltas is not None:
        predictions = predictions + np.asarray(deltas, dtype="float64")
    return np.sort(predictions, axis=1)


def prob_exceeds(
    quantile_values: np.ndarray,
    threshold: float,
    *,
    quantiles: tuple[float, ...] = QUANTILE_GRID,
) -> np.ndarray:
    """P(stat > threshold) from a row (or rows) of predicted quantiles.

    Treats the predictions as points on the CDF -- CDF(value at q) = q -- and
    interpolates piecewise-linearly between them. Outside the outermost quantiles the
    CDF is extended with the adjacent segment's slope and clipped to [0, 1]: an
    honest smooth approximation, not tail knowledge. For count stats this treats the
    distribution as continuous; asking about half-point thresholds (the sportsbook
    convention, e.g. 12.5) sidesteps the "exceeds vs equals" ambiguity entirely.

    Args:
        quantile_values: shape (n_quantiles,) or (n_games, n_quantiles), sorted
            ascending within each row (predict_quantiles guarantees this).
        threshold: the line to exceed.
        quantiles: the grid the values correspond to.

    Returns an array of shape (n_games,) with P(stat > threshold) per game.
    """
    values = np.atleast_2d(np.asarray(quantile_values, dtype="float64"))
    grid = np.asarray(quantiles, dtype="float64")
    if values.shape[1] != len(grid):
        raise ValueError(
            f"got {values.shape[1]} quantile values per row for a "
            f"{len(grid)}-point grid"
        )

    cdf = np.empty(len(values))
    for i, row in enumerate(values):
        if threshold <= row[0]:
            slope = _segment_slope(row[0], row[1], grid[0], grid[1])
            cdf[i] = grid[0] - (row[0] - threshold) * slope
        elif threshold >= row[-1]:
            slope = _segment_slope(row[-2], row[-1], grid[-2], grid[-1])
            cdf[i] = grid[-1] + (threshold - row[-1]) * slope
        else:
            cdf[i] = np.interp(threshold, row, grid)
    return 1.0 - np.clip(cdf, 0.0, 1.0)


def line_chances(quantile_values: np.ndarray, line: float) -> tuple[float, float, float]:
    """(over, under, push) for one player. Stats are whole numbers, so a whole-number line
    can land exactly: 20 is over 19.5 and under 20.5. Ignoring that overstates the over."""
    if line % 1:
        over = float(prob_exceeds(quantile_values, line)[0])
        return over, 1 - over, 0.0
    over = float(prob_exceeds(quantile_values, line + 0.5)[0])
    under = 1 - float(prob_exceeds(quantile_values, line - 0.5)[0]) if line > 0 else 0.0
    return over, under, 1 - over - under


def _segment_slope(x0: float, x1: float, q0: float, q1: float) -> float:
    """CDF slope of the segment (x0, q0) -> (x1, q1); zero when degenerate.

    A zero-width segment (tied quantiles) has no usable slope; returning zero makes
    the tail extension flat there, which under-claims rather than fabricates.
    """
    width = x1 - x0
    return (q1 - q0) / width if width > 0 else 0.0
