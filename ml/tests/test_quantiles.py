"""Week 7 quantile machinery: pure-function tests, no database.

What these protect:

  - `prob_exceeds` is the bridge from a quantile grid to the product's one promise
    (P(stat > any threshold)); its interpolation, tail handling and monotonicity are
    checked against hand-computed values.
  - `predict_quantiles` guarantees non-crossing rows -- every consumer silently
    misbehaves on a crossed pair, so the guard is load-bearing, not cosmetic.
  - `pinball_loss` / `interval_coverage` are the Week 7 evaluation metrics; a wrong
    metric quietly rewards the wrong model for the rest of the project.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.evaluation.metrics import interval_coverage, pinball_loss
from ml.models.quantiles import (
    QUANTILE_GRID,
    predict_quantiles,
    line_chances,
    prob_exceeds,
)

#: A hand-readable sorted quantile row for the default 7-point grid.
ROW = np.array([100.0, 104.0, 110.0, 118.0, 126.0, 132.0, 136.0])


class TestProbExceeds:
    def test_at_grid_points_cdf_equals_quantile_level(self) -> None:
        # CDF(value at q50) = 0.5, so P(exceeds) = 0.5; same logic at every anchor.
        for value, level in zip(ROW, QUANTILE_GRID):
            assert prob_exceeds(ROW, float(value)) == pytest.approx(1.0 - level)

    def test_interpolates_between_grid_points(self) -> None:
        # 114 is halfway between q25=110 and q50=118 -> CDF 0.375.
        assert prob_exceeds(ROW, 114.0) == pytest.approx(1.0 - 0.375)

    def test_tails_extrapolate_then_clip(self) -> None:
        # Far below every quantile: probability of exceeding approaches 1.
        assert prob_exceeds(ROW, 0.0) == pytest.approx(1.0)
        # Far above: approaches 0.
        assert prob_exceeds(ROW, 500.0) == pytest.approx(0.0)
        # Just past q95: linear in the last segment's slope, so strictly inside
        # (0, 0.05) rather than jumping straight to 0.
        just_past = prob_exceeds(ROW, 137.0)[0]
        assert 0.0 < just_past < 0.05

    def test_monotone_decreasing_in_threshold(self) -> None:
        thresholds = np.linspace(90.0, 145.0, 100)
        probs = [prob_exceeds(ROW, t)[0] for t in thresholds]
        assert all(a >= b for a, b in zip(probs, probs[1:]))

    def test_tied_quantiles_do_not_divide_by_zero(self) -> None:
        # Discrete stats produce ties; a tie at the tail must not blow up.
        tied = np.array([10.0, 10.0, 12.0, 12.0, 14.0, 15.0, 15.0])
        assert prob_exceeds(tied, 9.0) == pytest.approx(1.0 - QUANTILE_GRID[0])
        assert prob_exceeds(tied, 16.0) == pytest.approx(1.0 - QUANTILE_GRID[-1])

    def test_vectorised_over_games(self) -> None:
        two = np.vstack([ROW, ROW + 10.0])
        probs = prob_exceeds(two, 118.0)
        assert probs.shape == (2,)
        assert probs[0] == pytest.approx(0.5)
        assert probs[1] > probs[0]  # same threshold, higher distribution

    def test_wrong_width_raises(self) -> None:
        with pytest.raises(ValueError, match="quantile values"):
            prob_exceeds(ROW[:5], 100.0)


class TestPredictQuantiles:
    class _CrossedModel:
        """A stand-in whose raw output crosses; only predict() is consumed."""

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return np.array([[5.0, 3.0, 4.0, 8.0, 7.0, 9.0, 10.0]] * len(x))

    def test_rows_come_back_sorted(self) -> None:
        frame = pd.DataFrame({"a": [1.0, 2.0]})
        out = predict_quantiles(self._CrossedModel(), frame)
        assert out.shape == (2, 7)
        assert (np.diff(out, axis=1) >= 0).all()

    def test_single_row_input_keeps_two_dimensions(self) -> None:
        class _FlatModel:
            def predict(self, x: pd.DataFrame) -> np.ndarray:
                return np.array([3.0, 1.0, 2.0, 4.0, 5.0, 6.0, 7.0])

        out = predict_quantiles(_FlatModel(), pd.DataFrame({"a": [1.0]}))
        assert out.shape == (1, 7)
        assert (np.diff(out, axis=1) >= 0).all()

    def test_deltas_shift_each_level_then_sort_guards(self) -> None:
        class _SortedModel:
            def predict(self, x: pd.DataFrame) -> np.ndarray:
                return np.tile(np.arange(7, dtype="float64"), (len(x), 1))

        frame = pd.DataFrame({"a": [1.0]})
        deltas = (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0)
        out = predict_quantiles(_SortedModel(), frame, deltas)
        np.testing.assert_allclose(out[0], [-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0])
        # A delta large enough to cross a neighbour is repaired by the sort.
        crossing = (5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        out = predict_quantiles(_SortedModel(), frame, crossing)
        assert (np.diff(out, axis=1) >= 0).all()


class TestMetrics:
    def test_pinball_hand_example(self) -> None:
        # One game, y=10. q=0.25 predicting 12 over-predicts by 2 -> (1-0.25)*2;
        # q=0.75 predicting 8 under-predicts by 2 -> 0.75*2. Mean over the two.
        loss = pinball_loss(
            np.array([10.0]), np.array([[12.0, 8.0]]), (0.25, 0.75)
        )
        assert loss == pytest.approx((0.75 * 2 + 0.75 * 2) / 2)

    def test_pinball_prefers_true_quantiles(self) -> None:
        # Against ~N(0,1) outcomes, the true quantiles score better than a
        # deliberately narrowed distribution.
        rng = np.random.default_rng(7)
        y = rng.normal(0, 1, 4000)
        from scipy.stats import norm

        true_q = np.array([norm.ppf(q) for q in QUANTILE_GRID])
        narrow_q = true_q * 0.5
        grid = tuple(QUANTILE_GRID)
        assert pinball_loss(y, np.tile(true_q, (len(y), 1)), grid) < pinball_loss(
            y, np.tile(narrow_q, (len(y), 1)), grid
        )

    def test_coverage_hand_example(self) -> None:
        preds = np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0], [0.0, 10.0]])
        y = np.array([5.0, 10.0, 11.0, -1.0])  # inside, boundary, above, below
        cov = interval_coverage(y, preds, (0.25, 0.75), 0.25, 0.75)
        assert cov == pytest.approx(0.5)  # 5 inside, 10 on the boundary count


def test_whole_number_lines_leave_room_for_an_exact_hit() -> None:
    over, under, push = line_chances(ROW, 118.0)
    assert push > 0 and over + under + push == pytest.approx(1)
    assert over == pytest.approx(prob_exceeds(ROW, 118.5)[0])
    assert line_chances(ROW, 118.5)[2] == 0
