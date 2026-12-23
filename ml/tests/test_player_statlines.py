"""Tests for player statline projections."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.data.utils.db import session_scope  # noqa: F401  (puts backend/ on sys.path)
from ml.models.player_statlines import (
    QUANTILE_GRID,
    STATLINE_TARGETS,
    feature_columns,
    predict_statline,
)


def test_expected_minutes_is_a_feature_and_actual_minutes_is_not() -> None:
    """The rule this whole model is gated on. Actual minutes are the strongest
    predictor of most counting stats, so a statline model trained on them backtests
    beautifully and cannot be served -- nobody knows at prediction time how long a
    player will be on the floor."""
    columns = feature_columns()

    assert "expected_minutes" in columns
    assert "minutes" not in columns
    # Rolling *history* of minutes is fine -- those are prior games, not this one.
    assert "minutes_last5" in columns


def test_no_target_is_also_a_feature() -> None:
    columns = feature_columns()

    for target in STATLINE_TARGETS:
        assert target not in columns


def test_predictions_are_sorted_and_non_negative() -> None:
    """Two structural guards. Sorting because a crossed distribution is not one;
    clipping because no box score stat is negative, and an unclipped low quantile
    would otherwise imply a player can score -1 points."""

    class FakeModel:
        @staticmethod
        def predict(rows):
            # deliberately unsorted, with a negative low tail
            return np.array([[3.0, -1.0, 2.0, 0.5, 5.0, 4.0, 1.0]])

    rows = pd.DataFrame({c: [0.0] for c in feature_columns()})

    result = predict_statline(FakeModel(), rows)

    assert result.shape == (1, len(QUANTILE_GRID))
    assert (np.diff(result, axis=1) >= 0).all(), "quantiles must not cross"
    assert (result >= 0).all(), "counting stats cannot be negative"


def test_grid_matches_the_team_models() -> None:
    """Same grid at both grains, so `prob_exceeds` behaves identically and a caller
    never has to know which produced a distribution."""
    from ml.models.quantiles import QUANTILE_GRID as TEAM_GRID

    assert QUANTILE_GRID == TEAM_GRID
