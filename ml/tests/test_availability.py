"""Tests for the availability candidate pool."""

from __future__ import annotations

import pandas as pd
import pytest

from ml.data.utils.db import session_scope  # noqa: F401  (puts backend/ on sys.path)
from ml.features.availability import ROSTER_LOOKBACK_DAYS, unavailable_rate


def test_lookback_is_generous_not_tight() -> None:
    """An extra candidate costs one row the model learns to score low; a missing
    candidate costs a training example that never exists. The asymmetry argues for a
    wide window."""
    assert ROSTER_LOOKBACK_DAYS >= 14


def test_unavailable_rate_reports_pool_shape() -> None:
    pool = pd.DataFrame(
        {
            "game_id": ["1", "1", "1", "2"],
            "team_id": [10, 10, 20, 10],
            "player_id": [1, 2, 3, 1],
            "played": [1.0, 0.0, 1.0, 1.0],
            "minutes": [30.0, 0.0, 12.0, 25.0],
        }
    )

    stats = unavailable_rate(pool)

    assert stats["rows"] == 4
    assert stats["played_rate"] == 0.75
    # three distinct (game, team) pairs
    assert stats["rows_per_team_game"] == pytest.approx(4 / 3)


def test_unavailable_rate_handles_an_empty_pool() -> None:
    stats = unavailable_rate(pd.DataFrame())

    assert stats["rows"] == 0
    assert stats["played_rate"] != stats["played_rate"]  # NaN


def test_no_outcome_column_is_a_feature() -> None:
    """The rule this model exists to respect. `minutes` and `played` are its targets;
    if either appeared in FEATURE_COLUMNS the model would be predicting its own input,
    and the statline models that consume its output in Week 12 would inherit the
    leak."""
    from ml.models.availability import (
        AVAILABILITY_TARGET,
        FEATURE_COLUMNS,
        MINUTES_TARGET,
    )

    assert AVAILABILITY_TARGET not in FEATURE_COLUMNS
    assert MINUTES_TARGET not in FEATURE_COLUMNS


def test_expected_minutes_is_the_product_of_both_models() -> None:
    """Expected minutes must be P(play) x E[min | play], not a third fitted model.
    Keeping it arithmetic means the three numbers a caller sees cannot contradict each
    other -- the same argument score.py makes for derived scores."""
    import numpy as np

    from ml.models import availability as module

    class FakeClassifier:
        @staticmethod
        def predict_proba(rows):
            return np.column_stack([1 - np.array([0.25, 0.5]), np.array([0.25, 0.5])])

    class FakeRegressor:
        @staticmethod
        def predict(rows):
            return np.array([40.0, -5.0])  # second value tests the clip

    models = module.AvailabilityModels(
        availability=FakeClassifier(),
        minutes=FakeRegressor(),
        feature_columns=("status_rank",),
        train_through_season="2023-24",
        n_train_rows=0,
    )
    rows = pd.DataFrame({"status_rank": [2.5, 0.0]})

    assert module.predict_minutes_if_playing(models, rows).tolist() == [40.0, 0.0]
    assert module.expected_minutes(models, rows).tolist() == [10.0, 0.0]


def test_availability_seasons_match_the_coverage_floor() -> None:
    """This model is bounded by data, not preference: injury reports and starter flags
    both begin in 2019-20, so nothing earlier can carry its features."""
    from ml.models.availability import availability_seasons

    assert availability_seasons()[0] == "2019-20"
