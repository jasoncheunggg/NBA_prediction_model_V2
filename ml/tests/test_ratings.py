"""Pace and the ratings family: formula correctness and honest missingness.

The formulas are pinned against hand-computed numbers rather than re-derived in the
test, so a silent change to the possession estimate shows up as a failing constant,
not as two copies of the same bug agreeing with each other.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from ml.features.loaders import ROLLABLE_COLUMNS
from ml.features.ratings import (
    FT_POSSESSION_WEIGHT,
    RATING_COLUMNS,
    ROLLABLE_FEATURE_COLUMNS,
    add_rating_columns,
)
from ml.features.windows import rolling_means


def history(rows: int = 1, **overrides: list[float]) -> pd.DataFrame:
    """A minimal history frame carrying only the columns ratings need.

    Defaults describe a plausible game: 90 FGA, 10 OREB, 15 TOV, 25 FTA on each side
    -- a possession estimate of 90 - 10 + 15 + 0.44 * 25 = 106.0 per side.
    """
    defaults: dict[str, list[float]] = {
        "points": [110.0] * rows,
        "points_allowed": [104.0] * rows,
        "field_goals_attempted": [90.0] * rows,
        "offensive_rebounds": [10.0] * rows,
        "turnovers": [15.0] * rows,
        "free_throws_attempted": [25.0] * rows,
        "opp_field_goals_attempted": [90.0] * rows,
        "opp_offensive_rebounds": [10.0] * rows,
        "opp_turnovers": [15.0] * rows,
        "opp_free_throws_attempted": [25.0] * rows,
    }
    defaults.update(overrides)
    return pd.DataFrame(defaults)


class TestFormulas:
    def test_pace_is_the_possession_estimate(self) -> None:
        frame = add_rating_columns(history())

        # 90 - 10 + 15 + 0.44 * 25 = 106.0 on both sides, so the average is 106.0.
        assert frame["pace"].iloc[0] == pytest.approx(106.0)

    def test_possessions_average_both_sides_of_the_game(self) -> None:
        frame = add_rating_columns(
            history(
                opp_field_goals_attempted=[88.0],
                opp_offensive_rebounds=[8.0],
                opp_turnovers=[12.0],
                opp_free_throws_attempted=[20.0],
            )
        )

        # Own side 106.0; opponent 88 - 8 + 12 + 0.44 * 20 = 100.8; average 103.4.
        assert frame["pace"].iloc[0] == pytest.approx(103.4)

    def test_ratings_are_points_per_100_possessions(self) -> None:
        frame = add_rating_columns(history())

        assert frame["off_rating"].iloc[0] == pytest.approx(100.0 * 110.0 / 106.0)
        assert frame["def_rating"].iloc[0] == pytest.approx(100.0 * 104.0 / 106.0)

    def test_net_rating_is_off_minus_def(self) -> None:
        frame = add_rating_columns(history())

        assert frame["net_rating"].iloc[0] == pytest.approx(
            frame["off_rating"].iloc[0] - frame["def_rating"].iloc[0]
        )

    def test_ft_weight_is_the_standard_estimate(self) -> None:
        """0.44 is the standard constant; changing it should be a loud decision."""
        assert FT_POSSESSION_WEIGHT == 0.44


class TestMissingness:
    def test_nan_input_yields_nan_ratings_not_a_substitute(self) -> None:
        frame = add_rating_columns(history(turnovers=[math.nan]))

        for column in RATING_COLUMNS:
            assert math.isnan(frame[column].iloc[0]), column

    def test_non_positive_possessions_yield_nan_not_inf(self) -> None:
        # Only possible on corrupt data, but a division by zero would otherwise put
        # inf into a rolling mean and silently poison every window it touches.
        frame = add_rating_columns(
            history(
                field_goals_attempted=[0.0],
                offensive_rebounds=[0.0],
                turnovers=[0.0],
                free_throws_attempted=[0.0],
                opp_field_goals_attempted=[0.0],
                opp_offensive_rebounds=[0.0],
                opp_turnovers=[0.0],
                opp_free_throws_attempted=[0.0],
            )
        )

        for column in RATING_COLUMNS:
            assert math.isnan(frame[column].iloc[0]), column

    def test_empty_history_gains_the_columns_without_error(self) -> None:
        frame = add_rating_columns(history(rows=0))

        assert frame.empty
        assert set(RATING_COLUMNS) <= set(frame.columns)


class TestIntegrationWithWindows:
    def test_input_frame_is_not_mutated(self) -> None:
        frame = history()
        add_rating_columns(frame)

        assert "pace" not in frame.columns

    def test_feature_columns_extend_rollable_columns_in_order(self) -> None:
        """The feature-facing list is the raw list plus ratings, nothing dropped."""
        assert ROLLABLE_FEATURE_COLUMNS == ROLLABLE_COLUMNS + RATING_COLUMNS

    def test_ratings_roll_through_the_window_machinery(self) -> None:
        """Adding the columns is enough -- the windows need no special cases."""
        features = rolling_means(add_rating_columns(history(rows=25)), RATING_COLUMNS)

        assert features["pace_last5"] == pytest.approx(106.0)
        assert features["net_rating_season"] == pytest.approx(600.0 / 106.0)
