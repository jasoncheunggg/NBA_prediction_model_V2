"""Parallel rolling windows: shape, missingness, and train/serve agreement.

The last test in this file is the important one. `rolling_means` runs per game at
inference time and `rolling_means_frame` runs vectorised over a whole team-season when
building the training matrix. Two implementations of the same idea is exactly the setup
that produces train/serve skew, so they are checked against each other directly.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from ml.features.windows import (
    ROLLING_WINDOWS,
    feature_names,
    rolling_means,
    rolling_means_frame,
    rolling_means_frame_inclusive,
    window_suffixes,
)

COLUMNS = ("points", "points_allowed")


def history(points: list[float]) -> pd.DataFrame:
    """A prior-games frame, oldest first."""
    return pd.DataFrame(
        {
            "points": points,
            "points_allowed": [100.0] * len(points),
        }
    )


def test_every_column_is_emitted_at_every_horizon() -> None:
    features = rolling_means(history([100.0] * 25), COLUMNS)

    assert set(features) == set(feature_names(COLUMNS))
    assert len(features) == len(COLUMNS) * (len(ROLLING_WINDOWS) + 1)


def test_window_suffixes_cover_fixed_windows_plus_season() -> None:
    assert window_suffixes() == ("last5", "last10", "last20", "season")


def test_windows_average_only_their_own_tail() -> None:
    # 20 games at 100, then 5 at 120: last5 sees only the recent ones, wider windows
    # blend, season-to-date is the full run.
    features = rolling_means(history([100.0] * 20 + [120.0] * 5), COLUMNS)

    assert features["points_last5"] == 120.0
    assert features["points_last10"] == 110.0
    assert features["points_last20"] == 105.0
    assert features["points_season"] == pytest.approx(104.0)


class TestMissingness:
    """Short history yields NaN, never a stand-in value."""

    def test_short_history_leaves_wider_windows_missing(self) -> None:
        features = rolling_means(history([110.0] * 7), COLUMNS)

        assert features["points_last5"] == 110.0
        assert math.isnan(features["points_last10"])
        assert math.isnan(features["points_last20"])

    def test_season_to_date_is_defined_from_the_first_game(self) -> None:
        """The one horizon that carries signal in October."""
        features = rolling_means(history([110.0]), COLUMNS)

        assert features["points_season"] == 110.0
        assert math.isnan(features["points_last5"])

    def test_empty_history_is_all_nan_rather_than_an_error(self) -> None:
        features = rolling_means(history([]), COLUMNS)

        assert all(math.isnan(value) for value in features.values())

    def test_exactly_enough_games_fills_the_window(self) -> None:
        """Boundary: N games is enough for lastN, N-1 is not."""
        assert rolling_means(history([110.0] * 5), COLUMNS)["points_last5"] == 110.0
        assert math.isnan(rolling_means(history([110.0] * 4), COLUMNS)["points_last5"])

    def test_partial_windows_can_be_opted_into(self) -> None:
        features = rolling_means(
            history([110.0] * 3), COLUMNS, require_full_window=False
        )

        assert features["points_last5"] == 110.0

    def test_absent_column_is_nan_not_a_key_error(self) -> None:
        features = rolling_means(history([110.0] * 25), ("pace",))

        assert all(math.isnan(value) for value in features.values())


class TestBulkPathMatchesPerGamePath:
    def test_frame_row_matches_scalar_call_on_the_prefix(self) -> None:
        """Row i of the vectorised output must equal a scalar call on rows 0..i-1.

        This is the property that keeps training and inference honest: if the bulk
        builder ever saw one more game than the per-game path, this diverges.
        """
        points = [98.0, 112.0, 104.0, 121.0, 99.0, 108.0, 115.0, 102.0, 130.0, 95.0]
        frame = history(points)
        bulk = rolling_means_frame(frame, COLUMNS)

        for i in range(len(frame)):
            scalar = rolling_means(frame.iloc[:i], COLUMNS)
            for name, value in scalar.items():
                bulk_value = bulk.iloc[i][name]
                if math.isnan(value):
                    assert math.isnan(bulk_value), f"{name} at row {i}"
                else:
                    assert bulk_value == pytest.approx(value), f"{name} at row {i}"

    def test_first_row_uses_no_history(self) -> None:
        """The shift is what guarantees a game never sees itself."""
        bulk = rolling_means_frame(history([100.0] * 25), COLUMNS)

        assert math.isnan(bulk.iloc[0]["points_season"])


def test_inclusive_and_shifted_windows_differ_by_exactly_one_row() -> None:
    """The two window functions must stay in step: the shifted form answers "before
    game i" for a training matrix, the inclusive form answers "as of a date" for the
    availability features, and they are the same definition one row apart. If they
    drift, those two consumers silently disagree about what "last 5 games" means."""
    history = pd.DataFrame(
        {"minutes": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]}
    )

    shifted = rolling_means_frame(history, ["minutes"], require_full_window=False)
    inclusive = rolling_means_frame_inclusive(
        history, ["minutes"], require_full_window=False
    )

    # Row i of `shifted` covers rows 0..i-1; row i-1 of `inclusive` covers the same.
    pd.testing.assert_frame_equal(
        shifted.iloc[1:].reset_index(drop=True),
        inclusive.iloc[:-1].reset_index(drop=True),
    )
