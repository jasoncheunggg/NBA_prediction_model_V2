"""Tests for validation helpers.

The season-completion rule matters more than it looks: while it was "is this the
newest season we hold", the 2025-26 season stayed permanently exempt from the strict
row-count check even after its Finals ended, which hid a five-game shortfall behind
a warning.
"""

from __future__ import annotations

from datetime import date

import pytest

from ml.data.validate import expected_regular_season_games, is_season_complete


@pytest.mark.parametrize(
    ("season", "expected"),
    [
        ("2004-05", 1230),
        ("2023-24", 1230),
        ("2011-12", 990),  # lockout
        ("2019-20", 1059),  # COVID shutdown + bubble
        ("2020-21", 1080),  # COVID, 72-game schedule
    ],
)
def test_expected_regular_season_games(season: str, expected: int) -> None:
    assert expected_regular_season_games(season) == expected


@pytest.mark.parametrize(
    ("season", "today", "complete"),
    [
        ("2025-26", date(2026, 1, 15), False),  # midseason
        ("2025-26", date(2026, 6, 1), False),  # finals under way
        ("2025-26", date(2026, 6, 30), True),  # finals over
        ("2025-26", date(2026, 7, 27), True),  # the case that was being masked
        ("2024-25", date(2026, 7, 27), True),  # a prior season is always complete
        ("2026-27", date(2026, 7, 27), False),  # hasn't started
    ],
)
def test_is_season_complete(season: str, today: date, complete: bool) -> None:
    assert is_season_complete(season, today) is complete
