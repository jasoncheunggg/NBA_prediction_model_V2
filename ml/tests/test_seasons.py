"""Tests for season label handling."""

from __future__ import annotations

from datetime import date

import pytest

from ml.data.utils.seasons import (
    current_season,
    format_season,
    parse_season,
    season_range,
)


def test_parse_and_format_round_trip() -> None:
    assert parse_season("2004-05") == 2004
    assert format_season(2004) == "2004-05"
    assert format_season(2099) == "2099-00"  # century rollover


@pytest.mark.parametrize("bad", ["2004", "2004-2005", "04-05", "2004-06", ""])
def test_parse_season_rejects_malformed_labels(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_season(bad)


def test_season_range_is_inclusive() -> None:
    assert season_range("2004-05", "2006-07") == ["2004-05", "2005-06", "2006-07"]
    assert season_range("2004-05", "2004-05") == ["2004-05"]


def test_season_range_rejects_reversed_bounds() -> None:
    with pytest.raises(ValueError):
        season_range("2010-11", "2009-10")


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (date(2025, 10, 21), "2025-26"),  # opening night
        (date(2026, 1, 15), "2025-26"),  # midseason, calendar year has rolled over
        (date(2026, 6, 20), "2025-26"),  # finals
        (date(2026, 7, 27), "2025-26"),  # offseason resolves to the season just ended
        (date(2026, 9, 30), "2025-26"),  # day before the next season's window opens
    ],
)
def test_current_season(today: date, expected: str) -> None:
    assert current_season(today) == expected
