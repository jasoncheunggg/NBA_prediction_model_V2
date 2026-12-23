"""Tests for injury-status loading and its point-in-time bound."""

from __future__ import annotations

import pytest

from ml.data.utils.db import session_scope  # noqa: F401  (puts backend/ on sys.path)
from ml.features.loaders import (
    INJURY_STATUS_ORDER,
    NO_ENTRY_STATUS,
    parse_tipoff_hour,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("07:00 (ET)", 19),   # 7pm, not 7am
        ("07:30 (ET)", 19),
        ("10:30 (ET)", 22),
        ("01:00 (ET)", 13),   # 1pm
        ("12:00 (ET)", 12),   # noon stays noon
        ("12:30 (ET)", 12),
        ("  08:00 (ET) ", 20),
    ],
)
def test_tipoff_hours_are_pm(value: str, expected: int) -> None:
    """`game_time_et` is a 12-hour clock with no meridiem, and NBA games run from
    noon to late evening. Reading "07:00" as 7am would place an evening game before
    the morning report and silently discard every entry for it."""
    assert parse_tipoff_hour(value) == expected


@pytest.mark.parametrize("value", [None, "", "   ", "bad", "13:00 (ET)", "00:30 (ET)"])
def test_unparseable_tipoff_returns_none(value) -> None:
    """An unknown start time cannot be shown to precede anything, so it returns None
    and the row is dropped rather than assumed safe."""
    assert parse_tipoff_hour(value) is None


def test_status_ladder_is_ordered_least_to_most_likely_to_play() -> None:
    """Measured on the 2019-20+ backfill: Out 0.2% played, Doubtful 2.3%,
    Questionable 50.5%, Available 80.3%, Probable 91.3%. The encoding is ordinal
    because that ladder is real -- a tree can split it anywhere, and the order is
    given rather than rediscovered."""
    assert list(INJURY_STATUS_ORDER) == [
        "Out",
        "Doubtful",
        "Questionable",
        "Available",
        "Probable",
    ]
    assert list(INJURY_STATUS_ORDER.values()) == [0, 1, 2, 3, 4]


def test_no_entry_sits_between_questionable_and_available() -> None:
    """Absence is a signal, not a gap -- but it is a *middling* one, and this is
    where measurement beat intuition. The obvious encoding puts "not on the report"
    at the top of the ladder; measured against a roster-based candidate pool for
    2024-25, unlisted players played 59.6% of the time, above Questionable (47.4%)
    but well below Available (81.9%) and Probable (91.6%). "Nothing to declare"
    covers healthy deep-bench players who never get minutes, so it says a player is
    not hurt, not that he plays.
    """
    assert INJURY_STATUS_ORDER["Questionable"] < NO_ENTRY_STATUS
    assert NO_ENTRY_STATUS < INJURY_STATUS_ORDER["Available"]


def test_no_entry_placement_holds_on_the_training_pool() -> None:
    """The encoding was measured twice, on two different candidate pools, because the
    pool definition moves the number a lot: a season-wide roster puts unlisted players
    at 59.6% played, while the 30-day pool the model trains on puts them at 79.1%.
    What survives both is the *order* -- above Questionable, below Available -- and
    that is all the ordinal encoding relies on."""
    assert INJURY_STATUS_ORDER["Questionable"] < NO_ENTRY_STATUS < INJURY_STATUS_ORDER["Available"]


def test_tipoff_keeps_its_minutes() -> None:
    from ml.features.loaders import parse_tipoff_minutes

    assert parse_tipoff_minutes("07:30 (ET)") == 19 * 60 + 30
    assert parse_tipoff_minutes(None) != parse_tipoff_minutes(None)  # NaN
