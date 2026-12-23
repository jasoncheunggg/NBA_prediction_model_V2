"""Tests for the LeagueGameLog -> `games` pivot.

This is the one genuinely non-trivial transformation in the games pipeline: nba_api
returns two rows per game and the home/away relationship is encoded only in the
MATCHUP string. Getting it backwards would silently invert home-court advantage for
every model built on this data, so it is worth pinning down.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest

from ml.data.ingest_games import build_game_rows, is_cancelled, season_type_plan

LAKERS = 1610612747
CELTICS = 1610612738
WARRIORS = 1610612744

GAME_LOG_COLUMNS = [
    "SEASON_ID",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "TEAM_NAME",
    "GAME_ID",
    "GAME_DATE",
    "MATCHUP",
    "WL",
    "PTS",
]


def log_row(
    team_id: int,
    abbreviation: str,
    game_id: str,
    game_date: str,
    matchup: str,
    points: Any,
) -> dict[str, Any]:
    return {
        "SEASON_ID": "22023",
        "TEAM_ID": team_id,
        "TEAM_ABBREVIATION": abbreviation,
        "TEAM_NAME": abbreviation,
        "GAME_ID": game_id,
        "GAME_DATE": game_date,
        "MATCHUP": matchup,
        "WL": "W",
        "PTS": points,
    }


def make_log(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=GAME_LOG_COLUMNS)


def test_pivots_a_pair_of_rows_into_one_home_away_row() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022300001", "2023-10-24", "LAL vs. BOS", 110),
            log_row(CELTICS, "BOS", "0022300001", "2023-10-24", "BOS @ LAL", 105),
        ]
    )

    rows, skipped = build_game_rows(game_log, "2023-24", "regular")

    assert skipped == []
    assert rows == [
        {
            "game_id": "0022300001",
            "season": "2023-24",
            "game_date": date(2023, 10, 24),
            "season_type": "regular",
            "home_team_id": LAKERS,
            "away_team_id": CELTICS,
            "home_score": 110,
            "away_score": 105,
            "neutral_site": False,
            "cancelled": False,
        }
    ]


def test_home_away_follows_the_matchup_string_not_row_order() -> None:
    """The away team's row coming first must not flip the assignment."""
    game_log = make_log(
        [
            log_row(CELTICS, "BOS", "0022300002", "2023-11-01", "BOS @ LAL", 99),
            log_row(LAKERS, "LAL", "0022300002", "2023-11-01", "LAL vs. BOS", 101),
        ]
    )

    (row,), skipped = build_game_rows(game_log, "2023-24", "regular")

    assert skipped == []
    assert row["home_team_id"] == LAKERS
    assert row["away_team_id"] == CELTICS
    assert row["home_score"] == 101
    assert row["away_score"] == 99


def test_handles_multiple_games_and_sorts_by_game_id() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022300010", "2023-12-01", "LAL vs. BOS", 100),
            log_row(CELTICS, "BOS", "0022300010", "2023-12-01", "BOS @ LAL", 98),
            log_row(WARRIORS, "GSW", "0022300009", "2023-11-30", "GSW vs. LAL", 120),
            log_row(LAKERS, "LAL", "0022300009", "2023-11-30", "LAL @ GSW", 118),
        ]
    )

    rows, skipped = build_game_rows(game_log, "2023-24", "regular")

    assert skipped == []
    assert [row["game_id"] for row in rows] == ["0022300009", "0022300010"]
    assert rows[0]["home_team_id"] == WARRIORS


def test_neutral_site_game_is_resolved_and_flagged() -> None:
    """At a neutral site the API marks BOTH teams with "@", because neither is at
    home. These are real regular-season games (Mexico City, Paris, NBA Cup knockouts)
    and dropping them cost 5 games per season in 2024-25 and 2025-26."""
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022400621", "2025-01-23", "LAL @ BOS", 140),
            log_row(CELTICS, "BOS", "0022400621", "2025-01-23", "BOS @ LAL", 110),
        ]
    )

    (row,), skipped = build_game_rows(
        game_log, "2024-25", "regular", resolve_neutral=lambda _: (CELTICS, LAKERS)
    )

    assert skipped == []
    assert row["neutral_site"] is True
    # Home/away come from the resolver, not from row order.
    assert row["home_team_id"] == CELTICS
    assert row["away_team_id"] == LAKERS
    assert row["home_score"] == 110
    assert row["away_score"] == 140


def test_neutral_site_game_is_skipped_when_no_resolver_is_supplied() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022400621", "2025-01-23", "LAL @ BOS", 140),
            log_row(CELTICS, "BOS", "0022400621", "2025-01-23", "BOS @ LAL", 110),
        ]
    )

    rows, skipped = build_game_rows(game_log, "2024-25", "regular")

    assert rows == []
    assert skipped == ["0022400621"]


def test_neutral_site_game_is_skipped_when_resolution_fails() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022400621", "2025-01-23", "LAL @ BOS", 140),
            log_row(CELTICS, "BOS", "0022400621", "2025-01-23", "BOS @ LAL", 110),
        ]
    )

    rows, skipped = build_game_rows(
        game_log, "2024-25", "regular", resolve_neutral=lambda _: None
    )

    assert rows == []
    assert skipped == ["0022400621"]


def test_neutral_resolution_naming_a_team_not_in_the_game_is_rejected() -> None:
    """A resolver answering with the wrong teams must not silently write a game
    between teams that didn't play each other."""
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022400621", "2025-01-23", "LAL @ BOS", 140),
            log_row(CELTICS, "BOS", "0022400621", "2025-01-23", "BOS @ LAL", 110),
        ]
    )

    rows, skipped = build_game_rows(
        game_log, "2024-25", "regular", resolve_neutral=lambda _: (WARRIORS, LAKERS)
    )

    assert rows == []
    assert skipped == ["0022400621"]


def test_resolver_is_not_called_for_ordinary_games() -> None:
    """The extra API call must only happen for the rare ambiguous fixture."""
    calls: list[str] = []

    def resolver(game_id: str) -> tuple[int, int]:
        calls.append(game_id)
        return (LAKERS, CELTICS)

    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022300001", "2023-10-24", "LAL vs. BOS", 110),
            log_row(CELTICS, "BOS", "0022300001", "2023-10-24", "BOS @ LAL", 105),
        ]
    )

    rows, _ = build_game_rows(game_log, "2023-24", "regular", resolve_neutral=resolver)

    assert calls == []
    assert rows[0]["neutral_site"] is False


def test_reports_games_missing_their_opponent_row_instead_of_guessing() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022300003", "2023-11-02", "LAL vs. BOS", 110),
            log_row(WARRIORS, "GSW", "0022300004", "2023-11-03", "GSW vs. PHX", 115),
            log_row(CELTICS, "BOS", "0022300004", "2023-11-03", "BOS @ LAL", 100),
        ]
    )

    rows, skipped = build_game_rows(game_log, "2023-24", "regular")

    # 0022300003 has only one row; 0022300004 has two rows but both claim to be
    # different fixtures (two home teams would be the same failure).
    assert skipped == ["0022300003"]
    assert len(rows) == 1


def test_two_home_rows_are_skipped() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022300005", "2023-11-04", "LAL vs. BOS", 110),
            log_row(CELTICS, "BOS", "0022300005", "2023-11-04", "BOS vs. LAL", 105),
        ]
    )

    rows, skipped = build_game_rows(game_log, "2023-24", "regular")

    assert rows == []
    assert skipped == ["0022300005"]


def test_missing_points_become_none_rather_than_nan() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022300006", "2023-11-05", "LAL vs. BOS", None),
            log_row(CELTICS, "BOS", "0022300006", "2023-11-05", "BOS @ LAL", 105),
        ]
    )

    (row,), _ = build_game_rows(game_log, "2023-24", "regular")

    assert row["home_score"] is None
    assert row["away_score"] == 105


def test_a_zero_zero_game_is_flagged_as_cancelled() -> None:
    """The source reports a game that was never played as 0-0 with no box score.
    Left unflagged it reads as a real game where both teams scored nothing, which
    would drag down rolling scoring averages and create a target with no winner.
    The one real instance is Celtics vs Pacers, 16 April 2013."""
    game_log = make_log(
        [
            log_row(CELTICS, "BOS", "0021201214", "2013-04-16", "BOS vs. IND", 0),
            log_row(LAKERS, "IND", "0021201214", "2013-04-16", "IND @ BOS", 0),
        ]
    )

    (row,), skipped = build_game_rows(game_log, "2012-13", "regular")

    assert skipped == []
    assert row["cancelled"] is True
    # The row is still stored: the game was really scheduled, and dropping it would
    # put our schedule out of step with the NBA's own record.
    assert row["home_score"] == 0
    assert row["away_score"] == 0


def test_a_played_game_is_not_flagged_as_cancelled() -> None:
    game_log = make_log(
        [
            log_row(LAKERS, "LAL", "0022300001", "2023-10-24", "LAL vs. BOS", 110),
            log_row(CELTICS, "BOS", "0022300001", "2023-10-24", "BOS @ LAL", 105),
        ]
    )

    (row,), _ = build_game_rows(game_log, "2023-24", "regular")

    assert row["cancelled"] is False


@pytest.mark.parametrize(
    ("home", "away", "cancelled"),
    [
        (0, 0, True),
        (110, 105, False),
        (0, 105, False),  # a shutout is impossible, but one zero is not the marker
        (None, None, False),  # unknown scores are not the same as a cancelled game
    ],
)
def test_is_cancelled(home: int | None, away: int | None, cancelled: bool) -> None:
    assert is_cancelled(home, away) is cancelled


def test_empty_log_yields_nothing() -> None:
    assert build_game_rows(make_log([]), "2023-24", "regular") == ([], [])


@pytest.mark.parametrize(
    ("season", "expected_types"),
    [
        ("2004-05", ["regular", "playoff"]),
        ("2019-20", ["regular", "playoff"]),
        ("2020-21", ["regular", "playoff", "playin"]),
        ("2025-26", ["regular", "playoff", "playin"]),
    ],
)
def test_play_in_only_requested_from_its_first_season(
    season: str, expected_types: list[str]
) -> None:
    plan = season_type_plan(season, include_play_in=True)
    assert [stored for _, stored in plan] == expected_types


def test_play_in_can_be_disabled() -> None:
    plan = season_type_plan("2023-24", include_play_in=False)
    assert [stored for _, stored in plan] == ["regular", "playoff"]
