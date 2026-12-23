"""Tests for the box score row builders."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml.data.ingest_box_scores import (
    build_player_stat_rows,
    build_team_stat_rows,
    drop_rows_for_unknown_games,
    parse_minutes,
    season_type_plan,
)

LAKERS = 1610612747


def team_record(**overrides: Any) -> dict[str, Any]:
    record = {
        "GAME_ID": "0022300001",
        "TEAM_ID": LAKERS,
        "PTS": 110,
        "OREB": 9,
        "DREB": 34,
        "REB": 43,
        "AST": 25,
        "STL": 7,
        "BLK": 5,
        "TOV": 13,
        "PF": 18,
        "FGM": 42,
        "FGA": 88,
        "FG_PCT": 0.477,
        "FG3M": 12,
        "FG3A": 33,
        "FG3_PCT": 0.364,
        "FTM": 14,
        "FTA": 18,
        "FT_PCT": 0.778,
        "PLUS_MINUS": 5.0,
    }
    record.update(overrides)
    return record


def test_build_team_stat_rows_maps_every_stat() -> None:
    (row,) = build_team_stat_rows(pd.DataFrame([team_record()]))

    assert row["game_id"] == "0022300001"
    assert row["team_id"] == LAKERS
    assert row["points"] == 110
    assert row["offensive_rebounds"] == 9
    assert row["defensive_rebounds"] == 34
    assert row["rebounds"] == 43
    assert row["turnovers"] == 13
    assert row["personal_fouls"] == 18
    assert row["field_goals_made"] == 42
    assert row["field_goal_pct"] == pytest.approx(0.477)
    assert row["three_pointers_attempted"] == 33
    assert row["free_throw_pct"] == pytest.approx(0.778)
    assert row["plus_minus"] == pytest.approx(5.0)


def test_missing_stats_become_none_not_nan() -> None:
    """NaN reaching Postgres would either fail or store a float NaN in an int column."""
    (row,) = build_team_stat_rows(
        pd.DataFrame([team_record(PTS=np.nan, FG_PCT=np.nan, PLUS_MINUS=None)])
    )

    assert row["points"] is None
    assert row["field_goal_pct"] is None
    assert row["plus_minus"] is None


def test_team_rows_without_identifiers_are_dropped() -> None:
    assert build_team_stat_rows(pd.DataFrame([team_record(TEAM_ID=np.nan)])) == []


def test_build_team_stat_rows_on_empty_frame() -> None:
    assert build_team_stat_rows(pd.DataFrame()) == []


def test_build_player_stat_rows_keeps_the_team_played_for() -> None:
    """team_id is the team the player was logged under for THIS game, which is how a
    mid-season trade is represented."""
    record = team_record(PLAYER_ID=2544, PLAYER_NAME="LeBron James", MIN=34, PTS=28)
    (row,) = build_player_stat_rows(pd.DataFrame([record]))

    assert row["player_id"] == 2544
    assert row["team_id"] == LAKERS
    assert row["game_id"] == "0022300001"
    assert row["minutes"] == pytest.approx(34.0)
    assert row["points"] == 28


def test_player_rows_without_a_player_id_are_dropped() -> None:
    record = team_record(PLAYER_ID=np.nan, PLAYER_NAME="Nobody", MIN=10)
    assert build_player_stat_rows(pd.DataFrame([record])) == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (34, 34.0),
        (34.5, 34.5),
        ("34", 34.0),
        ("34:30", 34.5),
        ("0:00", 0.0),
        ("34:30.5", pytest.approx(34.508, abs=1e-3)),
        (None, None),
        (np.nan, None),
        ("", None),
        ("not a time", None),
        ("nn:nn", None),
    ],
)
def test_parse_minutes(raw: Any, expected: Any) -> None:
    assert parse_minutes(raw) == expected


def test_drop_rows_for_unknown_games_keeps_only_known_games() -> None:
    rows = [
        {"game_id": "0022300001", "points": 100},
        {"game_id": "0022300002", "points": 90},
    ]

    kept = drop_rows_for_unknown_games(rows, {"0022300001"}, "test")

    assert kept == [{"game_id": "0022300001", "points": 100}]


def test_drop_rows_for_unknown_games_keeps_everything_when_all_are_known() -> None:
    rows = [{"game_id": "0022300001", "points": 100}]
    assert drop_rows_for_unknown_games(rows, {"0022300001"}, "test") == rows


@pytest.mark.parametrize(
    ("season", "expected"),
    [
        ("2004-05", ["regular", "playoff"]),
        ("2019-20", ["regular", "playoff"]),
        ("2020-21", ["regular", "playoff", "playin"]),
    ],
)
def test_season_type_plan_matches_the_schedule_ingest(
    season: str, expected: list[str]
) -> None:
    plan = season_type_plan(season, include_play_in=True)
    assert [stored for _, stored in plan] == expected
