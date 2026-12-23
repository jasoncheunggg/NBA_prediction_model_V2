"""Tests for the reference-data row builders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data.ingest_reference import (
    build_player_rows_from_index,
    build_player_rows_from_static,
    build_team_rows,
    parse_standings,
)

LAKERS = 1610612747
CELTICS = 1610612738


def test_build_team_rows_attaches_conference_and_division() -> None:
    teams = [
        {"id": LAKERS, "full_name": "Los Angeles Lakers", "abbreviation": "LAL"},
        {"id": CELTICS, "full_name": "Boston Celtics", "abbreviation": "BOS"},
    ]
    lookup = {LAKERS: ("West", "Pacific"), CELTICS: ("East", "Atlantic")}

    rows = build_team_rows(teams, lookup)

    assert rows[0] == {
        "team_id": LAKERS,
        "full_name": "Los Angeles Lakers",
        "abbreviation": "LAL",
        "conference": "West",
        "division": "Pacific",
    }


def test_build_team_rows_leaves_nulls_when_standings_are_unavailable() -> None:
    teams = [{"id": LAKERS, "full_name": "Los Angeles Lakers", "abbreviation": "LAL"}]

    (row,) = build_team_rows(teams, {})

    assert row["conference"] is None
    assert row["division"] is None


def test_parse_standings_strips_padding_and_keys_by_team_id() -> None:
    standings = pd.DataFrame(
        [
            {"TeamID": LAKERS, "Conference": "West ", "Division": " Pacific"},
            {"TeamID": CELTICS, "Conference": "East", "Division": "Atlantic"},
        ]
    )

    assert parse_standings(standings) == {
        LAKERS: ("West", "Pacific"),
        CELTICS: ("East", "Atlantic"),
    }


def test_static_players_carry_no_position() -> None:
    rows = build_player_rows_from_static(
        [{"id": 2544, "full_name": "LeBron James", "is_active": True}]
    )

    assert rows == [{"player_id": 2544, "full_name": "LeBron James", "position": None}]


def test_player_index_rows_join_names_and_keep_position() -> None:
    index = pd.DataFrame(
        [
            {
                "PERSON_ID": 2544,
                "PLAYER_FIRST_NAME": "LeBron",
                "PLAYER_LAST_NAME": "James",
                "POSITION": "F",
            },
            {
                "PERSON_ID": 201939,
                "PLAYER_FIRST_NAME": "Stephen",
                "PLAYER_LAST_NAME": "Curry",
                "POSITION": "G",
            },
        ]
    )

    rows = build_player_rows_from_index(index)

    assert rows == [
        {"player_id": 2544, "full_name": "LeBron James", "position": "F"},
        {"player_id": 201939, "full_name": "Stephen Curry", "position": "G"},
    ]


def test_player_index_blank_position_becomes_none() -> None:
    index = pd.DataFrame(
        [
            {
                "PERSON_ID": 977,
                "PLAYER_FIRST_NAME": "Kobe",
                "PLAYER_LAST_NAME": "Bryant",
                "POSITION": "   ",
            },
            {
                "PERSON_ID": 978,
                "PLAYER_FIRST_NAME": "Test",
                "PLAYER_LAST_NAME": "Player",
                "POSITION": np.nan,
            },
        ]
    )

    rows = build_player_rows_from_index(index)

    assert [row["position"] for row in rows] == [None, None]


def test_player_index_rows_without_a_name_are_dropped() -> None:
    index = pd.DataFrame(
        [
            {
                "PERSON_ID": 999,
                "PLAYER_FIRST_NAME": None,
                "PLAYER_LAST_NAME": None,
                "POSITION": "G",
            }
        ]
    )

    assert build_player_rows_from_index(index) == []
