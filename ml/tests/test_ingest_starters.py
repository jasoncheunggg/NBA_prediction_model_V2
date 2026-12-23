"""Tests for starter-flag parsing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml.data.ingest_starters import (
    EXPECTED_STARTERS_PER_GAME,
    _starter_frame,
    FIRST_STARTER_SEASON,
    parse_starters,
)

TATUM, BROWN, HORFORD = 1628369, 1627759, 201143


def player_row(player_id: int, position: Any = "F") -> dict[str, Any]:
    return {"PLAYER_ID": player_id, "START_POSITION": position, "MIN": "30:00"}


def test_starters_and_bench_are_both_recorded() -> None:
    """A bench player gets an explicit False, not an omission. That is what makes
    "came off the bench" distinguishable from "not yet backfilled", which is the
    whole reason the column is nullable."""
    frame = pd.DataFrame(
        [player_row(TATUM, "F"), player_row(BROWN, "G"), player_row(HORFORD, "")]
    )

    result = parse_starters(frame)

    assert result == {TATUM: True, BROWN: True, HORFORD: False}


@pytest.mark.parametrize("empty", ["", "   ", None, np.nan])
def test_empty_start_position_means_bench(empty: Any) -> None:
    """The source marks bench players with an empty position in several ways
    depending on season and endpoint version."""
    result = parse_starters(pd.DataFrame([player_row(TATUM, empty)]))

    assert result == {TATUM: False}


def test_any_position_string_means_started() -> None:
    for position in ("G", "F", "C", "G-F"):
        assert parse_starters(pd.DataFrame([player_row(TATUM, position)])) == {TATUM: True}


def test_rows_without_a_player_id_are_skipped() -> None:
    frame = pd.DataFrame(
        [player_row(TATUM), player_row(None), {"START_POSITION": "G", "MIN": "10:00"}]
    )

    assert parse_starters(frame) == {TATUM: True}


def test_empty_box_score_yields_nothing() -> None:
    assert parse_starters(pd.DataFrame()) == {}


def test_expected_starters_is_ten() -> None:
    """Five a side. A game returning fewer is recorded failed rather than marked
    done, so it is retried instead of leaving the game half-filled."""
    assert EXPECTED_STARTERS_PER_GAME == 10


def test_default_scope_matches_the_injury_era() -> None:
    """Starters and injury reports want the same window, so availability work has
    features on both sides of it."""
    assert FIRST_STARTER_SEASON == "2019-20"


def v3_row(person_id: int, position: Any = "F") -> dict[str, Any]:
    """V3 spells the same two fields in camelCase."""
    return {"personId": person_id, "position": position, "minutes": "30:00"}


def test_v3_column_spelling_is_understood() -> None:
    """The 2026-08-23 backfill found V2 returns nothing for whole game-id ranges --
    every 2024-25 play-in game and all of 2025-26 regular season bar the NBA Cup
    block -- so V3 is tried as a fallback and its columns must parse identically."""
    frame = pd.DataFrame([v3_row(TATUM, "F"), v3_row(HORFORD, "")])

    assert parse_starters(frame) == {TATUM: True, HORFORD: False}


def test_starter_frame_is_chosen_by_columns_not_position() -> None:
    """V3 returns PlayerStats alongside TeamStarterBenchStats and TeamStats. Picking
    by index would break silently if that ordering ever changed."""
    team_frame = pd.DataFrame([{"teamId": 1610612738, "startersBench": "Starters"}])
    player_frame = pd.DataFrame([v3_row(TATUM, "G")])

    assert _starter_frame([team_frame, player_frame]).equals(player_frame)
    assert _starter_frame([team_frame]).empty
    assert _starter_frame([]).empty


def test_frame_without_the_needed_columns_yields_nothing() -> None:
    assert parse_starters(pd.DataFrame([{"teamId": 1, "startersBench": "Bench"}])) == {}
