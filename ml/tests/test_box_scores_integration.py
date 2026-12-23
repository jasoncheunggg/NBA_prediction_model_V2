"""Box score ingestion and validation against real Postgres, with the API stubbed.

Uses a synthetic season that predates the ingestion floor and rolls back, so these
neither depend on nor disturb a real backfill in the same database.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import func, select

from app.models import Game, Player, PlayerGameStats, Team, TeamGameStats
from ml.data import ingest_box_scores as box_module
from ml.data.utils.db import completed_keys, upsert
from ml.data.validate import check_box_scores

HOME_TEAM = 1610612747
AWAY_TEAM = 1610612738
TEST_SEASON = "1990-91"
TEST_GAME_ID = "0019000001"

pytestmark = pytest.mark.usefixtures("postgres")


@pytest.fixture
def seeded(session: Any) -> None:
    """A single game with both teams and four players already in place."""
    upsert(
        session,
        Team,
        [
            {
                "team_id": team_id,
                "full_name": f"Team {team_id}",
                "abbreviation": abbrev,
                "conference": "West",
                "division": "Pacific",
            }
            for team_id, abbrev in ((HOME_TEAM, "LAL"), (AWAY_TEAM, "BOS"))
        ],
    )
    upsert(
        session,
        Game,
        [
            {
                "game_id": TEST_GAME_ID,
                "season": TEST_SEASON,
                "game_date": date(1990, 11, 2),
                "season_type": "regular",
                "home_team_id": HOME_TEAM,
                "away_team_id": AWAY_TEAM,
                "home_score": 20,
                "away_score": 14,
                "neutral_site": False,
                "cancelled": False,
            }
        ],
    )
    upsert(
        session,
        Player,
        [
            {"player_id": pid, "full_name": f"Player {pid}", "position": "G"}
            for pid in (2544, 201939, 977, 978)
        ],
    )


def stat_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "points": 10,
        "offensive_rebounds": 1,
        "defensive_rebounds": 3,
        "rebounds": 4,
        "assists": 2,
        "steals": 1,
        "blocks": 0,
        "turnovers": 1,
        "personal_fouls": 2,
        "field_goals_made": 4,
        "field_goals_attempted": 9,
        "field_goal_pct": 0.444,
        "three_pointers_made": 1,
        "three_pointers_attempted": 3,
        "three_point_pct": 0.333,
        "free_throws_made": 1,
        "free_throws_attempted": 2,
        "free_throw_pct": 0.5,
        "plus_minus": 1.5,
    }
    row.update(overrides)
    return row


def write_consistent_box_score(session: Any) -> None:
    """Team totals match the game score; player points sum to the team total."""
    upsert(
        session,
        TeamGameStats,
        [
            {"game_id": TEST_GAME_ID, "team_id": HOME_TEAM, **stat_row(points=20)},
            {"game_id": TEST_GAME_ID, "team_id": AWAY_TEAM, **stat_row(points=14)},
        ],
    )
    upsert(
        session,
        PlayerGameStats,
        [
            {
                "game_id": TEST_GAME_ID,
                "player_id": 2544,
                "team_id": HOME_TEAM,
                "minutes": 30.0,
                **stat_row(points=12),
            },
            {
                "game_id": TEST_GAME_ID,
                "player_id": 201939,
                "team_id": HOME_TEAM,
                "minutes": 18.0,
                **stat_row(points=8),
            },
            {
                "game_id": TEST_GAME_ID,
                "player_id": 977,
                "team_id": AWAY_TEAM,
                "minutes": 25.0,
                **stat_row(points=9),
            },
            {
                "game_id": TEST_GAME_ID,
                "player_id": 978,
                "team_id": AWAY_TEAM,
                "minutes": 20.0,
                **stat_row(points=5),
            },
        ],
    )


def results_by_name(session: Any) -> dict[str, Any]:
    return {result.name: result for result in check_box_scores(session)}


def test_consistent_box_score_passes_the_integrity_checks(
    session: Any, seeded: None
) -> None:
    write_consistent_box_score(session)

    results = results_by_name(session)

    assert results["box scores: two team rows per game"].passed
    assert results["box scores: foreign keys resolve"].passed
    assert results["box scores: team points match game score"].passed
    assert results["box scores: player points sum to team points"].passed


def test_player_points_not_summing_to_the_team_total_is_caught(
    session: Any, seeded: None
) -> None:
    """This is the check that detects missing player rows -- the most likely way a
    box score pull goes silently wrong."""
    write_consistent_box_score(session)
    session.execute(
        PlayerGameStats.__table__.delete().where(
            PlayerGameStats.player_id == 201939
        )
    )

    assert not results_by_name(session)["box scores: player points sum to team points"].passed


def test_team_points_disagreeing_with_the_game_score_is_caught(
    session: Any, seeded: None
) -> None:
    write_consistent_box_score(session)
    session.execute(
        TeamGameStats.__table__.update()
        .where(TeamGameStats.team_id == HOME_TEAM)
        .values(points=999)
    )

    assert not results_by_name(session)["box scores: team points match game score"].passed


def test_a_single_team_row_is_caught(session: Any, seeded: None) -> None:
    write_consistent_box_score(session)
    session.execute(
        TeamGameStats.__table__.delete().where(TeamGameStats.team_id == AWAY_TEAM)
    )

    assert not results_by_name(session)["box scores: two team rows per game"].passed


# ---------------------------------------------------------------- ingest end to end

TEAM_LOG = pd.DataFrame(
    [
        {"GAME_ID": TEST_GAME_ID, "TEAM_ID": HOME_TEAM, "PTS": 20, "REB": 4, "MIN": 240},
        {"GAME_ID": TEST_GAME_ID, "TEAM_ID": AWAY_TEAM, "PTS": 14, "REB": 5, "MIN": 240},
    ]
)
PLAYER_LOG = pd.DataFrame(
    [
        {
            "GAME_ID": TEST_GAME_ID,
            "PLAYER_ID": 2544,
            "PLAYER_NAME": "LeBron James",
            "TEAM_ID": HOME_TEAM,
            "MIN": "30:00",
            "PTS": 20,
        },
        {
            "GAME_ID": TEST_GAME_ID,
            "PLAYER_ID": 999999,
            "PLAYER_NAME": "Unknown Rookie",
            "TEAM_ID": AWAY_TEAM,
            "MIN": "20:30",
            "PTS": 14,
        },
    ]
)


@pytest.fixture
def stub_api(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_call_endpoint(endpoint_cls: type, **params: Any) -> list[pd.DataFrame]:
        calls.append(params)
        if params.get("season_type_all_star") != "Regular Season":
            return [pd.DataFrame()]
        if params.get("player_or_team_abbreviation") == "T":
            return [TEAM_LOG.copy()]
        return [PLAYER_LOG.copy()]

    monkeypatch.setattr(box_module, "call_endpoint", fake_call_endpoint)
    return calls


def run_ingest(session: Any, **kwargs: Any) -> tuple[int, int]:
    return box_module.ingest_box_scores(
        session, [TEST_SEASON], include_play_in=False, **kwargs
    )


def test_ingest_writes_team_and_player_rows(
    session: Any, seeded: None, stub_api: list[dict[str, Any]]
) -> None:
    team_rows, player_rows = run_ingest(session)

    assert (team_rows, player_rows) == (2, 2)
    stats = session.get(TeamGameStats, {"game_id": TEST_GAME_ID, "team_id": HOME_TEAM})
    assert stats.points == 20
    assert stats.rebounds == 4


def test_ingest_parses_mmss_minutes(
    session: Any, seeded: None, stub_api: list[dict[str, Any]]
) -> None:
    run_ingest(session)

    stats = session.get(PlayerGameStats, {"game_id": TEST_GAME_ID, "player_id": 999999})
    assert stats.minutes == pytest.approx(20.5)


def test_ingest_backfills_players_missing_from_the_reference_table(
    session: Any, seeded: None, stub_api: list[dict[str, Any]]
) -> None:
    """Without this, one unknown player id would abort the season on a foreign key
    violation."""
    assert session.get(Player, 999999) is None

    run_ingest(session)

    assert session.get(Player, 999999).full_name == "Unknown Rookie"


def test_ingest_resumes_instead_of_refetching(
    session: Any, seeded: None, stub_api: list[dict[str, Any]]
) -> None:
    run_ingest(session)
    first_run_calls = len(stub_api)
    run_ingest(session)

    assert first_run_calls == 4, "team + player calls for regular season and playoffs"
    # The empty playoffs are asked for again; the finished regular season is not.
    assert len(stub_api) == first_run_calls + 2


def test_ingest_records_the_season_in_the_log(
    session: Any, seeded: None, stub_api: list[dict[str, Any]]
) -> None:
    run_ingest(session)

    done = completed_keys(session, "box_scores")
    assert f"{TEST_SEASON}:regular" in done
    assert f"{TEST_SEASON}:playoff" not in done, "an empty unit is not a completed one"


def test_rerun_does_not_duplicate_rows(
    session: Any, seeded: None, stub_api: list[dict[str, Any]]
) -> None:
    run_ingest(session)
    run_ingest(session, force=True)

    count = session.scalar(
        select(func.count())
        .select_from(PlayerGameStats)
        .where(PlayerGameStats.game_id == TEST_GAME_ID)
    )
    assert count == 2
