"""End-to-end tests against a real Postgres, with the nba_api call stubbed out.

These cover the half of the pipeline that unit tests can't: that the schema is
creatable, that `ON CONFLICT DO UPDATE` really is idempotent, and that a re-run
resumes from `ingestion_log` instead of redoing work. Only the HTTP call is faked --
the SQL is real.

Everything runs inside a transaction that is rolled back, and the fixtures use a
synthetic season that predates the ingestion floor, so these tests neither depend
on nor disturb a real backfill sitting in the same database.

Skipped automatically when Postgres isn't running locally.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import delete, func, select

from app.models import (
    Game,
    IngestionLog,
    InjuryReportEntry,
    Player,
    PlayerGameStats,
    PlayerMatchup,
    ScheduledGame,
    CurrentRoster,
    Team,
    TeamGameStats,
)
from ml.data import ingest_games as games_module
from ml.data.utils.db import completed_keys, log_ingestion, upsert

LAKERS = 1610612747
CELTICS = 1610612738

# Deliberately before the 2004-05 ingestion floor, so no real backfill can ever have
# written these rows.
TEST_SEASON = "1990-91"
TEST_GAME_ID = "0019000001"
TEST_LOG_SOURCE = "test-source"

pytestmark = pytest.mark.usefixtures("postgres")


def team_row(team_id: int, abbreviation: str, **overrides: Any) -> dict[str, Any]:
    row = {
        "team_id": team_id,
        "full_name": f"Team {abbreviation}",
        "abbreviation": abbreviation,
        "conference": "West",
        "division": "Pacific",
    }
    row.update(overrides)
    return row


def seed_teams(session: Any) -> None:
    upsert(session, Team, [team_row(LAKERS, "LAL"), team_row(CELTICS, "BOS")])


# ------------------------------------------------------------------ upsert semantics


def test_upsert_is_idempotent(session: Any) -> None:
    rows = [team_row(LAKERS, "LAL"), team_row(CELTICS, "BOS")]

    upsert(session, Team, rows)
    upsert(session, Team, rows)

    count = session.scalar(
        select(func.count()).select_from(Team).where(Team.team_id.in_([LAKERS, CELTICS]))
    )
    assert count == 2


def test_upsert_updates_changed_values(session: Any) -> None:
    upsert(session, Team, [team_row(LAKERS, "LAL", full_name="Minneapolis Lakers")])
    upsert(session, Team, [team_row(LAKERS, "LAL", full_name="Los Angeles Lakers")])

    assert session.get(Team, LAKERS).full_name == "Los Angeles Lakers"


def test_upsert_does_not_let_a_null_erase_a_known_value(session: Any) -> None:
    """The reason `upsert` coalesces: the static player list has no positions and
    must not wipe the ones PlayerIndex filled in."""
    upsert(
        session, Player, [{"player_id": 2544, "full_name": "LeBron James", "position": "F"}]
    )
    upsert(
        session, Player, [{"player_id": 2544, "full_name": "LeBron James", "position": None}]
    )

    assert session.get(Player, 2544).position == "F"


def test_upsert_dedupes_within_a_batch(session: Any) -> None:
    """Postgres rejects a statement that touches the same row twice, so duplicate
    keys inside one batch must be collapsed before the insert. Last one wins."""
    upsert(
        session,
        Team,
        [
            team_row(LAKERS, "LAL", full_name="First"),
            team_row(LAKERS, "LAL", full_name="Second"),
        ],
    )

    assert session.get(Team, LAKERS).full_name == "Second"


def test_upsert_rejects_rows_missing_the_primary_key(session: Any) -> None:
    with pytest.raises(ValueError, match="primary key"):
        upsert(session, Team, [{"full_name": "No Id", "abbreviation": "NOP"}])


def test_upsert_rejects_ragged_rows(session: Any) -> None:
    with pytest.raises(ValueError, match="uniform keys"):
        upsert(session, Team, [team_row(LAKERS, "LAL"), {"team_id": CELTICS}])


def test_upsert_of_nothing_is_a_no_op(session: Any) -> None:
    assert upsert(session, Team, []) == 0


# -------------------------------------------------------------------- ingestion log


def test_completed_keys_only_returns_successful_units(session: Any) -> None:
    log_ingestion(session, TEST_LOG_SOURCE, "a", "success", rows_ingested=1230)
    log_ingestion(session, TEST_LOG_SOURCE, "b", "failed", detail="timeout")

    assert completed_keys(session, TEST_LOG_SOURCE) == {"a"}


def test_log_ingestion_overwrites_a_previous_failure(session: Any) -> None:
    log_ingestion(session, TEST_LOG_SOURCE, "a", "failed", detail="timeout")
    log_ingestion(session, TEST_LOG_SOURCE, "a", "success", rows_ingested=1230)

    entry = session.get(IngestionLog, {"source": TEST_LOG_SOURCE, "key": "a"})
    assert entry.status == "success"
    assert entry.rows_ingested == 1230


# ------------------------------------------------------------------ ingest_games e2e

GAME_LOG = pd.DataFrame(
    [
        {
            "TEAM_ID": LAKERS,
            "GAME_ID": TEST_GAME_ID,
            "GAME_DATE": "1990-11-02",
            "MATCHUP": "LAL vs. BOS",
            "PTS": 110,
        },
        {
            "TEAM_ID": CELTICS,
            "GAME_ID": TEST_GAME_ID,
            "GAME_DATE": "1990-11-02",
            "MATCHUP": "BOS @ LAL",
            "PTS": 105,
        },
    ]
)


@pytest.fixture
def stub_api(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the network call with a fixture frame, recording each call made."""
    calls: list[dict[str, Any]] = []

    def fake_call_endpoint(endpoint_cls: type, **params: Any) -> list[pd.DataFrame]:
        calls.append(params)
        # Only the regular season has games in this fixture; playoffs come back empty,
        # which is also what an unplayed season type returns for real.
        if params.get("season_type_all_star") == "Regular Season":
            return [GAME_LOG.copy()]
        return [GAME_LOG.iloc[0:0].copy()]

    monkeypatch.setattr(games_module, "call_endpoint", fake_call_endpoint)
    return calls


def run_ingest(session: Any, **kwargs: Any) -> int:
    return games_module.ingest_games(
        session, [TEST_SEASON], include_play_in=False, **kwargs
    )


def test_ingest_games_writes_a_pivoted_row(
    session: Any, stub_api: list[dict[str, Any]]
) -> None:
    seed_teams(session)

    assert run_ingest(session) == 1

    game = session.get(Game, TEST_GAME_ID)
    assert game.season == TEST_SEASON
    assert game.season_type == "regular"
    assert game.game_date == date(1990, 11, 2)
    assert (game.home_team_id, game.away_team_id) == (LAKERS, CELTICS)
    assert (game.home_score, game.away_score) == (110, 105)


def test_ingest_games_records_each_season_type_in_the_log(
    session: Any, stub_api: list[dict[str, Any]]
) -> None:
    seed_teams(session)

    run_ingest(session)

    done = completed_keys(session, "games")
    assert f"{TEST_SEASON}:regular" in done
    assert f"{TEST_SEASON}:playoff" not in done, "an empty unit is not a completed one"


def test_ingest_games_resumes_instead_of_refetching(
    session: Any, stub_api: list[dict[str, Any]]
) -> None:
    seed_teams(session)

    run_ingest(session)
    first_run_calls = len(stub_api)
    run_ingest(session)

    assert first_run_calls == 2, "regular season + playoffs"
    # The empty playoffs are asked for again; the finished regular season is not.
    assert len(stub_api) == first_run_calls + 1


def test_ingest_games_force_refetches(
    session: Any, stub_api: list[dict[str, Any]]
) -> None:
    seed_teams(session)

    run_ingest(session)
    run_ingest(session, force=True)

    assert len(stub_api) == 4


def test_ingest_games_rerun_does_not_duplicate_rows(
    session: Any, stub_api: list[dict[str, Any]]
) -> None:
    seed_teams(session)

    run_ingest(session)
    run_ingest(session, force=True)

    count = session.scalar(
        select(func.count()).select_from(Game).where(Game.game_id == TEST_GAME_ID)
    )
    assert count == 1


def test_ingest_games_stores_a_neutral_site_game(
    session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real 2025 Paris Games shape: both teams marked "@", home team settled by
    the resolver rather than by row order."""
    neutral_log = pd.DataFrame(
        [
            {
                "TEAM_ID": LAKERS,
                "GAME_ID": TEST_GAME_ID,
                "GAME_DATE": "1990-11-02",
                "MATCHUP": "LAL @ BOS",
                "PTS": 140,
            },
            {
                "TEAM_ID": CELTICS,
                "GAME_ID": TEST_GAME_ID,
                "GAME_DATE": "1990-11-02",
                "MATCHUP": "BOS @ LAL",
                "PTS": 110,
            },
        ]
    )
    monkeypatch.setattr(
        games_module,
        "call_endpoint",
        lambda cls, **params: [
            neutral_log.copy()
            if params.get("season_type_all_star") == "Regular Season"
            else neutral_log.iloc[0:0].copy()
        ],
    )
    monkeypatch.setattr(
        games_module, "resolve_neutral_site_teams", lambda game_id: (CELTICS, LAKERS)
    )
    seed_teams(session)

    assert run_ingest(session) == 1

    game = session.get(Game, TEST_GAME_ID)
    assert game.neutral_site is True
    assert (game.home_team_id, game.away_team_id) == (CELTICS, LAKERS)
    assert (game.home_score, game.away_score) == (110, 140)


def test_ordinary_games_are_stored_as_non_neutral(
    session: Any, stub_api: list[dict[str, Any]]
) -> None:
    seed_teams(session)

    run_ingest(session)

    assert session.get(Game, TEST_GAME_ID).neutral_site is False


def test_ingest_games_refuses_to_run_before_reference_data(
    session: Any, stub_api: list[dict[str, Any]]
) -> None:
    # Emptied inside the test transaction, which is rolled back afterwards. Order
    # follows the foreign keys: box score rows, matchups and injury entries all point
    # at teams, games or players, so they go before the tables they reference.
    session.execute(delete(InjuryReportEntry))
    session.execute(delete(PlayerMatchup))
    session.execute(delete(PlayerGameStats))
    session.execute(delete(TeamGameStats))
    session.execute(delete(Game))
    session.execute(delete(ScheduledGame))
    session.execute(delete(CurrentRoster))
    session.execute(delete(Team))

    with pytest.raises(RuntimeError, match="ingest_reference"):
        run_ingest(session)

    assert stub_api == []
