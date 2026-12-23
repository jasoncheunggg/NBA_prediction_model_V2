"""Ingests the reference tables: `teams` and `players`.

Small and fast -- roughly one API call per season plus one for standings, so a
couple of dozen calls total. Safe to re-run: every write is an upsert.

Teams come from nba_api's bundled static list (no network, always 30 franchises)
and are then enriched with conference/division from the `LeagueStandings` endpoint,
which the static list doesn't carry. Team ids are franchise-stable across
relocations, so the 30 current ids also cover the Seattle SuperSonics and New
Jersey Nets games in our range -- foreign keys from `games` always resolve.

Players are built in two passes, deliberately in this order:
  1. The bundled static list (~5,100 players, active and retired) gives complete
     coverage with names but no position.
  2. `PlayerIndex` per season fills in positions for everyone who appeared that
     season.
The upsert coalesces NULLs, so pass 1 can never wipe positions written by pass 2,
and a re-run is stable. If `PlayerIndex` is unavailable for an old season the
script logs it and carries on -- position is a nice-to-have here, whereas complete
name coverage is what later foreign keys depend on.

Usage (from the repo root):
    python -m ml.data.ingest_reference
    python -m ml.data.ingest_reference --start-season 2004-05 --end-season 2025-26
    python -m ml.data.ingest_reference --skip-players
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from collections.abc import Sequence
from typing import Any

import pandas as pd
from nba_api.stats.endpoints.leaguestandings import LeagueStandings
from nba_api.stats.endpoints.playerindex import PlayerIndex
from nba_api.stats.static import players as static_players
from nba_api.stats.static import teams as static_teams
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ml.data.utils.db import (
    STATUS_FAILED,
    completed_keys,
    ensure_tables,
    log_ingestion,
    pulled_status,
    session_scope,
    upsert,
)
from ml.data.utils.nba_api_client import NBAApiError, call_endpoint
from ml.data.utils.seasons import FIRST_INGESTED_SEASON, current_season, season_range
from app.models import CurrentRoster, Player, Team

logger = logging.getLogger(__name__)

LEAGUE_ID = "00"
EXPECTED_TEAM_COUNT = 30
PLAYERS_SOURCE = "players"


def _clean(value: Any) -> str | None:
    """Normalise an API cell to a stripped string, or None when it is blank/NaN."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


# --------------------------------------------------------------------------- teams


def parse_standings(standings: pd.DataFrame) -> dict[int, tuple[str | None, str | None]]:
    """Map team id -> (conference, division) from a `LeagueStandings` frame."""
    lookup: dict[int, tuple[str | None, str | None]] = {}
    for record in standings.to_dict("records"):
        team_id = record.get("TeamID")
        if team_id is None or pd.isna(team_id):
            continue
        lookup[int(team_id)] = (
            _clean(record.get("Conference")),
            _clean(record.get("Division")),
        )
    return lookup


def build_team_rows(
    teams: Sequence[dict[str, Any]],
    conference_division: dict[int, tuple[str | None, str | None]],
) -> list[dict[str, Any]]:
    """Combine the static team list with conference/division from standings."""
    rows: list[dict[str, Any]] = []
    for team in teams:
        team_id = int(team["id"])
        conference, division = conference_division.get(team_id, (None, None))
        rows.append(
            {
                "team_id": team_id,
                "full_name": team["full_name"],
                "abbreviation": team["abbreviation"],
                "conference": conference,
                "division": division,
            }
        )
    return rows


def fetch_conference_division(
    seasons: Sequence[str],
) -> dict[int, tuple[str | None, str | None]]:
    """Fetch conference/division, trying the most recent season first.

    Division alignment has been stable since the 2004-05 realignment, so any one
    season answers for the whole ingested range. Falling back through earlier
    seasons just guards against the current season not being populated yet.
    """
    for season in reversed(list(seasons)):
        try:
            frames = call_endpoint(LeagueStandings, season=season, league_id=LEAGUE_ID)
        except NBAApiError as exc:
            logger.warning("Standings unavailable for %s: %s", season, exc)
            continue
        if not frames or frames[0].empty:
            logger.warning("Standings for %s returned no rows", season)
            continue
        logger.info("Using %s standings for conference/division", season)
        return parse_standings(frames[0])

    logger.warning(
        "Could not fetch conference/division from any season; those columns stay NULL"
    )
    return {}


def ingest_teams(session: Session, seasons: Sequence[str]) -> int:
    """Upsert all 30 franchises. Returns the number of rows written."""
    teams = static_teams.get_teams()
    if len(teams) != EXPECTED_TEAM_COUNT:
        logger.warning(
            "Expected %d teams from the static list, got %d",
            EXPECTED_TEAM_COUNT,
            len(teams),
        )

    rows = build_team_rows(teams, fetch_conference_division(seasons))
    written = upsert(session, Team, rows)

    enriched = sum(1 for row in rows if row["conference"])
    logger.info("Upserted %d teams (%d with conference/division)", written, enriched)
    return written


# ------------------------------------------------------------------------- players


def build_player_rows_from_static(
    players: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Name-only rows for every player nba_api knows about."""
    return [
        {
            "player_id": int(player["id"]),
            "full_name": player["full_name"],
            "position": None,
        }
        for player in players
    ]


def build_player_rows_from_index(player_index: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows with positions, from a `PlayerIndex` frame for one season."""
    rows: list[dict[str, Any]] = []
    for record in player_index.to_dict("records"):
        player_id = record.get("PERSON_ID")
        if player_id is None or pd.isna(player_id):
            continue
        first = _clean(record.get("PLAYER_FIRST_NAME")) or ""
        last = _clean(record.get("PLAYER_LAST_NAME")) or ""
        full_name = f"{first} {last}".strip()
        if not full_name:
            continue
        rows.append(
            {
                "player_id": int(player_id),
                "full_name": full_name,
                "position": _clean(record.get("POSITION")),
            }
        )
    return rows


def replace_current_rosters(session: Session, player_index: pd.DataFrame) -> int:
    """Store each player's present team. Without it a player traded today would be shown
    for his old team until his first game with the new one."""
    known = set(session.scalars(select(Team.team_id)))
    now = datetime.now(timezone.utc)
    rows = [
        {"player_id": int(r["PERSON_ID"]), "team_id": int(r["TEAM_ID"]), "updated_at": now}
        for r in player_index.to_dict("records")
        if not pd.isna(r.get("TEAM_ID")) and int(r["TEAM_ID"]) in known
    ]
    if rows:
        session.execute(delete(CurrentRoster))
        upsert(session, CurrentRoster, rows)
    return len(rows)


def ingest_players(session: Session, seasons: Sequence[str], *, force: bool) -> int:
    """Upsert players: full coverage from static data, positions from PlayerIndex."""
    static_rows = build_player_rows_from_static(static_players.get_players())
    written = upsert(session, Player, static_rows)
    logger.info("Upserted %d players from the static list (names only)", written)

    already_done = set() if force else completed_keys(session, PLAYERS_SOURCE)

    for season in seasons:
        if season in already_done:
            logger.info("Season %s already ingested, skipping (use --force to redo)", season)
            continue

        try:
            frames = call_endpoint(PlayerIndex, season=season, league_id=LEAGUE_ID)
        except NBAApiError as exc:
            # Non-fatal: names are already in from the static pass, and no downstream
            # feature depends on position yet.
            logger.warning("PlayerIndex failed for %s, positions skipped: %s", season, exc)
            log_ingestion(
                session, PLAYERS_SOURCE, season, STATUS_FAILED, detail=str(exc)[:500]
            )
            continue

        rows = build_player_rows_from_index(frames[0]) if frames else []
        if not rows:
            logger.warning("PlayerIndex returned no usable rows for %s", season)
            log_ingestion(
                session, PLAYERS_SOURCE, season, STATUS_FAILED, detail="no rows returned"
            )
            continue

        count = upsert(session, Player, rows)
        written += count
        if season == current_season():
            logger.info("current rosters: %d players", replace_current_rosters(session, frames[0]))
        logger.info("Season %s: upserted %d players with positions", season, count)
        log_ingestion(
            session, PLAYERS_SOURCE, season, pulled_status(season), rows_ingested=count
        )

    return written


# ----------------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest NBA teams and players.")
    parser.add_argument(
        "--start-season",
        default=FIRST_INGESTED_SEASON,
        help=f"First season to pull positions for (default: {FIRST_INGESTED_SEASON})",
    )
    parser.add_argument(
        "--end-season",
        default=None,
        help="Last season to pull positions for (default: the current season)",
    )
    parser.add_argument(
        "--skip-teams", action="store_true", help="Leave the teams table untouched"
    )
    parser.add_argument(
        "--skip-players", action="store_true", help="Leave the players table untouched"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-pull seasons already marked successful in ingestion_log",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    seasons = season_range(args.start_season, args.end_season or current_season())

    ensure_tables()
    with session_scope() as session:
        if not args.skip_teams:
            ingest_teams(session, seasons)
        if not args.skip_players:
            ingest_players(session, seasons, force=args.force)

    logger.info("Reference ingestion complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
