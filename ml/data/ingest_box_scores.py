"""Ingests team and player box scores into `team_game_stats` / `player_game_stats`.

Pulled **per season, not per game.** `LeagueGameLog` returns full box score columns
for an entire season in one response -- team rows with `PlayerOrTeam="T"`, player
rows with `PlayerOrTeam="P"`. That is 2 calls per (season, season type), roughly 100
calls for the whole 2004-05 -> present backfill, instead of the ~27,000 per-game
calls the Week 2 doc anticipated.

Why this matters beyond speed: 27,000 sequential calls is hours of wall clock time
that has to survive rate limiting, timeouts and (here) a VPN being switched off. 100
calls is minutes. The per-game `BoxScoreTraditionalV3` endpoint returns more detail
(starter/bench, per-period splits) but nothing the Week 2 schema actually stores, so
paying 270x the API cost for it would buy nothing.

The trade-off, stated plainly: this endpoint reports only players who appeared. A
did-not-play produces no row at all, rather than a row of zeros. That is the correct
representation for raw storage -- "did not appear" is not the same fact as "appeared
and scored nothing" -- but Week 5's injury work will need a separate source for who
was *available* and didn't play.

Foreign keys: any player id seen here that is missing from `players` is inserted
first, using the name from the game log. Without that, one unknown player would
abort the whole season's upsert on a foreign key violation.

Usage (from the repo root, after ingest_games.py):
    python -m ml.data.ingest_box_scores --start-season 2004-05 --end-season 2004-05
    python -m ml.data.ingest_box_scores
    python -m ml.data.ingest_box_scores --start-season 2023-24 --force
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd
from nba_api.stats.endpoints.leaguegamelog import LeagueGameLog
from sqlalchemy import func, select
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
from app.models import Game, Player, PlayerGameStats, TeamGameStats

logger = logging.getLogger(__name__)

LEAGUE_ID = "00"
BOX_SCORES_SOURCE = "box_scores"

SEASON_TYPES: dict[str, str] = {
    "Regular Season": "regular",
    "Playoffs": "playoff",
    "PlayIn": "playin",
}
PLAY_IN_FIRST_SEASON_YEAR = 2020

# Source column -> our column. Shared by both tables; the API uses identical stat
# names for team and player rows.
STAT_COLUMNS: dict[str, str] = {
    "PTS": "points",
    "OREB": "offensive_rebounds",
    "DREB": "defensive_rebounds",
    "REB": "rebounds",
    "AST": "assists",
    "STL": "steals",
    "BLK": "blocks",
    "TOV": "turnovers",
    "PF": "personal_fouls",
    "FGM": "field_goals_made",
    "FGA": "field_goals_attempted",
    "FG3M": "three_pointers_made",
    "FG3A": "three_pointers_attempted",
    "FTM": "free_throws_made",
    "FTA": "free_throws_attempted",
}
PCT_COLUMNS: dict[str, str] = {
    "FG_PCT": "field_goal_pct",
    "FG3_PCT": "three_point_pct",
    "FT_PCT": "free_throw_pct",
}


def _to_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _to_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def parse_minutes(value: Any) -> float | None:
    """Minutes as a float.

    The source is inconsistent: whole minutes in some seasons, "MM:SS" in others,
    and occasionally "MM:SS.ss". Anything unrecognised returns None rather than
    guessing, since a wrong minutes value would quietly distort per-minute rates.
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None
    if ":" not in text:
        try:
            return float(text)
        except ValueError:
            return None

    minutes, _, seconds = text.partition(":")
    try:
        return int(minutes) + float(seconds) / 60.0
    except ValueError:
        return None


def _stat_fields(record: dict[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {
        column: _to_int(record.get(source)) for source, column in STAT_COLUMNS.items()
    }
    fields.update(
        {column: _to_float(record.get(source)) for source, column in PCT_COLUMNS.items()}
    )
    fields["plus_minus"] = _to_float(record.get("PLUS_MINUS"))
    return fields


def build_team_stat_rows(game_log: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows for `team_game_stats` from a team-mode `LeagueGameLog` frame."""
    rows: list[dict[str, Any]] = []
    if game_log.empty:
        return rows

    for record in game_log.to_dict("records"):
        game_id, team_id = record.get("GAME_ID"), record.get("TEAM_ID")
        if game_id is None or team_id is None or pd.isna(team_id):
            continue
        rows.append(
            {"game_id": str(game_id), "team_id": int(team_id), **_stat_fields(record)}
        )
    return rows


def build_player_stat_rows(game_log: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows for `player_game_stats` from a player-mode `LeagueGameLog` frame."""
    rows: list[dict[str, Any]] = []
    if game_log.empty:
        return rows

    for record in game_log.to_dict("records"):
        game_id = record.get("GAME_ID")
        player_id, team_id = record.get("PLAYER_ID"), record.get("TEAM_ID")
        if (
            game_id is None
            or player_id is None
            or pd.isna(player_id)
            or team_id is None
            or pd.isna(team_id)
        ):
            continue
        rows.append(
            {
                "game_id": str(game_id),
                "player_id": int(player_id),
                "team_id": int(team_id),
                "minutes": parse_minutes(record.get("MIN")),
                **_stat_fields(record),
            }
        )
    return rows


def known_player_ids(session: Session) -> set[int]:
    return set(session.scalars(select(Player.player_id)))


def known_game_ids(session: Session, season: str, season_type: str) -> set[str]:
    return set(
        session.scalars(
            select(Game.game_id).where(
                Game.season == season, Game.season_type == season_type
            )
        )
    )


def backfill_missing_players(
    session: Session, game_log: pd.DataFrame, existing: set[int]
) -> int:
    """Insert any player appearing in the log but missing from `players`.

    Cheaper and more honest than dropping their stat rows: the name is right there in
    the log, and a missing reference row would otherwise abort the season's upsert.
    """
    if game_log.empty:
        return 0

    new_players: dict[int, str] = {}
    for record in game_log.to_dict("records"):
        player_id = record.get("PLAYER_ID")
        if player_id is None or pd.isna(player_id):
            continue
        player_id = int(player_id)
        if player_id in existing or player_id in new_players:
            continue
        name = str(record.get("PLAYER_NAME") or "").strip()
        if name:
            new_players[player_id] = name

    if not new_players:
        return 0

    logger.warning(
        "%d player(s) in the box scores were missing from `players`; inserting them",
        len(new_players),
    )
    rows = [
        {"player_id": player_id, "full_name": name, "position": None}
        for player_id, name in new_players.items()
    ]
    upsert(session, Player, rows)
    existing.update(new_players)
    return len(rows)


def drop_rows_for_unknown_games(
    rows: list[dict[str, Any]], valid_game_ids: set[str], label: str
) -> list[dict[str, Any]]:
    """Discard stat rows whose game isn't in `games`, reporting what was dropped.

    This happens when box scores are ingested for a season whose schedule was never
    pulled, or for a game the schedule ingest skipped. Reported loudly because it
    means the two tables disagree about what exists.
    """
    kept = [row for row in rows if row["game_id"] in valid_game_ids]
    dropped = len(rows) - len(kept)
    if dropped:
        missing = sorted({row["game_id"] for row in rows if row["game_id"] not in valid_game_ids})
        preview = ", ".join(missing[:10]) + ("..." if len(missing) > 10 else "")
        logger.warning(
            "%s: dropped %d row(s) across %d game(s) not present in `games`: %s",
            label,
            dropped,
            len(missing),
            preview,
        )
    return kept


def ingest_season_type(
    session: Session, season: str, api_season_type: str, stored_season_type: str
) -> tuple[int, int]:
    """Pull team and player box scores for one (season, season type).

    Returns (team_rows_written, player_rows_written).
    """
    valid_game_ids = known_game_ids(session, season, stored_season_type)
    if not valid_game_ids:
        logger.warning(
            "%s %s: no games in the schedule table; run ingest_games.py first",
            season,
            api_season_type,
        )

    common = {
        "season": season,
        "season_type_all_star": api_season_type,
        "league_id": LEAGUE_ID,
    }
    label = f"{season} {api_season_type}"

    team_frames = call_endpoint(
        LeagueGameLog, player_or_team_abbreviation="T", **common
    )
    team_rows = build_team_stat_rows(team_frames[0] if team_frames else pd.DataFrame())
    team_rows = drop_rows_for_unknown_games(team_rows, valid_game_ids, f"{label} teams")
    team_written = upsert(session, TeamGameStats, team_rows)

    player_frames = call_endpoint(
        LeagueGameLog, player_or_team_abbreviation="P", **common
    )
    player_log = player_frames[0] if player_frames else pd.DataFrame()
    backfill_missing_players(session, player_log, known_player_ids(session))

    player_rows = build_player_stat_rows(player_log)
    player_rows = drop_rows_for_unknown_games(
        player_rows, valid_game_ids, f"{label} players"
    )
    player_written = upsert(session, PlayerGameStats, player_rows)

    logger.info(
        "%s: upserted %d team rows and %d player rows",
        label,
        team_written,
        player_written,
    )
    return team_written, player_written


def season_type_plan(season: str, *, include_play_in: bool) -> list[tuple[str, str]]:
    """The (api_season_type, stored_season_type) pairs to pull for one season."""
    plan = [
        ("Regular Season", SEASON_TYPES["Regular Season"]),
        ("Playoffs", SEASON_TYPES["Playoffs"]),
    ]
    if include_play_in and int(season[:4]) >= PLAY_IN_FIRST_SEASON_YEAR:
        plan.append(("PlayIn", SEASON_TYPES["PlayIn"]))
    return plan


def ingest_box_scores(
    session: Session,
    seasons: Sequence[str],
    *,
    include_play_in: bool = True,
    force: bool = False,
) -> tuple[int, int]:
    """Ingest box scores for every requested season, resuming from `ingestion_log`."""
    if (session.scalar(select(func.count()).select_from(Game)) or 0) == 0:
        raise RuntimeError(
            "The games table is empty -- run `python -m ml.data.ingest_games` "
            "before ingesting box scores."
        )

    already_done = set() if force else completed_keys(session, BOX_SCORES_SOURCE)
    totals = [0, 0]

    for season in seasons:
        for api_season_type, stored_season_type in season_type_plan(
            season, include_play_in=include_play_in
        ):
            key = f"{season}:{stored_season_type}"
            if key in already_done:
                logger.info("%s already ingested, skipping (use --force to redo)", key)
                continue

            try:
                team_written, player_written = ingest_season_type(
                    session, season, api_season_type, stored_season_type
                )
            except NBAApiError as exc:
                logger.error("%s failed: %s", key, exc)
                log_ingestion(
                    session, BOX_SCORES_SOURCE, key, STATUS_FAILED, detail=str(exc)[:500]
                )
                session.commit()
                continue

            if team_written == 0 and player_written == 0:
                logger.info("%s: no box scores yet", key)
                continue

            totals[0] += team_written
            totals[1] += player_written
            log_ingestion(
                session,
                BOX_SCORES_SOURCE,
                key,
                pulled_status(season),
                rows_ingested=team_written + player_written,
                detail=f"team_rows={team_written} player_rows={player_written}",
            )
            # Commit per season type so an interrupted backfill keeps what it got.
            session.commit()

    return totals[0], totals[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest NBA team and player box scores.")
    parser.add_argument(
        "--start-season",
        default=FIRST_INGESTED_SEASON,
        help=f"First season to ingest (default: {FIRST_INGESTED_SEASON})",
    )
    parser.add_argument(
        "--end-season",
        default=None,
        help="Last season to ingest (default: the current season)",
    )
    parser.add_argument(
        "--no-play-in",
        dest="include_play_in",
        action="store_false",
        help="Skip play-in tournament games (2020-21 onward)",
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

    logger.info("Ingesting box scores for %d season(s)", len(seasons))
    ensure_tables()
    with session_scope() as session:
        team_rows, player_rows = ingest_box_scores(
            session, seasons, include_play_in=args.include_play_in, force=args.force
        )

    logger.info(
        "Box score ingestion complete: %d team rows, %d player rows",
        team_rows,
        player_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
