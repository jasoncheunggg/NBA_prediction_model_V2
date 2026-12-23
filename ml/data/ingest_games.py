"""Ingests season schedules and results into the `games` table.

Source is the `LeagueGameLog` endpoint, one call per (season, season type). That is
~50 calls for the full 2004-05 -> present backfill, which is why this script runs in
minutes rather than the hours `ingest_box_scores.py` will need. `LeagueGameLog` is
preferred over `LeagueGameFinder` because it is NBA-only -- the finder also returns
G-League and international fixtures whose team ids would not resolve against
`teams`.

The endpoint returns *two rows per game*, one per team, with the home/away
relationship encoded in the MATCHUP string ("LAL vs. BOS" = home, "LAL @ BOS" =
away). `build_game_rows()` pivots those pairs into the single home/away row the
schema stores, so nothing downstream has to re-derive which side was at home.

**Games in progress DO come back** (seen 2026-12-23: a half-time score with WL null),
so `drop_unfinished` removes them; storing one would record a half-time score as final.

Resumability: each (season, season type) is logged in `ingestion_log` and skipped
on re-run unless `--force` is passed.

Usage (from the repo root, after ingest_reference.py):
    python -m ml.data.ingest_games
    python -m ml.data.ingest_games --start-season 2004-05 --end-season 2025-26
    python -m ml.data.ingest_games --start-season 2023-24 --force
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any

import pandas as pd
from nba_api.stats.endpoints.boxscoresummaryv3 import BoxScoreSummaryV3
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
from ml.data.neutral_sites import is_declared_neutral
from ml.data.utils.nba_api_client import NBAApiError, call_endpoint
from ml.data.utils.seasons import (
    FIRST_INGESTED_SEASON,
    current_season,
    nba_today,
    parse_season,
    season_range,
)
from app.models import Game, Team

logger = logging.getLogger(__name__)

LEAGUE_ID = "00"
GAMES_SOURCE = "games"

HOME_MATCHUP_TOKEN = " vs. "
AWAY_MATCHUP_TOKEN = " @ "

# nba_api's SeasonType value -> the value stored in games.season_type.
SEASON_TYPES: dict[str, str] = {
    "Regular Season": "regular",
    "Playoffs": "playoff",
    "PlayIn": "playin",
}

# The play-in tournament started in the 2020-21 season; asking for it earlier is a
# wasted call.
PLAY_IN_FIRST_SEASON = "2020-21"
PLAY_IN_API_TYPE = "PlayIn"


def _to_int(value: Any) -> int | None:
    """Coerce an API cell to int, returning None for blanks/NaN."""
    if value is None or pd.isna(value):
        return None
    return int(value)


def is_cancelled(home_score: int | None, away_score: int | None) -> bool:
    """Was this game scheduled but never played?

    The source reports a cancelled game as a 0-0 result with no box score, rather
    than omitting it. No NBA game has ever finished 0-0 -- the lowest final score in
    the ingested range is in the fifties -- so a 0-0 pair is an unambiguous marker.
    """
    return home_score == 0 and away_score == 0


def drop_unfinished(game_log: pd.DataFrame) -> pd.DataFrame:
    """Remove games without a winner yet. 0-0 rows are kept only when old: that is how
    the source reports a cancelled game, but also how a game looks at tip-off."""
    if game_log.empty or "WL" not in game_log.columns:
        return game_log
    undecided = game_log["WL"].isna() | (game_log["WL"].astype(str).str.strip() == "")
    recent = pd.to_datetime(game_log["GAME_DATE"]).dt.date >= nba_today() - timedelta(days=2)
    scored = game_log["PTS"].fillna(0) > 0
    unfinished = set(game_log.loc[undecided & (recent | scored), "GAME_ID"])
    if unfinished:
        logger.info("ignoring %d unfinished game(s): %s", len(unfinished), sorted(unfinished))
    return game_log[~game_log["GAME_ID"].isin(unfinished)]


def resolve_neutral_site_teams(game_id: str) -> tuple[int, int] | None:
    """Look up (home_team_id, away_team_id) for a game the MATCHUP text can't settle.

    Used only for neutral-site games, which are a handful per season, so the extra
    per-game call costs nothing in practice. Returns None if the lookup fails, which
    the caller treats as "skip and report" rather than guessing.
    """
    try:
        frames = call_endpoint(BoxScoreSummaryV3, game_id=game_id)
    except NBAApiError as exc:
        logger.warning("Could not resolve neutral-site game %s: %s", game_id, exc)
        return None

    for frame in frames:
        if {"homeTeamId", "awayTeamId"} <= set(frame.columns) and not frame.empty:
            record = frame.iloc[0]
            return int(record["homeTeamId"]), int(record["awayTeamId"])

    logger.warning("Game summary for %s had no home/away team ids", game_id)
    return None


def build_game_rows(
    game_log: pd.DataFrame,
    season: str,
    season_type: str,
    resolve_neutral: Callable[[str], tuple[int, int] | None] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pivot `LeagueGameLog`'s two-rows-per-game format into one row per game.

    Normally one team's MATCHUP reads "LAL vs. BOS" (home) and the other "BOS @ LAL"
    (away). At a neutral site -- Mexico City, Paris, the NBA Cup knockout rounds in
    Las Vegas -- the API marks *both* teams with "@", because neither is playing at
    home. Those games are real regular-season games and must not be dropped.

    Row order does not identify the designated home team in that case (checked
    against the 2025 Paris Games, where the same team appears first in both
    fixtures), so `resolve_neutral` is called to settle it authoritatively. When no
    resolver is supplied, neutral games are reported as skipped rather than guessed.

    Returns:
        (rows, skipped_game_ids). Anything that can't be resolved is skipped and
        reported rather than guessed at -- the caller logs it, so a malformed game is
        visible instead of silently missing.
    """
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []

    if game_log.empty:
        return rows, skipped

    for raw_game_id, group in game_log.groupby("GAME_ID", sort=True):
        game_id = str(raw_game_id)
        matchups = group["MATCHUP"].astype(str)
        home = group[matchups.str.contains(HOME_MATCHUP_TOKEN, regex=False)]
        away = group[matchups.str.contains(AWAY_MATCHUP_TOKEN, regex=False)]

        if len(home) == 1 and len(away) == 1:
            home_row, away_row, neutral_site = home.iloc[0], away.iloc[0], False
        elif len(group) == 2 and len(home) == 0 and len(away) == 2:
            resolved = resolve_neutral(game_id) if resolve_neutral else None
            if resolved is None:
                skipped.append(game_id)
                continue
            home_team_id, away_team_id = resolved
            by_team = {int(row["TEAM_ID"]): row for _, row in group.iterrows()}
            if home_team_id not in by_team or away_team_id not in by_team:
                logger.warning(
                    "Neutral-site game %s resolved to teams %s/%s, which are not the "
                    "two teams in the game log",
                    game_id,
                    home_team_id,
                    away_team_id,
                )
                skipped.append(game_id)
                continue
            home_row = by_team[home_team_id]
            away_row = by_team[away_team_id]
            neutral_site = True
        else:
            skipped.append(game_id)
            continue

        home_score = _to_int(home_row["PTS"])
        away_score = _to_int(away_row["PTS"])
        game_date = pd.to_datetime(home_row["GAME_DATE"]).date()

        # Detection above only sees games the feed gives no home designation at all,
        # which it started doing in 2024-25. Known neutral sites from earlier seasons
        # -- the 2020 bubble, the Global Games -- are declared instead. Either source
        # saying "neutral" is enough; re-running ingestion must not undo a declared
        # flag, which an upsert would otherwise do by writing False over True.
        neutral_site = neutral_site or is_declared_neutral(game_id, season, game_date)

        rows.append(
            {
                "game_id": game_id,
                "season": season,
                "game_date": game_date,
                "season_type": season_type,
                "home_team_id": int(home_row["TEAM_ID"]),
                "away_team_id": int(away_row["TEAM_ID"]),
                "home_score": home_score,
                "away_score": away_score,
                "neutral_site": neutral_site,
                "cancelled": is_cancelled(home_score, away_score),
            }
        )

    return rows, skipped


def season_type_plan(season: str, *, include_play_in: bool) -> list[tuple[str, str]]:
    """The (api_season_type, stored_season_type) pairs to pull for one season."""
    plan = [
        ("Regular Season", SEASON_TYPES["Regular Season"]),
        ("Playoffs", SEASON_TYPES["Playoffs"]),
    ]
    if include_play_in and parse_season(season) >= parse_season(PLAY_IN_FIRST_SEASON):
        plan.append((PLAY_IN_API_TYPE, SEASON_TYPES[PLAY_IN_API_TYPE]))
    return plan


def ingest_season_type(
    session: Session, season: str, api_season_type: str, stored_season_type: str
) -> tuple[int, int, list[str]]:
    """Pull and upsert one (season, season type).

    Returns (rows_written, games_returned_by_api, skipped_game_ids). The API count is
    returned alongside the written count so the caller can record both: if they ever
    disagree, the gap is this pipeline dropping games, not the source omitting them.
    """
    frames = call_endpoint(
        LeagueGameLog,
        season=season,
        season_type_all_star=api_season_type,
        player_or_team_abbreviation="T",
        league_id=LEAGUE_ID,
    )
    game_log = frames[0] if frames else pd.DataFrame()
    game_log = drop_unfinished(game_log)
    returned = int(game_log["GAME_ID"].nunique()) if not game_log.empty else 0

    rows, skipped = build_game_rows(
        game_log, season, stored_season_type, resolve_neutral=resolve_neutral_site_teams
    )
    neutral_count = sum(1 for row in rows if row["neutral_site"])
    if neutral_count:
        logger.info(
            "%s %s: %d neutral-site game(s) resolved", season, api_season_type, neutral_count
        )
    if skipped:
        preview = ", ".join(skipped[:10]) + ("..." if len(skipped) > 10 else "")
        logger.warning(
            "%s %s: skipped %d game(s) without exactly one home and one away row: %s",
            season,
            api_season_type,
            len(skipped),
            preview,
        )

    written = upsert(session, Game, rows)
    logger.info(
        "%s %s: upserted %d games (API returned %d)",
        season,
        api_season_type,
        written,
        returned,
    )
    return written, returned, skipped


def assert_teams_present(session: Session) -> None:
    """Fail fast if the reference tables haven't been ingested.

    `games` has foreign keys onto `teams`, so running this script first would fail
    mid-insert with a constraint error that doesn't explain itself.
    """
    team_count = session.scalar(select(func.count()).select_from(Team)) or 0
    if team_count == 0:
        raise RuntimeError(
            "The teams table is empty -- run `python -m ml.data.ingest_reference` "
            "before ingesting games."
        )


def ingest_games(
    session: Session,
    seasons: Sequence[str],
    *,
    include_play_in: bool = True,
    force: bool = False,
) -> int:
    """Ingest every requested season, resuming from `ingestion_log`."""
    assert_teams_present(session)
    already_done = set() if force else completed_keys(session, GAMES_SOURCE)
    total = 0

    for season in seasons:
        for api_season_type, stored_season_type in season_type_plan(
            season, include_play_in=include_play_in
        ):
            key = f"{season}:{stored_season_type}"
            if key in already_done:
                logger.info("%s already ingested, skipping (use --force to redo)", key)
                continue

            try:
                written, returned, skipped = ingest_season_type(
                    session, season, api_season_type, stored_season_type
                )
            except NBAApiError as exc:
                # Log and continue: one bad season shouldn't abandon a 22-season
                # backfill, and the failure is recorded for a targeted re-run.
                logger.error("%s failed: %s", key, exc)
                log_ingestion(
                    session, GAMES_SOURCE, key, STATUS_FAILED, detail=str(exc)[:500]
                )
                session.commit()
                continue

            if returned == 0:
                # Playoffs before April, say. An empty unit is not a completed one.
                logger.info("%s: no games yet", key)
                continue

            total += written
            # Recorded even on success: a season that validates short later can be
            # traced back to whether the API returned the games at all.
            detail = f"api_returned={returned}"
            if skipped:
                detail += f" skipped={','.join(skipped[:20])}"
            log_ingestion(
                session,
                GAMES_SOURCE,
                key,
                pulled_status(season),
                rows_ingested=written,
                detail=detail,
            )
            # Commit per season type so an interrupted backfill keeps what it got.
            session.commit()

    return total


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest NBA season schedules and results."
    )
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

    logger.info("Ingesting %d season(s): %s -> %s", len(seasons), seasons[0], seasons[-1])
    ensure_tables()
    with session_scope() as session:
        total = ingest_games(
            session,
            seasons,
            include_play_in=args.include_play_in,
            force=args.force,
        )

    logger.info("Game ingestion complete: %d rows written", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
