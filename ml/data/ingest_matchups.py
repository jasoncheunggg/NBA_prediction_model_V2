"""Ingests tracked defender-vs-offensive-player matchups into `player_matchups`.

The source for the research hub's "who guards who" panel. This is the league's own
player-tracking record of who actually defended whom, so what it feeds may be shown
as observed -- unlike a position/height heuristic, which CLAUDE.md requires to be
labelled inferred wherever it surfaces.

Pulled **per season, not per game.** `LeagueSeasonMatchups` with every player/team
filter left empty returns the whole season's matchup pairs in one response: roughly
2 calls per season, ~20 for the entire 2017-18 -> present backfill. The same
reasoning as `ingest_box_scores.py`: `BoxScoreMatchupsV3` would give per-game grain
at one call per game (~11,000 calls, hours of wall clock that has to survive rate
limiting and a VPN being switched back on), and nothing currently specified needs
per-game matchups. The panel shows season-to-date history for an upcoming game,
which is exactly this grain.

**Coverage starts at 2017-18** (`FIRST_MATCHUP_SEASON`). Measured on 2026-07-29:
nothing real exists before it -- 2016-17 returns a 97-row fragment, which is not
partial coverage but an artefact, and ingesting it would put data in the table that
a reader would reasonably mistake for a thin season. Requesting an earlier season is
refused rather than silently returning nothing.

**This endpoint serves no playoff matchups, and that is the source's limit rather
than a bug here.** Established on 2026-08-06 by `diagnose_playoff_matchups.py`:
across 2023-24 and 2018-19, four playoff request variants (unfiltered, filtered by
defending team, filtered by defending player, and PerGame instead of Totals) all
returned zero rows, while the regular-season control in the same run returned
137,763 and 134,299. The probe corroborates itself from the other side too -- PlayIn
returned 985 rows for 2023-24 and zero for 2018-19, which is correct, since the
play-in tournament did not exist before 2020-21. Playoffs are therefore not
requested at all; asking every run would burn calls to relearn a known answer.

PlayIn *is* requested, from 2020-21 onward, matching `ingest_box_scores.py`. It is a
small number of rows but they are real games, and the raw layer covering one season
type in `player_game_stats` but not in `player_matchups` would be a difference no
reader could explain.

Foreign keys: matchup rows reference two players, and either may be missing from
`players` (the endpoint reaches players whose only appearances predate or fall
outside the box-score backfill). Missing ones are inserted first from the names in
the response, exactly as `ingest_box_scores.py` does -- one unknown player would
otherwise abort the whole season's upsert.

Usage (from the repo root; needs the VPN **off**, like all nba_api work):
    python -m ml.data.ingest_matchups
    python -m ml.data.ingest_matchups --start-season 2024-25
    python -m ml.data.ingest_matchups --start-season 2023-24 --end-season 2023-24 --force
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd
from nba_api.stats.endpoints.leagueseasonmatchups import LeagueSeasonMatchups
from sqlalchemy import select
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
from ml.data.utils.seasons import current_season, season_range
from app.models import Player, PlayerMatchup

logger = logging.getLogger(__name__)

LEAGUE_ID = "00"
MATCHUPS_SOURCE = "matchups"

#: Tracked matchup data begins here. 2016-17 returns a 97-row fragment that is not
#: real coverage; earlier seasons return nothing at all.
FIRST_MATCHUP_SEASON = "2017-18"

#: The season types this endpoint actually serves. "Playoffs" is deliberately absent
#: -- it answers with an empty result set for every season and request variant tried
#: (see the module docstring). Pre Season and All-Star are excluded as noise.
SEASON_TYPES: dict[str, str] = {
    "Regular Season": "regular",
    "PlayIn": "playin",
}

#: The play-in tournament began in 2020-21; earlier seasons correctly return nothing
#: for it. Same constant, same reason, as `ingest_box_scores.PLAY_IN_FIRST_SEASON_YEAR`.
PLAY_IN_FIRST_SEASON_YEAR = 2020

#: Source column -> our column. `MATCHUP_`-prefixed stats are what the offensive
#: player did *while this defender was on him*; `HELP_` stats are shots the defender
#: contested when he was not the primary matchup, which is a different fact.
INT_COLUMNS: dict[str, str] = {
    "GP": "games_played",
    "PLAYER_PTS": "player_points",
    "TEAM_PTS": "team_points",
    "MATCHUP_AST": "assists",
    "MATCHUP_TOV": "turnovers",
    "MATCHUP_BLK": "blocks",
    "MATCHUP_FGM": "field_goals_made",
    "MATCHUP_FGA": "field_goals_attempted",
    "MATCHUP_FG3M": "three_pointers_made",
    "MATCHUP_FG3A": "three_pointers_attempted",
    "MATCHUP_FTM": "free_throws_made",
    "MATCHUP_FTA": "free_throws_attempted",
    "SFL": "shooting_fouls",
    "HELP_BLK": "help_blocks",
    "HELP_FGM": "help_field_goals_made",
    "HELP_FGA": "help_field_goals_attempted",
}
FLOAT_COLUMNS: dict[str, str] = {
    "MATCHUP_MIN": "matchup_minutes",
    "PARTIAL_POSS": "partial_possessions",
    "MATCHUP_FG_PCT": "field_goal_pct",
    "MATCHUP_FG3_PCT": "three_point_pct",
    # Spelled `PERC` rather than `PCT` by the source, alone among these columns.
    "HELP_FG_PERC": "help_field_goal_pct",
}


def _to_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _to_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def parse_matchup_minutes(value: Any) -> float | None:
    """Matchup minutes as a float.

    This endpoint reports "MM:SS" where the box score log reports whole minutes, so
    the same defensive parsing applies: anything unrecognised returns None rather
    than a guess, since a wrong minutes value would distort every per-minute rate
    computed from it.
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


def build_matchup_rows(
    matchups: pd.DataFrame, season: str, season_type: str
) -> list[dict[str, Any]]:
    """Rows for `player_matchups` from a `LeagueSeasonMatchups` frame.

    `season` and `season_type` come from the request rather than the response: the
    response carries `SEASON_ID` in its own encoding, and the request is what the
    primary key and the resume key already agree on.
    """
    rows: list[dict[str, Any]] = []
    if matchups.empty:
        return rows

    for record in matchups.to_dict("records"):
        off_id, def_id = record.get("OFF_PLAYER_ID"), record.get("DEF_PLAYER_ID")
        if off_id is None or pd.isna(off_id) or def_id is None or pd.isna(def_id):
            continue

        row: dict[str, Any] = {
            "season": season,
            "season_type": season_type,
            "off_player_id": int(off_id),
            "def_player_id": int(def_id),
            "matchup_minutes": parse_matchup_minutes(record.get("MATCHUP_MIN")),
        }
        row.update(
            {column: _to_int(record.get(source)) for source, column in INT_COLUMNS.items()}
        )
        row.update(
            {
                column: _to_float(record.get(source))
                for source, column in FLOAT_COLUMNS.items()
                if column != "matchup_minutes"
            }
        )
        rows.append(row)
    return rows


def known_player_ids(session: Session) -> set[int]:
    return set(session.scalars(select(Player.player_id)))


def backfill_missing_players(
    session: Session, matchups: pd.DataFrame, existing: set[int]
) -> int:
    """Insert any player named in the matchups but missing from `players`.

    Both sides of the pair are checked. The names are in the response, so this is
    cheaper and more honest than dropping the rows, and without it a single unknown
    player would abort the season's upsert on a foreign key violation.
    """
    if matchups.empty:
        return 0

    new_players: dict[int, str] = {}
    for record in matchups.to_dict("records"):
        for id_column, name_column in (
            ("OFF_PLAYER_ID", "OFF_PLAYER_NAME"),
            ("DEF_PLAYER_ID", "DEF_PLAYER_NAME"),
        ):
            player_id = record.get(id_column)
            if player_id is None or pd.isna(player_id):
                continue
            player_id = int(player_id)
            if player_id in existing or player_id in new_players:
                continue
            name = str(record.get(name_column) or "").strip()
            if name:
                new_players[player_id] = name

    if not new_players:
        return 0

    logger.warning(
        "%d player(s) in the matchups were missing from `players`; inserting them",
        len(new_players),
    )
    upsert(
        session,
        Player,
        [
            {"player_id": player_id, "full_name": name, "position": None}
            for player_id, name in new_players.items()
        ],
    )
    existing.update(new_players)
    return len(new_players)


def ingest_season_type(
    session: Session, season: str, api_season_type: str, stored_season_type: str
) -> int:
    """Pull one (season, season type) of matchups. Returns rows written."""
    frames = call_endpoint(
        LeagueSeasonMatchups,
        league_id=LEAGUE_ID,
        season=season,
        season_type_playoffs=api_season_type,
        per_mode_simple="Totals",
    )
    matchups = frames[0] if frames else pd.DataFrame()
    label = f"{season} {api_season_type}"

    if matchups.empty:
        logger.warning("%s: the endpoint returned no matchup rows", label)
        return 0

    backfill_missing_players(session, matchups, known_player_ids(session))
    rows = build_matchup_rows(matchups, season, stored_season_type)
    written = upsert(session, PlayerMatchup, rows)
    logger.info("%s: upserted %d matchup rows", label, written)
    return written


def season_type_plan(season: str, *, include_play_in: bool) -> list[tuple[str, str]]:
    """The (api_season_type, stored_season_type) pairs to pull for one season.

    Playoffs are never in the plan -- the endpoint has none. Play-in only appears
    from 2020-21, the first season it existed.
    """
    plan = [("Regular Season", SEASON_TYPES["Regular Season"])]
    if include_play_in and int(season[:4]) >= PLAY_IN_FIRST_SEASON_YEAR:
        plan.append(("PlayIn", SEASON_TYPES["PlayIn"]))
    return plan


def ingest_matchups(
    session: Session,
    seasons: Sequence[str],
    *,
    include_play_in: bool = True,
    force: bool = False,
) -> int:
    """Ingest matchups for every requested season, resuming from `ingestion_log`."""
    too_early = [season for season in seasons if season < FIRST_MATCHUP_SEASON]
    if too_early:
        raise ValueError(
            f"Tracked matchup data starts at {FIRST_MATCHUP_SEASON}; refusing "
            f"{', '.join(too_early)}. 2016-17 returns a 97-row fragment that is an "
            "artefact rather than partial coverage, and earlier seasons return nothing."
        )

    already_done = set() if force else completed_keys(session, MATCHUPS_SOURCE)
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
                written = ingest_season_type(
                    session, season, api_season_type, stored_season_type
                )
            except NBAApiError as exc:
                logger.error("%s failed: %s", key, exc)
                log_ingestion(
                    session, MATCHUPS_SOURCE, key, STATUS_FAILED, detail=str(exc)[:500]
                )
                session.commit()
                continue

            if written == 0 and stored_season_type == "playin" and season >= current_season():
                # Expected until April. Not logged at all, so it is simply asked again.
                logger.info("%s: no play-in games yet", key)
                continue

            if written == 0:
                # A unit that produced nothing is not a completed unit. Recording it
                # as a success would let the resume logic skip it forever, so a
                # wrong request (a parameter this endpoint rejects, say) would be
                # indistinguishable from a season that genuinely has no data -- and
                # the first re-run would bury the evidence. Marked failed so it is
                # retried and stays visible; the cost of being wrong in this
                # direction is a handful of repeated calls.
                logger.error(
                    "%s: the endpoint returned no rows -- recorded as failed so it "
                    "is retried, not skipped",
                    key,
                )
                log_ingestion(
                    session,
                    MATCHUPS_SOURCE,
                    key,
                    STATUS_FAILED,
                    rows_ingested=0,
                    detail="endpoint returned no rows",
                )
                session.commit()
                continue

            total += written
            log_ingestion(
                session,
                MATCHUPS_SOURCE,
                key,
                pulled_status(season),
                rows_ingested=written,
                detail=f"matchup_rows={written}",
            )
            # Commit per season type so an interrupted backfill keeps what it got.
            session.commit()

    return total


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest tracked defender-vs-offensive-player matchups."
    )
    parser.add_argument(
        "--start-season",
        default=FIRST_MATCHUP_SEASON,
        help=f"First season to ingest (default: {FIRST_MATCHUP_SEASON}, the first "
        "season with real tracking coverage)",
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
        help="Skip play-in tournament matchups (2020-21 onward)",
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

    logger.info("Ingesting tracked matchups for %d season(s)", len(seasons))
    ensure_tables()
    with session_scope() as session:
        written = ingest_matchups(
            session, seasons, include_play_in=args.include_play_in, force=args.force
        )

    logger.info("Matchup ingestion complete: %d rows", written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
