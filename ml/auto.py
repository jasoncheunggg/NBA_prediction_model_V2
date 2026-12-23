"""Decides what is out of date and fetches only that. Started by the app every few minutes.

    .venv/bin/python -m ml.auto

A separate process on purpose: page requests never wait for, or fail because of,
stats.nba.com. Most runs find nothing to do and make no nba_api call at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import text
from sqlalchemy.orm import Session

from ml import daily
from ml.data.ingest_games import ingest_games
from ml.data.ingest_odds import api_key, ingest_odds
from ml.data.ingest_starters import ingest_starters
from ml.data.utils.db import ensure_tables, session_scope, update_lock
from ml.data.utils.nba_api_client import NBAApiError, check_connectivity
from ml.data.utils.seasons import current_season, nba_now

logger = logging.getLogger("auto")

#: A game is not worth asking about before this long after tip-off.
GAME_LENGTH = timedelta(hours=2, minutes=10)
#: Stop asking after this. A game still missing was postponed; the daily run sorts it out.
GIVE_UP = timedelta(hours=12)
#: Schedule, rosters and the league's stat corrections, even on days without games.
FULL_EVERY = timedelta(hours=12)
#: A full run that keeps failing (one box score that never arrives) is not repeated sooner.
RETRY_FULL = timedelta(hours=1)
INJURIES_EVERY = timedelta(minutes=30)


@dataclass
class State:
    now: datetime
    last_full: datetime | None  # last completed full update
    last_attempt: datetime | None  # last full update that reached the API, failed or not
    last_report: datetime | None  # newest injury report stored
    awaited: int  # games that should be over but are not in the DB
    no_box_score: int  # recent finished games without player stats
    no_starters: int  # recent finished games whose starters are not published yet
    games_ahead: bool  # a game today has yet to tip off


def decide(s: State) -> set[str]:
    """What to do now: any of "full", "check_games", "starters", "injuries"."""
    due = s.last_full is None or s.now - s.last_full >= FULL_EVERY or s.no_box_score > 0
    if due and (s.last_attempt is None or s.now - s.last_attempt >= RETRY_FULL):
        return {"full"}  # includes injuries
    todo = set()
    if s.awaited:
        todo.add("check_games")
    if s.no_starters:
        todo.add("starters")
    if s.games_ahead and (s.last_report is None or s.now - s.last_report >= INJURIES_EVERY):
        todo.add("injuries")
    return todo


def read_state(session: Session) -> State:
    now = nba_now()
    row = session.execute(
        text(
            """
            SELECT (SELECT updated_at AT TIME ZONE 'America/New_York' FROM ingestion_log
                     WHERE source = 'auto' AND key = 'full') AS last_full,
                   (SELECT updated_at AT TIME ZONE 'America/New_York' FROM ingestion_log
                     WHERE source = 'auto' AND key = 'full_attempt') AS last_attempt,
                   (SELECT max(report_timestamp) FROM injury_report_entries) AS last_report,
                   (SELECT count(*) FROM scheduled_games s
                     WHERE s.tipoff_et BETWEEN :oldest AND :over
                       AND NOT EXISTS (SELECT 1 FROM games g WHERE g.game_id = s.game_id)
                   ) AS awaited,
                   (SELECT count(*) FROM games g
                     WHERE g.game_date >= :recent AND NOT g.cancelled
                       AND NOT EXISTS (SELECT 1 FROM player_game_stats p
                                        WHERE p.game_id = g.game_id)
                   ) AS no_box_score,
                   (SELECT count(*) FROM games g
                     WHERE g.game_date >= :recent AND NOT g.cancelled
                       AND NOT EXISTS (SELECT 1 FROM player_game_stats p
                                        WHERE p.game_id = g.game_id AND p.started)
                   ) AS no_starters,
                   EXISTS (SELECT 1 FROM scheduled_games
                            WHERE game_date = :today AND tipoff_et > :now) AS games_ahead
            """
        ),
        {"now": now, "today": now.date(), "over": now - GAME_LENGTH, "oldest": now - GIVE_UP,
         "recent": now.date() - timedelta(days=3)},
    ).mappings().one()
    return State(now=now, **row)


def new_games() -> bool:
    """A cheap look (3 calls) at whether any awaited game has finished."""
    check_connectivity()
    count = text("SELECT count(*) FROM games")
    with session_scope() as session:
        before = session.scalar(count)
        ingest_games(session, [current_season()])
        # It logs a failed call and carries on; here that must not pass for "no news".
        failed = session.scalar(
            text(
                "SELECT detail FROM ingestion_log WHERE source = 'games' AND status = 'failed' "
                "AND updated_at > now() - interval '10 minutes' LIMIT 1"
            )
        )
        if failed:
            raise NBAApiError(failed)
        return session.scalar(count) > before


def update() -> int:
    with session_scope() as session:
        todo = decide(read_state(session))
    problem = ""
    if "check_games" in todo:
        try:
            if new_games():
                todo = {"full"}
        except (NBAApiError, SystemExit) as exc:  # still refresh injuries below
            problem = str(exc)
    if "full" in todo:
        return daily.update_all(injuries_only=False)
    if "starters" in todo and not problem:
        # The league publishes these a little after the final whistle. One call per
        # game, so just ask again next time if they are still missing.
        try:
            check_connectivity()
            with session_scope() as session:
                ingest_starters(session, [current_season()])
        except SystemExit as exc:
            problem = str(exc)
    if "injuries" in todo:
        daily.update_all(injuries_only=True)
    logger.info("done: %s", ", ".join(sorted(todo)) or "nothing to update")
    if problem:
        logger.error("%s", problem)
        return 1
    return 0


def collect_odds() -> None:
    """Closing prices of finished games. Asks for nothing when there are none waiting."""
    if (key := api_key()) is None:
        return
    try:
        with session_scope() as session:
            ingest_odds(session, key)
    except Exception as exc:  # never print the request: its headers hold the key
        logger.error("odds not collected: %s", type(exc).__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    ensure_tables()
    with update_lock(wait=False) as mine:
        if not mine:
            logger.info("another update is already running")
            return 0
        try:
            return update()
        finally:  # another website, so it can work when stats.nba.com does not
            collect_odds()


if __name__ == "__main__":
    raise SystemExit(main())
