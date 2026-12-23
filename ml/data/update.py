"""Daily catch-up: everything that needs stats.nba.com, in one VPN-off batch.

    python -m ml.data.update                 # VPN OFF. Safe to stop and re-run.
    python -m ml.data.ingest_injuries --start-date 2026-12-20   # VPN on or off

The current season is always re-pulled (a handful of season-level calls, which also
picks up the league's stat corrections). Only starters cost one call per new game.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from sqlalchemy import text

from ml.data.ingest_box_scores import ingest_box_scores
from ml.data.ingest_games import ingest_games
from ml.data.ingest_matchups import ingest_matchups
from ml.data.ingest_reference import ingest_players
from ml.data.ingest_schedule import ingest_schedule
from ml.data.ingest_starters import ingest_starters
from ml.data.utils.db import ensure_tables, session_scope
from ml.data.utils.nba_api_client import NBAApiError, check_connectivity
from ml.data.utils.seasons import current_season, nba_today

logger = logging.getLogger("update")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    check_connectivity()
    ensure_tables()
    seasons = [current_season()]
    schedule_ok = True
    with session_scope() as session:
        try:
            ingest_schedule(session)
        except NBAApiError as exc:  # keep the cached schedule, still fetch the results
            logger.error("schedule failed, re-run to retry: %s", exc)
            schedule_ok = False
        ingest_players(session, seasons, force=False)
        session.commit()
        ingest_games(session, seasons)
        ingest_box_scores(session, seasons)
        ingest_matchups(session, seasons)
        ingest_starters(session, seasons)
        failed = session.execute(
            text(
                "SELECT source, key FROM ingestion_log WHERE status = 'failed' "
                "AND updated_at > now() - interval '1 hour' AND source <> 'injuries' "
                # No play-in before April: an empty answer is expected, not a failure.
                "AND NOT (source = 'matchups' AND key LIKE '%playin') "
                # Starters appear a little after the final whistle; the next run gets them.
                "AND NOT (source = 'starters' AND key IN "
                "         (SELECT game_id FROM games WHERE game_date >= :yesterday))"
            ),
            {"yesterday": nba_today() - timedelta(days=1)},
        ).all()
        latest = session.scalar(text("SELECT max(game_date) FROM games WHERE NOT cancelled"))
    logger.info("latest finished game in the DB: %s", latest)
    if failed:
        logger.error("%d unit(s) failed, re-run to retry: %s", len(failed), failed[:10])
        return 1
    if not schedule_ok:
        return 1
    logger.info("nba_api batch complete. The VPN can go back on.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
