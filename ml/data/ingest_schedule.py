"""Caches the current season's schedule in `scheduled_games` (one nba_api call).

Runs in the same VPN-off batch as the daily ingestion, and covers the whole season, so
the app still knows tonight's games if the batch was last run days ago.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from nba_api.stats.endpoints.scheduleleaguev2 import ScheduleLeagueV2
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.models import ScheduledGame
from ml.data.utils.db import upsert
from ml.data.utils.nba_api_client import call_endpoint
from ml.data.utils.seasons import current_season

logger = logging.getLogger(__name__)

#: Regular season, playoffs, play-in. Leaves out pre-season (001), All-Star (003) and the
#: Cup final (006), which does not count and never reaches `games`.
GAME_ID_PREFIXES = ("002", "004", "005")


def build_schedule_rows(schedule: pd.DataFrame, season: str) -> list[dict[str, Any]]:
    """Rows for `scheduled_games`. Games whose teams are not decided yet are left out,
    as are postponed ones."""
    now = datetime.now(timezone.utc)
    rows = []
    for r in schedule.to_dict("records"):
        if not str(r["gameId"]).startswith(GAME_ID_PREFIXES):
            continue
        if not r["homeTeam_teamId"] or not r["awayTeam_teamId"]:
            continue
        if str(r.get("postponedStatus") or "N") == "Y":
            continue
        # "...Est" values are New York wall-clock despite their trailing "Z".
        tipoff = pd.to_datetime(str(r["gameDateTimeEst"]).rstrip("Z"), errors="coerce")
        text = str(r.get("gameStatusText") or "")
        rows.append(
            {
                "game_id": str(r["gameId"]),
                "season": season,
                "game_date": pd.to_datetime(str(r["gameDateEst"]).rstrip("Z")).date(),
                "tipoff_et": None if pd.isna(tipoff) or "TBD" in text else tipoff.to_pydatetime(),
                "home_team_id": int(r["homeTeam_teamId"]),
                "away_team_id": int(r["awayTeam_teamId"]),
                "neutral_site": bool(r.get("isNeutral")),
                "game_status": int(r["gameStatus"]),
                "updated_at": now,
            }
        )
    return rows


def ingest_schedule(session: Session, season: str | None = None) -> int:
    season = season or current_season()
    frames = call_endpoint(ScheduleLeagueV2, season=season, league_id="00")
    rows = build_schedule_rows(frames[0], season) if frames else []
    if not rows:
        logger.error("schedule for %s came back empty; keeping the cached one", season)
        return 0
    # Replace, not just upsert: a postponed game must disappear from its old date.
    session.execute(
        delete(ScheduledGame).where(
            ScheduledGame.season == season,
            ScheduledGame.game_id.not_in([r["game_id"] for r in rows]),
        )
    )
    written = upsert(session, ScheduledGame, rows)
    session.commit()
    logger.info("schedule %s: %d games", season, written)
    return written
