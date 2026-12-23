"""Bookmakers' closing player-prop prices from SportsGameOdds (free plan), after the games.

    python -m ml.data.ingest_odds            # normally run by ml.auto

The provider keeps the price each bookmaker had when the game started, so nothing has to run
before tip-off. Needs SPORTSGAMEODDS_API_KEY in `.env`; without it, odds are simply not
collected. The free plan allows 2,500 returned games a month, about twice what a season's
busiest month has, so a game is requested once and rarely again. The data
must never be published, and must be deleted if the account is closed.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Iterator
from datetime import date, datetime, time as clock, timedelta, timezone
from pathlib import Path

import requests
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models import PropOdds
from ml.data.ingest_injuries import TEAM_NAME_ALIASES
from ml.data.utils.db import STATUS_FAILED, STATUS_SUCCESS, log_ingestion
from ml.data.utils.player_names import resolve_player_id
from ml.data.utils.seasons import NBA_TZ, nba_now, nba_today
from ml.models.parlay import decimal_odds

logger = logging.getLogger(__name__)

URL = "https://api.sportsgameodds.com/v2/events"
STATS = {
    "points": "points", "rebounds": "rebounds", "assists": "assists",
    "threePointersMade": "three_pointers_made",
}
#: The first season of the model test (docs/test-plan.md).
FIRST_SEASON = "2026-27"
#: A game the provider had no prices for is asked about again, but not often or for long.
RETRY_AFTER = timedelta(hours=12)
GIVE_UP = timedelta(days=3)
PAGE_SIZE = 25


def api_key() -> str | None:
    path = Path(__file__).resolve().parents[2] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "SPORTSGAMEODDS_API_KEY":
                return value.strip().strip("'\"") or None
    return None


def due_games(session: Session) -> list[dict]:
    """Finished games without prices yet."""
    return [
        dict(r)
        for r in session.execute(
            text(
                """
                SELECT g.game_id, g.game_date, h.full_name AS home, a.full_name AS away
                  FROM games g
                  JOIN teams h ON h.team_id = g.home_team_id
                  JOIN teams a ON a.team_id = g.away_team_id
                  LEFT JOIN ingestion_log l ON l.source = 'odds' AND l.key = g.game_id
                 WHERE g.season >= :first AND NOT g.cancelled
                   AND EXISTS (SELECT 1 FROM player_game_stats p WHERE p.game_id = g.game_id)
                   AND (l.key IS NULL OR (l.status <> 'success' AND l.updated_at < :retry
                                          AND g.game_date >= :oldest))
                 ORDER BY g.game_date, g.game_id
                """
            ),
            {"first": FIRST_SEASON, "retry": datetime.now(timezone.utc) - RETRY_AFTER,
             "oldest": nba_today() - GIVE_UP},
        ).mappings()
    ]


def date_ranges(days: list[date]) -> list[tuple[date, date]]:
    """Runs of consecutive days, so that a whole season takes few requests."""
    ranges: list[tuple[date, date]] = []
    for day in sorted(set(days)):
        if ranges and day - ranges[-1][1] == timedelta(days=1):
            ranges[-1] = (ranges[-1][0], day)
        else:
            ranges.append((day, day))
    return ranges


def fetch_events(key: str, first: date, last: date) -> Iterator[list[dict]]:
    """Finished games from `first` to `last` (New York dates), a page at a time."""

    def utc(day: date) -> str:
        midnight = datetime.combine(day, clock(), tzinfo=NBA_TZ)
        return midnight.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    params = {
        "leagueID": "NBA", "finalized": "true", "limit": PAGE_SIZE,
        "startsAfter": utc(first), "startsBefore": utc(last + timedelta(days=1)),
        "includeOpenCloseOdds": "true", "includeOpposingOdds": "true",
        "oddIDs": ",".join(f"{stat}-PLAYER_ID-game-ou-over" for stat in STATS),
    }
    while True:
        # The key goes in a header, never in the address, which could end up in a log.
        response = requests.get(URL, params=params, headers={"x-api-key": key}, timeout=60)
        response.raise_for_status()
        body = response.json()
        yield body.get("data") or []
        time.sleep(6.5)  # the free plan allows 10 requests a minute
        if not body.get("nextCursor"):
            return
        params["cursor"] = body["nextCursor"]


def parse_event(event: dict) -> list[dict]:
    """Every bookmaker's two-sided full-game closing price, with the provider's player name.

    Never `odds`/`overUnder`: after a game those hold the last price DURING it."""
    odds, players, rows = event.get("odds") or {}, event.get("players") or {}, []
    for over in odds.values():
        stat = STATS.get(over.get("statID"))
        if (stat is None or over.get("periodID") != "game" or over.get("betTypeID") != "ou"
                or over.get("sideID") != "over"):
            continue
        entity = over.get("statEntityID")
        under = odds.get(f"{over['statID']}-{entity}-game-ou-under")
        if entity not in players or not under:  # team totals have no player
            continue
        for book, a in (over.get("byBookmaker") or {}).items():
            b = (under.get("byBookmaker") or {}).get(book)
            if not b or a.get("closeOverUnder") is None:
                continue
            if a["closeOverUnder"] != b.get("closeOverUnder"):
                continue
            try:
                rows.append(
                    {"name": players[entity]["name"], "stat": stat, "bookmaker": book,
                     "line": float(a["closeOverUnder"]), "over": decimal_odds(str(a["closeOdds"])),
                     "under": decimal_odds(str(b["closeOdds"]))}
                )
            except (ValueError, KeyError):
                continue
    return rows


def tipoff_of(event: dict) -> datetime:
    """New York time, without a zone, like every other time in the database."""
    start = datetime.fromisoformat(event["status"]["startsAt"].replace("Z", "+00:00"))
    return start.astimezone(NBA_TZ).replace(tzinfo=None)


def match_game(event: dict, games: list[dict]) -> dict | None:
    """By date and both full team names. Never by a near match."""
    names = []
    for side in ("home", "away"):
        name = (((event.get("teams") or {}).get(side) or {}).get("names") or {}).get("long", "")
        names.append(TEAM_NAME_ALIASES.get(name, name))
    day = tipoff_of(event).date()
    return next(
        (g for g in games if g["game_date"] == day and [g["home"], g["away"]] == names), None
    )


def store_event(session: Session, event: dict, game: dict, unmatched: Counter) -> int:
    # Only those who played: a prop on anyone else is void, and he may have changed teams.
    played = [
        tuple(r) for r in session.execute(
            text("SELECT p.player_id, p.full_name FROM player_game_stats s "
                 "JOIN players p USING (player_id) WHERE s.game_id = :g"), {"g": game["game_id"]})
    ]
    rows, now, tipoff = {}, nba_now(), tipoff_of(event)
    for prop in parse_event(event):
        name = prop.pop("name")
        player_id, _ = resolve_player_id(name, played)
        if player_id is None:
            unmatched[name] += 1
            continue
        rows[(player_id, prop["stat"], prop["bookmaker"])] = PropOdds(
            game_id=game["game_id"], player_id=player_id, fetched_at_et=now, tipoff_et=tipoff,
            **prop,
        )
    session.add_all(rows.values())
    return len(rows)


def ingest_odds(session: Session, key: str) -> int:
    games, total, unmatched = due_games(session), 0, Counter()
    for first, last in date_ranges([g["game_date"] for g in games]):
        waiting = [g for g in games if first <= g["game_date"] <= last]
        for events in fetch_events(key, first, last):
            for event in events:
                game = match_game(event, waiting)
                if game is None:
                    continue
                stored = store_event(session, event, game, unmatched)
                if stored:
                    waiting.remove(game)
                    log_ingestion(session, "odds", game["game_id"], STATUS_SUCCESS, rows_ingested=stored)
                    total += stored
            session.commit()  # a later failure must not lose this page
        for game in waiting:
            log_ingestion(session, "odds", game["game_id"], STATUS_FAILED, detail="no prices returned")
            logger.warning("no closing prices for %s @ %s, %s", game["away"], game["home"], game["game_date"])
        session.commit()
    if unmatched:
        logger.info("ignored prices for names that did not play: %s", ", ".join(sorted(unmatched)))
    return total


def main() -> int:
    from ml.data.utils.db import ensure_tables, session_scope, update_lock

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    key = api_key()
    if not key:
        raise SystemExit("No SPORTSGAMEODDS_API_KEY in .env, so odds are not collected.")
    ensure_tables()
    with update_lock(), session_scope() as session:
        print(ingest_odds(session, key), "prices stored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
