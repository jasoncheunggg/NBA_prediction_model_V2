"""Bookmaker player props from SportsGameOdds (free plan), for games about to start.

    python -m ml.data.ingest_odds --trial    # look at one game, store nothing
    python -m ml.data.ingest_odds            # normally run by ml.auto

Needs SPORTSGAMEODDS_API_KEY in `.env`. Without it, odds are simply not collected. The free
plan allows 2,500 returned games a month, so only games that are due are requested. The data
must never be published, and must be deleted if the account is closed.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models import PropOdds
from ml.data.ingest_injuries import TEAM_NAME_ALIASES
from ml.data.utils.db import STATUS_SUCCESS, log_ingestion
from ml.data.utils.player_names import resolve_player_id
from ml.data.utils.seasons import NBA_TZ, nba_now
from ml.models.parlay import decimal_odds

logger = logging.getLogger(__name__)

URL = "https://api.sportsgameodds.com/v2/events"
STATS = {
    "points": "points", "rebounds": "rebounds", "assists": "assists",
    "threePointersMade": "three_pointers_made",
}
FIRST_LOOK = timedelta(hours=3)
LAST_LOOK = timedelta(minutes=45)
#: The provider's start time may differ a little from the league's.
TIP_TOLERANCE = timedelta(minutes=14)


def api_key() -> str | None:
    path = Path(__file__).resolve().parents[2] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "SPORTSGAMEODDS_API_KEY":
                return value.strip().strip("'\"") or None
    return None


def due_games(session: Session) -> list[dict]:
    """Games starting within 3 hours not looked at yet, or within 45 minutes without a late
    look. At most two looks per game, even if one returned nothing: every returned game
    counts towards the free plan's monthly allowance."""
    now = nba_now()
    return [
        dict(r)
        for r in session.execute(
            text(
                """
                SELECT s.game_id, s.tipoff_et, h.full_name AS home, a.full_name AS away,
                       s.home_team_id, s.away_team_id, w.key
                  FROM scheduled_games s
                  JOIN teams h ON h.team_id = s.home_team_id
                  JOIN teams a ON a.team_id = s.away_team_id
                 CROSS JOIN LATERAL (SELECT s.game_id || CASE WHEN s.tipoff_et <= :late
                                            THEN '/late' ELSE '/first' END AS key) w
                 WHERE s.tipoff_et > :now AND s.tipoff_et <= :first
                   AND NOT EXISTS (SELECT 1 FROM ingestion_log l
                                    WHERE l.source = 'odds' AND l.key = w.key)
                 ORDER BY s.tipoff_et
                """
            ),
            {"now": now, "first": now + FIRST_LOOK, "late": now + LAST_LOOK},
        ).mappings()
    ]


def fetch_events(key: str, tipoff: datetime) -> list[dict]:
    """The games starting around `tipoff` (New York time)."""
    utc = tipoff.replace(tzinfo=NBA_TZ).astimezone(timezone.utc)
    params = {
        "leagueID": "NBA", "oddsAvailable": "true", "limit": 20,
        "startsAfter": (utc - TIP_TOLERANCE).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "startsBefore": (utc + TIP_TOLERANCE).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    # The key goes in a header, never in the address, which could end up in a log.
    response = requests.get(URL, params=params, headers={"x-api-key": key}, timeout=30)
    response.raise_for_status()
    return response.json().get("data") or []


def parse_event(event: dict) -> list[dict]:
    """Every bookmaker's two-sided full-game prop, with the provider's player name."""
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
            if not b or not a.get("available") or not b.get("available"):
                continue
            if a.get("overUnder") is None or a["overUnder"] != b.get("overUnder"):
                continue
            try:
                rows.append(
                    {"name": players[entity]["name"], "stat": stat, "bookmaker": book,
                     "line": float(a["overUnder"]), "over": decimal_odds(str(a["odds"])),
                     "under": decimal_odds(str(b["odds"]))}
                )
            except (ValueError, KeyError):
                continue
    return rows


def match_game(event: dict, games: list[dict]) -> dict | None:
    """By both full team names. Never by a near match."""
    names = []
    for side in ("home", "away"):
        name = (((event.get("teams") or {}).get(side) or {}).get("names") or {}).get("long", "")
        names.append(TEAM_NAME_ALIASES.get(name, name))
    return next((g for g in games if [g["home"], g["away"]] == names), None)


def ingest_odds(session: Session, key: str) -> int:
    games, total, unmatched = due_games(session), 0, Counter()
    for tipoff in sorted({g["tipoff_et"] for g in games}):
        now = nba_now()
        events = fetch_events(key, tipoff)
        for game in (g for g in games if g["tipoff_et"] == tipoff):
            log_ingestion(session, "odds", game["key"], STATUS_SUCCESS)
        session.commit()
        for event in events:
            game = match_game(event, games)
            if game is None or now >= game["tipoff_et"]:
                continue
            roster = [
                tuple(r) for r in session.execute(
                    text("SELECT p.player_id, p.full_name FROM current_rosters r "
                         "JOIN players p USING (player_id) WHERE r.team_id IN (:h, :a)"),
                    {"h": game["home_team_id"], "a": game["away_team_id"]},
                )
            ]
            rows = {}
            for prop in parse_event(event):
                name = prop.pop("name")
                player_id, _ = resolve_player_id(name, roster)
                if player_id is None:
                    unmatched[name] += 1
                    continue
                key_ = (player_id, prop["stat"], prop["bookmaker"], prop["line"])
                rows[key_] = PropOdds(
                    game_id=game["game_id"], player_id=player_id, fetched_at_et=now,
                    tipoff_et=game["tipoff_et"], **prop,
                )
            session.add_all(rows.values())
            session.commit()
            total += len(rows)
            logger.info("odds %s @ %s: %d prices", game["away"], game["home"], len(rows))
        time.sleep(6.5)  # the free plan allows 10 requests a minute
    if unmatched:
        logger.warning("odds for unmatched names ignored: %s", ", ".join(sorted(unmatched)))
    return total


def trial(key: str) -> None:
    """What does this plan really return? Prints a summary of the next game only."""
    from ml.data.utils.db import session_scope

    with session_scope() as session:
        tipoff = session.scalar(
            text("SELECT min(tipoff_et) FROM scheduled_games WHERE tipoff_et > :now"),
            {"now": nba_now()},
        )
    events = fetch_events(key, tipoff)
    print(f"{len(events)} game(s) around {tipoff:%a %H:%M} New York time")
    for event in events:
        rows = parse_event(event)
        print({s: t["names"]["long"] for s, t in event["teams"].items()}, "| two-sided props:", len(rows))
        print("  by stat:", dict(Counter(r["stat"] for r in rows)))
        print("  by bookmaker:", dict(Counter(r["bookmaker"] for r in rows)))


def main() -> int:
    from ml.data.utils.db import ensure_tables, session_scope

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    key = api_key()
    if not key:
        raise SystemExit("No SPORTSGAMEODDS_API_KEY in .env, so odds are not collected.")
    if args.trial:
        trial(key)
        return 0
    ensure_tables()
    with session_scope() as session:
        print(ingest_odds(session, key), "prices stored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
