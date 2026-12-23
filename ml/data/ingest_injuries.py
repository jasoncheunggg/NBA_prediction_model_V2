"""Ingests the NBA's official injury reports into `injury_report_entries`.

This is the only source of **pre-game reported** player status, which is what the
leakage rule requires: actual minutes and post-hoc availability are outcomes, not
inputs (see "Preventing Data Leakage" in CLAUDE.md). No nba_api endpoint provides
it -- verified against 1.11.4, no module matches injury or availability -- so the
reports themselves are the source.

**No VPN ritual here.** Unlike every other ingestion script in this project, the
reports come from `ak-static.cms.nba.com`, a CDN, not `stats.nba.com`. Verified
2026-08-06: HTTP 200 with the owner's VPN up.

**Usable history starts mid-December 2019**, measured rather than assumed. Before
2019-01 the reports 403; between 2019-01 and about 2019-12-10 they download but use
an older column layout that `nbainjuries` rejects; from about 2019-12-20 they parse.
`FIRST_REPORT_DATE` is set to the first date verified parseable, and earlier dates
are refused rather than silently producing nothing.

## Which edition to fetch

The league republishes hourly and every hour is available, so this is a choice about
cost, not availability. One report per game date is ~1,100 fetches for the whole
backfill; every hour would be ~24x that, and each fetch spawns a JVM to parse a PDF.

The default is **two editions per game date, 11:30 and 17:30 ET**, and one would not
do. Measured on 2025-04-25: the 11:30 edition had 8 of 17 rows still NOT YET
SUBMITTED against 3 of 28 at 17:30, and Jayson Tatum reads `Doubtful` at 11:30 but
`Questionable` at 17:30. Edition choice changes both coverage and the status value
itself, so it is not a cosmetic parameter.

The two serve different games. 11:30 precedes every NBA tip-off (the earliest
scheduled starts are around 12:00 ET), so it is the only edition guaranteed usable
for an early game. 17:30 is far more complete and is what an evening game should use.
Keeping both lets feature code take the latest edition that is still strictly before
each game, which is better than either alone.

**Storing an edition published after some game on that date has already started is
not leakage, but it does put the burden on feature code.** Raw storage holds what was
published; the point-in-time cutoff is enforced downstream, exactly as it is for game
outcomes (see the `raw.py` docstring). `game_time_et` is stored so that bound can
actually be applied -- without it there would be nothing to compare a report
timestamp against.

This is also **reversible without migration**: the report timestamp is part of the
primary key, so adding editions later simply adds rows. Nothing needs re-fetching.

Usage (from the repo root; no VPN constraint):
    python -m ml.data.ingest_injuries --start-date 2024-01-01 --end-date 2024-01-31
    python -m ml.data.ingest_injuries              # everything from FIRST_REPORT_DATE
    python -m ml.data.ingest_injuries --hours 11 17 20 --start-date 2025-04-25
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ml.data.utils.db import (
    STATUS_FAILED,
    STATUS_SUCCESS,
    ensure_tables,
    log_ingestion,
    session_scope,
    upsert,
)
from ml.data.utils.seasons import nba_now, nba_today
from ml.data.utils.player_names import resolve_player_id
from app.models import InjuryReportEntry, Player, Team

logger = logging.getLogger(__name__)

INJURIES_SOURCE = "injuries"

#: First date verified to parse. 2019-12-10 fails with the older column layout;
#: 2019-12-20 succeeds. Anything earlier is refused rather than silently empty.
FIRST_REPORT_DATE = date(2019, 12, 20)

#: Editions (local ET hours) fetched per game date. 11:30 precedes every tip-off and
#: is the only one usable for an early game; 17:30 is materially more complete. See
#: the module docstring for the measurement behind keeping both.
DEFAULT_REPORT_HOURS: tuple[int, ...] = (11, 17)

#: No NBA game starts before this hour, so an edition published at or after it cannot
#: be assumed pre-game for every game that day.
EARLIEST_TIPOFF_HOUR = 12

#: A third `ingestion_log` status beside success/failed, for a unit that can never
#: succeed because the source has nothing to return.
#:
#: The 11AM edition did not exist in the league's first two seasons of publishing:
#: the 2026-08-06 backfill took 142 `403`s and **every one was an 11AM request in
#: 2019-2021**, while 17:30 for the same dates returned normally (11AM is present
#: from at least 2021-11). A 403 is therefore a permanent fact about that edition,
#: not a transient failure -- recording it `failed` would re-request it on every run
#: forever, and recording it `success` would repeat the zero-row bug this file
#: already fixed once. It gets its own status and is skipped like a success.
STATUS_ABSENT = "absent"

#: The report's own wording for a team that has not filed yet. Preserved as a
#: distinct state: "has not reported" is not "reported nobody injured".
NOT_SUBMITTED = "NOT YET SUBMITTED"

#: The report's team names against `teams.full_name`. Only one differs -- the report
#: writes "LA Clippers" where the schema has "Los Angeles Clippers" -- but it is
#: declared rather than patched by a fuzzy compare, the `neutral_sites.py` pattern.
TEAM_NAME_ALIASES: dict[str, str] = {
    "LA Clippers": "Los Angeles Clippers",
}


def report_datetime(game_date: date, hour: int) -> datetime:
    """The edition to fetch for a game date. Minute 30 matches the report's cadence."""
    return datetime(game_date.year, game_date.month, game_date.day, hour, 30)


#: (connect, read) seconds for a single PDF download, and how many times to try.
#: Deliberately explicit: see `fetch_report` for what an absent timeout cost.
REQUEST_TIMEOUT = (10.0, 60.0)
DOWNLOAD_ATTEMPTS = 3


def _download(url: str, destination: Path) -> None:
    """Fetch one report PDF with a timeout, retrying transient failures.

    A 403 is re-raised immediately rather than retried: it means the edition was
    never published (see `STATUS_ABSENT`), so retrying only spends requests to be
    told the same thing.
    """
    from nbainjuries import _constants

    last: Exception | None = None
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            response = requests.get(
                url, timeout=REQUEST_TIMEOUT, headers=_constants.requestheaders
            )
            response.raise_for_status()
            destination.write_bytes(response.content)
            return
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 403:
                raise
            last = exc
        except requests.RequestException as exc:
            last = exc
        if attempt < DOWNLOAD_ATTEMPTS - 1:
            time.sleep(2**attempt)
    raise RuntimeError(f"download failed after {DOWNLOAD_ATTEMPTS} attempts: {last}")


def fetch_report(timestamp: datetime) -> pd.DataFrame:
    """One published report as a frame.

    **The download is done here rather than by the parser, and that is the point.**
    Left to itself `nbainjuries` hands the URL straight to tabula, which fetches it
    from inside the JVM where no Python timeout applies. A stalled connection then
    hangs forever with nothing to interrupt it: the 2026-08-06 backfill sat on two
    open sockets to the CDN for four and a half hours, having processed 2,004 of
    ~2,200 editions, with the database idle and the process alive. Nothing in the
    library or in `requests` would ever have given up.

    So the PDF is fetched here, with an explicit timeout and bounded retries, written
    to a temporary file, and the parser is pointed at that file (`local=True`). The
    JVM never touches the network. This also brings the module in line with every
    other ingestion path in the project, which goes through
    `ml.data.utils.nba_api_client.call_endpoint` for exactly these reasons -- that
    helper is nba_api-specific, so the discipline has to be reproduced rather than
    reused.

    Imported lazily so the module (and its tests) load without a Java runtime.
    """
    from nbainjuries import injury

    url = injury.gen_url(timestamp)
    with tempfile.TemporaryDirectory() as tmpdir:
        # The parser derives the same basename from the timestamp, so the file has
        # to keep the name the URL gave it.
        _download(url, Path(tmpdir) / Path(urlparse(url).path).name)
        return injury.get_reportdata(
            timestamp, local=True, localdir=tmpdir, return_df=True
        )


def build_injury_rows(
    report: pd.DataFrame,
    timestamp: datetime,
    team_ids: dict[str, int],
    player_pool: dict[int, list[tuple[int, str]]],
    all_players: Sequence[tuple[int, str]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Rows for `injury_report_entries`, plus a list of unresolved-name warnings.

    Player resolution is scoped to the team's own roster first and falls back to the
    full player table. The fallback is not laxity -- it is what covers a player
    listed before his first appearance, who has no rows to build a roster from. The
    match itself stays exact either way; only the search widens.
    """
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    if report.empty:
        return rows, warnings

    for record in report.to_dict("records"):
        team_name = str(record.get("Team") or "").strip()
        team_id = team_ids.get(TEAM_NAME_ALIASES.get(team_name, team_name))
        if team_id is None:
            warnings.append(f"unknown team {team_name!r}")
            continue

        game_date = pd.to_datetime(record.get("Game Date")).date()
        raw_name = record.get("Player Name")
        submitted = not (raw_name is None or pd.isna(raw_name))

        player_id: int | None = None
        name = ""
        if submitted:
            name = str(raw_name).strip()
            player_id, reason = resolve_player_id(name, player_pool.get(team_id, []))
            if player_id is None:
                player_id, wide_reason = resolve_player_id(name, all_players)
                if player_id is None:
                    warnings.append(f"{name!r} ({team_name}): {wide_reason}")

        status = record.get("Current Status")
        rows.append(
            {
                "report_timestamp": timestamp,
                "game_date": game_date,
                "matchup": str(record.get("Matchup") or "").strip(),
                "team_id": team_id,
                "player_name_raw": name,
                "player_id": player_id,
                "game_id": None,
                "team_submitted": submitted,
                "status": None if status is None or pd.isna(status) else str(status).strip(),
                "reason": None if record.get("Reason") is None else str(record["Reason"]).strip(),
                "game_time_et": str(record.get("Game Time") or "").strip() or None,
            }
        )
    return rows, warnings


def settled_keys(session: Session) -> set[str]:
    """Units that should not be re-requested: succeeded, or known absent.

    `db.completed_keys` only knows about successes, which is right for sources where
    every unit exists. Here some editions were never published, so "settled" is the
    useful notion rather than "succeeded".
    """
    return {
        key
        for (key,) in session.execute(
            text(
                "SELECT key FROM ingestion_log WHERE source = :src AND status IN (:ok, :absent)"
            ),
            {"src": INJURIES_SOURCE, "ok": STATUS_SUCCESS, "absent": STATUS_ABSENT},
        )
    }


def parse_matchup(matchup: str) -> tuple[str, str] | None:
    """`"BOS@ORL"` -> `("BOS", "ORL")`, i.e. (away, home).

    All 30 abbreviations the report uses match `teams.abbreviation` exactly (checked
    2026-08-06), which makes this a better join key than the team *names*, where the
    report's "LA Clippers" needs an alias.
    """
    parts = [part.strip() for part in matchup.split("@")]
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0], parts[1]


def resolve_game_ids(session: Session) -> tuple[int, int]:
    """Fill `game_id` on entries that do not have one yet.

    Kept separate from row building rather than done inline, because a report lists
    games for dates *after* the one it was published on -- including, at the end of a
    season, games that no longer exist once the schedule settles. Resolution is
    therefore a second pass over whatever is in the table, safe to re-run, and rows
    that never resolve keep a NULL `game_id` instead of being dropped.

    Returns (resolved_now, still_unresolved).
    """
    resolved = session.execute(
        text(
            """
            UPDATE injury_report_entries AS e
               SET game_id = g.game_id
              FROM games AS g, teams AS home, teams AS away
             WHERE e.game_id IS NULL
               AND away.abbreviation = split_part(e.matchup, '@', 1)
               AND home.abbreviation = split_part(e.matchup, '@', 2)
               AND g.game_date      = e.game_date
               AND g.home_team_id   = home.team_id
               AND g.away_team_id   = away.team_id
            """
        )
    ).rowcount
    session.commit()

    remaining = (
        session.scalar(
            text("SELECT COUNT(*) FROM injury_report_entries WHERE game_id IS NULL")
        )
        or 0
    )
    logger.info("game_id: resolved %d, still unresolved %d", resolved, remaining)
    return resolved, remaining


def resolve_player_ids(session: Session) -> tuple[int, list[str]]:
    """Retry name resolution for entries still lacking a `player_id`.

    This is what makes the alias list cheap to maintain: an unresolved name is stored
    with the raw text and a NULL id rather than dropped, so adding a
    `NAME_ALIASES` entry and re-running this fixes history with no re-fetching and no
    second call to the source.

    Returns (newly_resolved, still_unresolved_names).
    """
    pending = session.execute(
        text(
            """
            SELECT DISTINCT player_name_raw, team_id
              FROM injury_report_entries
             WHERE player_id IS NULL AND team_submitted
            """
        )
    ).all()
    if not pending:
        return 0, []

    team_ids, all_players = _load_lookups(session)
    pool = _roster_pool(session)

    resolved = 0
    unresolved: list[str] = []
    for name, team_id in pending:
        player_id, _ = resolve_player_id(name, pool.get(team_id, []))
        if player_id is None:
            player_id, _ = resolve_player_id(name, all_players)
        if player_id is None:
            unresolved.append(name)
            continue
        resolved += session.execute(
            text(
                """
                UPDATE injury_report_entries
                   SET player_id = :pid
                 WHERE player_id IS NULL AND team_submitted
                   AND player_name_raw = :name AND team_id = :team
                """
            ),
            {"pid": player_id, "name": name, "team": team_id},
        ).rowcount
    session.commit()

    logger.info(
        "player_id: resolved %d row(s); %d name(s) still unresolved%s",
        resolved,
        len(set(unresolved)),
        (": " + ", ".join(sorted(set(unresolved))[:12])) if unresolved else "",
    )
    return resolved, sorted(set(unresolved))


def game_dates(session: Session, start: date, end: date) -> list[date]:
    """Dates in the range that actually had games. Fetching a report for a dark day
    costs a request and returns nothing useful."""
    return list(
        session.scalars(
            text(
                "SELECT game_date FROM games "
                "WHERE game_date BETWEEN :start AND :end AND NOT cancelled "
                "UNION SELECT game_date FROM scheduled_games "
                "WHERE game_date BETWEEN :start AND :end ORDER BY game_date"
            ).bindparams(start=start, end=end)
        )
    )


def _load_lookups(session: Session) -> tuple[dict[str, int], list[tuple[int, str]]]:
    team_ids = {name: tid for name, tid in session.execute(select(Team.full_name, Team.team_id))}
    all_players = list(session.execute(select(Player.player_id, Player.full_name)))
    return team_ids, all_players


def _roster_pool(session: Session) -> dict[int, list[tuple[int, str]]]:
    """Every player who has appeared for each team, any season.

    Deliberately not scoped to one season: the report names players around trades and
    call-ups, and a wider pool costs nothing here because the match is exact. The
    only thing scoping buys is disambiguation, and ambiguity is refused anyway.
    """
    pool: dict[int, list[tuple[int, str]]] = {}
    for team_id, player_id, full_name in session.execute(
        text(
            "SELECT DISTINCT pgs.team_id, p.player_id, p.full_name "
            "FROM player_game_stats pgs JOIN players p ON p.player_id = pgs.player_id"
        )
    ):
        pool.setdefault(team_id, []).append((player_id, full_name))
    return pool


def ingest_injuries(
    session: Session,
    dates: Sequence[date],
    *,
    hours: Sequence[int] = DEFAULT_REPORT_HOURS,
    force: bool = False,
) -> int:
    """Ingest one report edition per date, resuming from `ingestion_log`."""
    too_early = [d for d in dates if d < FIRST_REPORT_DATE]
    if too_early:
        raise ValueError(
            f"Injury reports parse only from {FIRST_REPORT_DATE}; refusing "
            f"{len(too_early)} earlier date(s) starting {min(too_early)}. Earlier "
            "reports either 403 or use a column layout nbainjuries rejects."
        )

    already_done = set() if force else settled_keys(session)
    team_ids, all_players = _load_lookups(session)
    pool = _roster_pool(session)
    total = 0

    for game_date in dates:
      for hour in hours:
        timestamp = report_datetime(game_date, hour)
        key = timestamp.isoformat(timespec="hours")
        if timestamp > nba_now():
            logger.info("%s is not published yet", key)
            continue
        if key in already_done:
            logger.info("%s already ingested, skipping (use --force to redo)", key)
            continue

        try:
            report = fetch_report(timestamp)
        except Exception as exc:  # the package raises its own error types
            # A 403 means this edition was never published -- permanent, so it is
            # settled rather than failed and will not be requested again.
            # Only for past dates though: today's edition may simply not be out yet.
            absent = "403" in str(exc) and game_date < nba_today()
            logger.log(
                logging.INFO if absent else logging.ERROR,
                "%s %s: %s",
                key,
                "not published" if absent else "failed",
                exc if not absent else "403 (edition does not exist)",
            )
            log_ingestion(
                session, INJURIES_SOURCE, key,
                STATUS_ABSENT if absent else STATUS_FAILED,
                rows_ingested=0 if absent else None,
                detail=(f"{type(exc).__name__}: {exc}"[:500]),
            )
            session.commit()
            continue

        rows, warnings = build_injury_rows(report, timestamp, team_ids, pool, all_players)
        for warning in warnings:
            logger.warning("%s: %s", key, warning)

        if not rows:
            # Same rule as the matchup ingest: an empty unit is not a completed one.
            logger.error("%s: no rows parsed -- recorded failed so it is retried", key)
            log_ingestion(
                session, INJURIES_SOURCE, key, STATUS_FAILED,
                rows_ingested=0, detail="no rows parsed",
            )
            session.commit()
            continue

        written = upsert(session, InjuryReportEntry, rows)
        total += written
        unresolved = sum(1 for row in rows if row["team_submitted"] and row["player_id"] is None)
        logger.info(
            "%s: upserted %d entries (%d unresolved name(s))", key, written, unresolved
        )
        log_ingestion(
            session, INJURIES_SOURCE, key, STATUS_SUCCESS,
            rows_ingested=written, detail=f"unresolved_names={unresolved}",
        )
        session.commit()

    return total


def ingest_latest_today(session: Session) -> int:
    """The newest edition published so far today, whatever quarter-hour it carries.

    Late scratches appear after the 17:30 edition. The strict before-tip-off bound in
    `loaders.load_injury_status` still decides which edition each game may use.
    """
    now = nba_now()
    newest = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    team_ids, all_players = _load_lookups(session)
    pool = _roster_pool(session)
    for step in range(8):
        timestamp = newest - timedelta(minutes=15 * step)
        if timestamp.date() != now.date():
            break
        try:
            report = fetch_report(timestamp)
        except Exception as exc:  # the package raises its own error types
            logger.info("%s not available (%s)", timestamp, type(exc).__name__)
            continue
        rows, warnings = build_injury_rows(report, timestamp, team_ids, pool, all_players)
        for warning in warnings:
            logger.warning("%s: %s", timestamp, warning)
        written = upsert(session, InjuryReportEntry, rows)
        session.commit()
        logger.info("%s: upserted %d entries (latest edition)", timestamp, written)
        return written
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest NBA official injury reports.")
    parser.add_argument("--start-date", default=str(FIRST_REPORT_DATE),
                        help=f"First game date (default: {FIRST_REPORT_DATE})")
    parser.add_argument("--end-date", default=None,
                        help="Last game date (default: today)")
    parser.add_argument("--hours", type=int, nargs="+", default=list(DEFAULT_REPORT_HOURS),
                        help=f"Report hours, local ET (default: {' '.join(map(str, DEFAULT_REPORT_HOURS))})")
    parser.add_argument("--force", action="store_true",
                        help="Re-pull editions already marked successful")
    parser.add_argument("--resolve-only", action="store_true",
                        help="Skip fetching; only retry unresolved player_id and game_id values")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    start = date.fromisoformat(args.start_date)
    end = date.fromisoformat(args.end_date) if args.end_date else nba_today()

    ensure_tables()
    with session_scope() as session:
        if args.resolve_only:
            resolve_player_ids(session)
            resolve_game_ids(session)
            return 0

        dates = game_dates(session, start, end)
        logger.info("%d game date(s) between %s and %s", len(dates), start, end)
        written = ingest_injuries(session, dates, hours=args.hours, force=args.force)
        if end >= nba_today():
            written += ingest_latest_today(session)
        # Second pass over the whole table once fetching is done: a report names
        # games on later dates, and an alias added mid-run should apply to rows
        # written before it.
        resolve_player_ids(session)
        resolve_game_ids(session)

    logger.info("Injury ingestion complete: %d entries", written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
