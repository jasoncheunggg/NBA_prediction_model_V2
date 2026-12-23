"""The one daily command: results, box scores, schedule, then injury reports.

    .venv/bin/python -m ml.daily              # once a day, VPN OFF
    .venv/bin/python -m ml.daily --injuries   # again near tip-off, VPN on or off

Safe to stop and re-run. If stats.nba.com cannot be reached (VPN on), the injury reports
are still refreshed, because they come from a different server.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta

from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from ml.data import ingest_injuries, update
from ml.data.utils.db import (
    STATUS_SUCCESS,
    ensure_tables,
    log_ingestion,
    session_scope,
    update_lock,
)
from ml.data.utils.seasons import nba_today

#: Look back this far past the last report we have, to retry any that failed.
#: Reports already ingested are skipped, so overlap costs nothing.
INJURY_OVERLAP_DAYS = 7


def injury_start(last_ingested: date | None, today: date) -> date:
    """Where to resume, so a fortnight away is caught up without typing a date."""
    if last_ingested is None:
        return ingest_injuries.FIRST_REPORT_DATE
    start = min(last_ingested, today) - timedelta(days=INJURY_OVERLAP_DAYS)
    return max(start, ingest_injuries.FIRST_REPORT_DATE)


def run_games() -> str | None:
    """The nba_api batch. Returns what went wrong, or None."""
    try:
        code = update.main()
    except SystemExit as exc:  # unreachable, at the start or part-way through
        return str(exc)
    with session_scope() as session:  # so ml.auto does not repeat a failing run at once
        log_ingestion(session, "auto", "full_attempt", STATUS_SUCCESS)
    return "some downloads failed; the log above names them" if code else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--injuries", action="store_true", help="only refresh injury reports")
    args = parser.parse_args(argv)

    try:
        ensure_tables()
    except OperationalError:
        print("The database is not running. Start Docker Desktop, then: docker compose up -d")
        return 1

    with update_lock():
        return update_all(injuries_only=args.injuries)


def update_all(*, injuries_only: bool) -> int:
    # Games first: the injury step takes its dates from the schedule.
    problem = None if injuries_only else run_games()

    with session_scope() as session:
        last = session.scalar(
            text("SELECT max(key) FROM ingestion_log WHERE source = 'injuries' AND status = 'success'")
        )
    start = injury_start(date.fromisoformat(last[:10]) if last else None, nba_today())
    ingest_injuries.main(["--start-date", str(start)])
    if not injuries_only and not problem:
        with session_scope() as session:  # tells ml.auto when the last full update was
            log_ingestion(session, "auto", "full", STATUS_SUCCESS)

    with session_scope() as session:
        games, report, tonight = session.execute(
            text(
                "SELECT (SELECT max(game_date) FROM games WHERE NOT cancelled),"
                " (SELECT max(report_timestamp) FROM injury_report_entries),"
                " (SELECT count(*) FROM scheduled_games WHERE game_date = :today)"
            ),
            {"today": nba_today()},
        ).one()
    print(f"\nResults through:       {games}")
    print(f"Latest injury report:  {report:%Y-%m-%d %H:%M} New York time" if report else "No injury reports")
    print(f"Games today ({nba_today()}): {tonight}")
    if problem:
        print(f"\nNOT UPDATED: games and box scores. {problem}\nFix that, then run this again.")
        return 1
    print("\nDone. Start the page with: .venv/bin/python -m app.main")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
