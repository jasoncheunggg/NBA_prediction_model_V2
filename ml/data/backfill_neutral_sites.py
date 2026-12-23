"""Apply the declared neutral-site rules to games already in the database.

`ingest_games.py` now consults `neutral_sites.is_declared_neutral` as it builds rows,
so a fresh backfill gets these right without help. This script exists for the data
already stored, which was ingested before that rule existed.

Touches no API, so unlike the ingestion scripts it can be run with a VPN connected.

    python -m ml.data.backfill_neutral_sites --dry-run   # report, change nothing
    python -m ml.data.backfill_neutral_sites

Idempotent: it only ever sets `neutral_site` to True, and only for games the rules
declare. Re-running once the data is correct updates zero rows. It never clears the
flag -- the feed-based detector in `ingest_games.py` catches cases the rules here don't
know about, and this script must not undo that.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from sqlalchemy import ColumnElement, and_, func, select, update
from sqlalchemy.orm import Session

from ml.data.neutral_sites import (
    BUBBLE_FIRST_DATE,
    BUBBLE_GAME_COUNT,
    BUBBLE_SEASON,
    GLOBAL_GAME_IDS,
)
from ml.data.utils.db import session_scope

from app.models import Game

logger = logging.getLogger(__name__)


def bubble_predicate() -> ColumnElement[bool]:
    """Games played in the 2020 Orlando bubble."""
    return and_(Game.season == BUBBLE_SEASON, Game.game_date >= BUBBLE_FIRST_DATE)


def _count(session: Session, *predicates: ColumnElement[bool]) -> int:
    return (
        session.scalar(select(func.count()).select_from(Game).where(*predicates)) or 0
    )


def apply_rules(session: Session, *, dry_run: bool = False) -> dict[str, int]:
    """Set `neutral_site` for every game the rules declare.

    Returns the number of rows each rule changed (or would change, under `dry_run`).
    """
    bubble_total = _count(session, bubble_predicate())
    if bubble_total != BUBBLE_GAME_COUNT:
        # Not fatal -- the rule is a date range and the count is a cross-check on it.
        # A mismatch means either the range is wrong or the season is incompletely
        # ingested, and both deserve a human look before the flag is trusted.
        logger.warning(
            "Bubble window matched %d games, expected %d. Check the date rule in "
            "ml/data/neutral_sites.py before relying on this flag.",
            bubble_total,
            BUBBLE_GAME_COUNT,
        )

    pending_bubble = _count(session, bubble_predicate(), Game.neutral_site.is_(False))
    pending_global = (
        _count(
            session,
            Game.game_id.in_(GLOBAL_GAME_IDS),
            Game.neutral_site.is_(False),
        )
        if GLOBAL_GAME_IDS
        else 0
    )
    counts = {"bubble": pending_bubble, "global_games": pending_global}

    if dry_run:
        return counts

    if pending_bubble:
        session.execute(
            update(Game)
            .where(bubble_predicate(), Game.neutral_site.is_(False))
            .values(neutral_site=True)
        )
    if pending_global:
        session.execute(
            update(Game)
            .where(Game.game_id.in_(GLOBAL_GAME_IDS), Game.neutral_site.is_(False))
            .values(neutral_site=True)
        )

    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would change without writing",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    with session_scope() as session:
        counts = apply_rules(session, dry_run=args.dry_run)
        total = _count(session, Game.neutral_site.is_(True))

    verb = "would flag" if args.dry_run else "flagged"
    print(f"2020 bubble:  {verb} {counts['bubble']} game(s)")
    print(f"Global Games: {verb} {counts['global_games']} game(s)")
    if args.dry_run:
        projected = total + counts["bubble"] + counts["global_games"]
        print(f"neutral_site total: {total} now, {projected} if applied")
        print("\nDry run -- nothing written. Re-run without --dry-run to apply.")
    else:
        print(f"neutral_site total now: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
